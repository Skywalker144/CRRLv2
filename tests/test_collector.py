"""Hard CUDA acceptance. No mocks, skipped cases or CPU fallbacks."""
import json

import numpy as np
import pytest
import torch

from crrlv2.env.schema import encode_h2c
from crrlv2.models.apex import ApexActor
from crrlv2.models.critic import DualLaneCritic
from crrlv2.training.collector import Collector, RolloutConfig, benchmark, expand_h2
from crrlv2.training.rng import action_keys, card_caps, first_sides, sample, threefry


@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return ApexActor('apex_6m').cuda(), DualLaneCritic().cuda()


def cuda(words):
    return torch.from_numpy(words.view(np.int32)).cuda()


def test_rng():
    keys = torch.zeros((1, 2), dtype=torch.int32, device='cuda')
    assert [v.item() & 0xffffffff for v in threefry(keys, 1)] == [0x6b200159, 0x99ba4efe]
    ids = np.arange(16).reshape(4, 4)
    k = action_keys(8100, 0, ids, ids+10)
    assert not np.array_equal(k, action_keys(8100, 1, ids, ids+10))
    assert np.unique(k.reshape(-1, 2), axis=0).shape[0] == 96
    keys = cuda(k).reshape(-1, 3, 2)
    z = torch.arange(7, device='cuda').expand(32, 7).float()*.1
    q = torch.randn(32, 4, 576, device='cuda')
    a, lp = sample(z, q, keys)
    assert torch.equal(a, sample(z, q, keys)[0])
    s, t = a.long().unbind(-1)
    legal = (s >= 1) & (s <= 4)
    assert legal.any() and (~legal).any() and not t[~legal].any()
    rows = torch.arange(len(z), device='cuda')
    assert torch.equal(lp[:, 0], z.log_softmax(-1)[rows, s])
    assert torch.equal(lp[legal, 1], q.log_softmax(-1)[rows[legal], s[legal]-1, t[legal]])
    assert not lp[~legal, 1].any()


@pytest.mark.parametrize('cap', card_caps(128))
def test_h2_boundary(cap):
    rng = np.random.default_rng(123)
    u = np.zeros((1024, 3712), np.uint32)
    h = np.zeros((1024, 4, 576, 4), np.uint32)
    eligible = np.zeros((4, 1024), bool)
    for i, n in enumerate((cap, cap-1, cap//2+1, 0)):
        eligible[i, rng.permutation(1024)[:n]] = True
    mask = eligible.reshape(-1, 4)
    u[:, 176] = mask @ (1 << np.arange(4))
    u[:, 1:5] = mask*65536
    u[:, 104:176].reshape(-1, 4, 18)[:, :, 1] = mask
    h[mask] = rng.integers(2**32, size=(mask.sum(), 576, 4), dtype=np.uint32)
    cards, counts = encode_h2c(u, h)
    assert cards.shape[1] == counts.max() == cap
    result = expand_h2(cuda(u).reshape(4, 256, -1), cuda(cards))
    assert torch.equal(result.reshape(h.shape), cuda(h))


def advance(bank, n):
    # Real simultaneous WAIT transitions to reach the desired part of a match quickly.
    zero = np.zeros(bank.env.num_envs, dtype=np.int32)
    for _ in range(n):
        _, _, meta = bank.env.step(zero, zero, zero, zero)
        assert not meta['done'].any()
    bank.decision += n
    bank.clock += n
    bank.current = bank.env.pack_v4(**bank.options())


def test_drop_and_h1(models):
    with Collector(*models, RolloutConfig(128, 2, workers=12)) as c:
        bank = c.banks[0]
        for steps in (0, 40):
            advance(bank, steps)
            compact = bank.current
            dense = bank.env.pack_v4(**bank.options(mode=1))
            u = cuda(compact.packed).reshape(4, 256, -1)
            h = expand_h2(u, cuda(compact.oracle))
            assert np.array_equal(compact.packed, dense.packed)
            assert torch.equal(h.reshape(dense.oracle.shape), cuda(dense.oracle))
            print('native bucket', compact.cap, compact.counts)
        drop = (dense.packed[:, 176] & (1 << 18)) != 0
        assert not drop.reshape(4, -1)[:, 192:].any() and drop.any()
        opts = bank.options(mode=1)
        opts['drop'].fill(0)
        full = bank.env.pack_v4(**opts)
        bank.env.set_ghost_options(0, god=False, ability=False, idle_mode=1)
        no_ghost = bank.env.pack_v4(**opts)
        actual = dense.packed.copy()
        actual[:, 176] &= np.uint32(0xfffbffff)
        for mask, ref in ((drop, no_ghost), (~drop, full)):
            assert np.array_equal(actual[mask], ref.packed[mask])
            assert np.array_equal(dense.oracle[mask], ref.oracle[mask])
        # The projected state itself differs, even outside the Oracle planes.
        assert np.any(actual[drop, 384:3200] != full.packed[drop, 384:3200])
    with Collector(*models, RolloutConfig(4, 4, evaluation=True, oracle_mode=1)) as c:
        b = c.collect()
        assert not ((b.packed[..., 176] >> 18) & 1).any()


@torch.no_grad()
def test_multiple_opponents_and_reset(models):
    a, critic = models
    opponents = {3: a, 17: ApexActor('apex_6m', seed=777).cuda()}
    cfg = RolloutConfig(4, 12, workers=4, pool='classic6')

    def run():
        with Collector(a, critic, cfg, opponents=opponents) as c:
            for bank in c.banks:
                advance(bank, 1211-bank.index)
                for x, y in zip(bank.active[::2], bank.active[1::2]):
                    assert x.pair == y.pair and x.seed == y.seed and x.oid == y.oid
                    assert y.swap == (y.oid == -1)
                    assert x.decks == (y.decks[::-1] if y.swap else y.decks)
            first = c.collect()
            assert c.metrics['done'] == 32 and set(c.cache) == {3, 17}
            assert first.dones[:, 4].all() and first.dones[:, 7].all()
            assert first.valid.all() and torch.equal(first.transition_mask, ~first.dones)
            assert torch.equal(first.decision_index*5, first.packed[:, :, :4, 177])
            assert torch.equal(first.episode_id//2, first.pair_id)
            assert torch.equal(first.episode_id % 2, torch.arange(4, device='cuda').expand_as(first.episode_id) % 2)
            second = c.collect()
            assert torch.equal(first.tail_packed, second.packed[:, :2])
            assert torch.equal(first.episode_id[:, -2:], second.episode_id[:, :2])
            assert torch.equal(first.decision_index[:, -2:]+1, second.decision_index[:, :2])
            assert torch.equal(first.tail_v, second.v[:, :2])
            return first

    x, y = run(), run()
    for key in vars(x):
        assert torch.equal(getattr(x, key), getattr(y, key)), key
    print('reproduced resets', int(x.dones.sum()), 'all fields')
    sides = torch.from_numpy(first_sides(4).reshape(4, 4)).cuda()
    assert (x.first_side == sides[:, None]).all()

    # Independently replay each frozen group with its source weights and RNG keys.
    with Collector(a, critic, RolloutConfig(4, 4), opponents=opponents) as c:
        for bank in c.banks:
            advance(bank, 42)
        root = [b.env.pack_v4(**b.options(mode=1)) for b in c.banks]
        batch = c.collect()
        for i, dense in enumerate(root):
            keys = cuda(action_keys(cfg.seed, i, batch.episode_id[:, i].cpu().numpy(),
                                    batch.decision_index[:, i].cpu().numpy()))
            for oid, source in opponents.items():
                mask = batch.opponent_slots[:, i, 2:] == oid
                assert mask.any()
                u = cuda(dense.packed).reshape(4, 8, -1)[:, 6:][mask]
                o = cuda(dense.oracle).reshape(4, 8, 4, 576, 4)[:, 6:][mask]
                z = source(u, o, auxiliary=False)
                act, _ = sample(z.act, z.tile, keys[:, 6:][mask])
                assert torch.equal(act, batch.both_actions[:, i, 6:][mask])


@pytest.mark.parametrize('pool', ['fixed', 'full900', 'mixed900'])
def test_other_pools(models, pool):
    with Collector(*models, RolloutConfig(4, 2, pool=pool, exclude7=pool != 'fixed', exclude8=True)) as c:
        assert c.collect().valid.all()


@pytest.mark.parametrize('pool', ['classic6', 'core80'])
def test_full_rollout(pool):
    torch.set_num_threads(1)
    metrics = benchmark(pool=pool)
    print('full rollout', json.dumps(metrics))
    assert '5090' in metrics['gpu']
    assert metrics['learners'] == 98304 and metrics['frozen'] == 32768
    assert metrics['free'] > 0 and metrics['envs'] == 1024
    assert metrics['action_d2h_bytes'] == 1048576
    assert sum(metrics['buckets'].values()) == 128
    assert .045 < metrics['learner_drop']/98304 < .055
    assert not any(metrics[k] for k in ('frozen_drop', 'faults', 'refused', 'nonfinite'))


def test_first_nonempty_bucket_checks_cuda_expansion(models, monkeypatch):
    from crrlv2.training import collector
    with Collector(*models, RolloutConfig(4, 2, workers=2)) as c:
        c.collect()
        assert not c.verified_caps
        for bank in c.banks:
            advance(bank, 40)
        expected = {b.current.cap for b in c.banks}
        c.collect()
        assert c.verified_caps == expected
        c.verified_caps.clear()
        original = collector.expand_h2

        def corrupt(*args):
            x = original(*args)
            x.flatten()[0] ^= 1
            return x

        monkeypatch.setattr(collector, 'expand_h2', corrupt)
        with pytest.raises(RuntimeError, match='differs from H1'):
            c.collect()
        assert not c.verified_caps
