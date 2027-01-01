"""Hard CUDA acceptance. No mocks, skipped cases or CPU fallbacks."""
import json

import numpy as np
import pytest
import torch

from crrl.env.schema import OPENING_TICKS
from crrl.models import registry
from crrl.models.critic import DualLaneCritic
from crrl.training.collector import Collector, RolloutConfig, benchmark
from crrl.training.rng import action_keys, first_sides, sample, threefry


@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return registry.build('rs_3m_gru', seed=1).eval().cuda(), DualLaneCritic().eval().cuda()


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


def advance(bank, n):
    # Real simultaneous WAIT transitions to reach the desired part of a match quickly.
    zero = np.zeros(bank.env.num_envs, dtype=np.int32)
    for _ in range(n):
        _, _, meta = bank.env.step(zero, zero, zero, zero)
        assert not meta['done'].any()
    bank.decision += n
    bank.clock += n
    bank.current = bank.env.pack_v4(**bank.options())


def compare_rollouts(x, y):
    for key, a in vars(x).items():
        b = getattr(y, key)
        if key == 'sequences':
            assert a.starts.keys() == b.starts.keys()
            for t, states in a.starts.items():
                assert states.keys() == b.starts[t].keys()
                for name, value in states.items():
                    assert torch.equal(value, b.starts[t][name]), name
            assert torch.equal(a.reset_before, b.reset_before)
            assert torch.equal(a.prev_actions, b.prev_actions)
        elif torch.is_tensor(a):
            assert torch.equal(a, b), key
        else:
            assert a == b, key


@torch.no_grad()
def test_live_resume_mixed_ages_and_terminal_boundary(models):
    from crrl.training.league import League
    from crrl.training.learner import host_params

    cfg = RolloutConfig(4, 8, workers=2, bptt_steps=4, prepack=True)
    league = League(cfg.seed, 4, deck_pool='classic6')
    league.register(host_params(models[0]))
    with Collector(*models, cfg, league=league) as col:
        # One leg starts now. The other ends on the penultimate or final
        # decision, leaving ages 0, 1 and 4 plus unfinished PFSP pairs.
        for bank in col.banks:
            advance(bank, (6055 - OPENING_TICKS)//5 - bank.index)
            fresh = np.arange(league.n) % 2 == 0
            for i in np.flatnonzero(fresh):
                league._install(bank.env, int(i), bank.active[i])
            bank.env.reset(env_mask=fresh)
            for i in np.flatnonzero(fresh):
                league._install(bank.env, int(i), bank.staged[i])
            bank.decision.ravel()[fresh] = 0
            bank.current = bank.env.pack_v4(**bank.options())
        col.collect()
        assert [set(b.decision.ravel()) for b in col.banks] == [{1, 4}, {0, 4}]
        assert league.metrics()['max_fifo_len'] > 0
        state, schedule = col.state_dict(), league.state_dict()
        reference = col.collect()

    def reopen():
        other = League(cfg.seed, 4, deck_pool='classic6')
        other.load_state_dict(schedule)
        return Collector(*models, cfg, league=other, clocks=state['clocks'], banks=state['banks'])

    with reopen() as restored:
        compare_rollouts(reference, restored.collect())
        assert restored.league.metrics() == league.metrics()
    state['banks'][1]['hashes'][0] ^= np.uint64(1)
    with pytest.raises(ValueError, match='battle state mismatch'):
        reopen()


@pytest.mark.parametrize('prepack', [True, False])
@torch.no_grad()
def test_pfsp_random_seats_reset_and_resume(models, prepack):
    from dataclasses import replace
    from crrl.env.schema import ROOT
    from crrl.profiles import load_profile
    from crrl.training.learner import host_params

    cfg = replace(load_profile(ROOT/'configs/baseline_202612312137'), envs_per_chip=16,
                  actor_microbatch_size=128, bptt_steps=4, rollout_steps_per_env=4,
                  ppo_minibatches=2, critic_minibatches=2, env_workers_per_bank=2,
                  prepack=prepack, frozen_graph_rows=0)
    league = cfg.make_league()
    league.register(host_params(models[0]))
    with Collector(*models, cfg.rollout(), league=league) as col:
        initial = []
        for bank in col.banks:
            initial.append(bank.sides.copy())
            hands = bank.current.packed.reshape(4, 2, 16, -1)[:, :, 12:, 1:6]
            np.testing.assert_array_equal(hands[:, :, ::2], hands[:, ::-1, 1::2])
            advance(bank, (6055-OPENING_TICKS)//5 - bank.index)
        batch = col.collect()
        assert batch.valid.all() and batch.dones.sum() == 128
        assert league.metrics()['sp_games'] == 96 and league.metrics()['pfsp_pairs'] == 16
        for bank, before in zip(col.banks, initial):
            np.testing.assert_array_equal(batch.first_side[:, bank.index].cpu().numpy().ravel(), before)
            assert (bank.sides != before).reshape(4, 16)[:, 12:].any()
            assert np.array_equal(bank.current.packed, bank.env.pack_v4(**bank.options()).packed)
            if prepack:
                raw = bank.env.pack_v4(layout=2, n_chip=4, first_side=bank.sides)
                np.testing.assert_array_equal(bank.public.packed, raw.packed)
        assert not batch.action_flags[:, 6].any()
        state, schedule = col.state_dict(), league.state_dict()
        reference = col.collect()
    other = cfg.make_league()
    other.load_state_dict(schedule)
    with Collector(*models, cfg.rollout(), league=other, clocks=state['clocks'], banks=state['banks']) as restored:
        compare_rollouts(reference, restored.collect())
        assert other.metrics() == league.metrics()


@torch.no_grad()
def test_adaptive_history_changes_only_after_staged_games_and_resumes(models):
    from dataclasses import replace
    from crrl.env.schema import ROOT
    from crrl.profiles import load_profile
    from crrl.training.learner import host_params
    from crrl.training.replay import TerminalReplay
    from crrl.training.returns import prepare_targets
    from crrl.training import sequences

    cfg = replace(load_profile(ROOT/'configs/baseline_202612312137/adaptive.cfg'),
                  envs_per_chip=16, actor_microbatch_size=32, bptt_steps=4,
                  rollout_steps_per_env=4, ppo_minibatches=4, critic_minibatches=2,
                  env_workers_per_bank=2, prepack=False, frozen_graph_rows=64)
    league = cfg.make_league()
    for seed in range(4):
        league.register(host_params(registry.build('rs_3m_gru', seed=seed)), seed*50)
    with Collector(*models, cfg.rollout(), league=league) as col:
        league.adaptive.fraction = .50
        for bank in col.banks:
            advance(bank, (6055-OPENING_TICKS)//5 - bank.index)
        initial = col.collect()
        assert (initial.opponent_slots != -1).sum() == initial.valid.numel()//4
        for bank in col.banks:
            assert sum(not s.sp for s in bank.active) == 16
            assert sum(not s.sp for s in bank.staged) == 32
            advance(bank, (6060-OPENING_TICKS)//5 - int(bank.decision.max()))
        batch = col.collect()
        history = batch.opponent_slots >= 0
        assert batch.valid.all() and batch.dones.sum() == 128
        assert history[:, :2].sum() == 32 and history[:, -1].sum() == 32
        assert not ((history[:, 2:] != history[:, :-2]) & ~batch.dones[:, :-2]).any()
        assert torch.equal(batch.learner_valid[..., 16:], ~history)
        assert not (batch.free & ~batch.learner_valid).any()
        assert col.metrics['frozen_inference_rows'] == history.sum()
        assert col.metrics['history_fraction'] == history.sum().item()/history.numel()
        assert len(col.frozen_graph.streams) > 1
        actor, _, stats = prepare_targets(batch, TerminalReplay(capacity=128), seed=8, replay_mix_frac=0.)
        assert stats['valid_seats'] == col.metrics['learners'] == batch.learner_valid.sum()
        assert not (actor['belief_valid'] & ~actor['valid']).any()
        shards = sequences.groups(8, 2, 4, np.random.default_rng(1), batch.sequences)
        compact = sequences.compact_shards(shards, actor['valid'], 32)
        assert sum(len(q.seats) for q in compact) < sum(len(q.seats) for q in shards)
        assert all(len(q.seats) % 8 == 0 for q in compact)
        assert sum(int(actor['valid'][q.index].sum()) for q in compact) == stats['valid_seats']
        state, schedule = col.state_dict(), league.state_dict()
        reference = col.collect()
    other = cfg.make_league()
    other.load_state_dict(schedule)
    with Collector(*models, cfg.rollout(), league=other, clocks=state['clocks'], banks=state['banks']) as restored:
        compare_rollouts(reference, restored.collect())
        assert other.metrics() == league.metrics()


@torch.no_grad()
def test_multiple_opponents_and_reset(models):
    a, critic = models
    opponents = {3: a, 17: registry.build('rs_3m_gru', seed=777).cuda().eval()}
    cfg = RolloutConfig(4, 12, workers=4, pool='classic6')

    def run():
        with Collector(a, critic, cfg, opponents=opponents) as c:
            for bank in c.banks:
                advance(bank, (6055 - OPENING_TICKS)//5 - bank.index)
                for x, y in zip(bank.active[::2], bank.active[1::2]):
                    assert x.pair == y.pair and x.seed == y.seed and x.oid == y.oid
                    assert y.swap == (y.oid == -1)
                    assert x.decks == (y.decks[::-1] if y.swap else y.decks)
            first = c.collect()
            assert c.metrics['done'] == 32 and set(c.cache) == {3, 17}
            assert first.dones[:, 4].all() and first.dones[:, 7].all()
            assert first.valid.all() and torch.equal(first.transition_mask, ~first.dones)
            assert torch.equal(OPENING_TICKS + first.decision_index*5, first.critic_packed[:, :, :4, 177])
            assert torch.equal(first.episode_id//2, first.pair_id)
            assert torch.equal(first.episode_id % 2, torch.arange(4, device='cuda').expand_as(first.episode_id) % 2)
            # Check both learners of self-play games and the learner in each PFSP game.
            reset = torch.cat((first.dones[:, :-2], first.dones[:, :-2, :2]), -1)
            assert torch.equal(first.reset_before[:, 2:], reset)
            assert not first.obs_belief[:, 2:][reset.cpu()].any()
            assert not first.prev_actions[:, 2:][reset].any()
            assert not first.actions[:, 2:][reset].any()
            assert not first.packed[:, 2:, :cfg.learners][reset][:, :178].any()
            assert first.critic_packed[:, 2:, :cfg.learners][reset][:, 177].eq(80).all()
            second = c.collect()
            assert torch.equal(first.tail_packed, second.critic_packed[:, :2])
            assert torch.equal(first.episode_id[:, -2:], second.episode_id[:, :2])
            assert torch.equal(first.decision_index[:, -2:]+1, second.decision_index[:, :2])
            assert torch.equal(first.tail_v, second.v[:, :2])
            return first

    x, y = run(), run()
    compare_rollouts(x, y)
    print('reproduced resets', int(x.dones.sum()), 'all fields')
    sides = torch.from_numpy(first_sides(4).reshape(4, 4)).cuda()
    assert (x.first_side == sides[:, None]).all()

    # Independently replay each frozen group with its source weights and RNG keys.
    cfg_short = RolloutConfig(4, 8)
    with Collector(a, critic, cfg_short, opponents=opponents) as c:
        for bank in c.banks:
            advance(bank, 42)
        batch = c.collect()
        for i in (0, 1):
            for oid, source in opponents.items():
                mask = batch.opponent_slots[:, i, 2:] == oid
                assert mask.any()
                state = None
                for tick in range(i, cfg_short.ticks, 2):
                    keys = cuda(action_keys(cfg.seed, i, batch.episode_id[:, tick].cpu().numpy(),
                                            batch.decision_index[:, tick].cpu().numpy()))
                    u = batch.packed[:, tick, 6:][mask]
                    z, state = registry.step(source, u, state)
                    act, _ = sample(z.act, z.tile, keys[:, 6:][mask])
                    assert torch.equal(act, batch.both_actions[:, tick, 6:][mask])
                    state = registry.record_action(state, u, act)


def test_no_supervision_has_no_belief_storage(models):
    from crrl.training.replay import TerminalReplay
    from crrl.training.returns import prepare_targets
    with Collector(*models, RolloutConfig(4, 4, enabled_aux=frozenset())) as c:
        assert all(bank.belief is None for bank in c.banks)
        batch = c.collect()
        assert batch.obs_belief is None
    replay = TerminalReplay()
    actor, critic, metrics = prepare_targets(batch, replay, seed=7, replay_mix_frac=0.)
    assert set(actor) == {"packed", "actions", "action_flags", "old_logp", "valid", "g", "adv", "sequences"}
    # This GRU uses only the public action mask, even with all auxiliary tasks disabled.
    assert torch.equal(actor["action_flags"], actor["packed"][..., 176])
    assert not critic["is_replay"].any() and not metrics["need_aux"]
    assert not replay._pending and not replay._data


@pytest.mark.parametrize('pool', ['fixed', 'full900', 'mixed900'])
def test_other_pools(models, pool):
    with Collector(*models, RolloutConfig(4, 2, pool=pool, exclude7=pool != 'fixed', exclude8=True)) as c:
        assert c.collect().valid.all()


@pytest.mark.parametrize('pool', ['classic6', 'core80'])
def test_full_rollout(pool):
    torch.set_num_threads(1)
    metrics = benchmark(pool=pool, prepack=True, value_micro=256)
    print('full rollout', json.dumps(metrics))
    assert '5090' in metrics['gpu']
    assert metrics['learners'] == 98304 and metrics['frozen'] == 32768
    assert metrics['free'] > 0 and metrics['envs'] == 1024
    assert metrics['action_d2h_bytes'] == 1048576
    assert metrics['frozen_inference_rows'] == metrics['frozen']
    assert metrics['rollout_steps_per_env'] == 64
    assert metrics['frozen_inference_calls'] == 2*metrics['rollout_steps_per_env']
    assert 0 <= metrics['wasted_elixir'] <= metrics['leak_seats']
    assert not any(metrics[k] for k in ('faults', 'refused', 'nonfinite'))
