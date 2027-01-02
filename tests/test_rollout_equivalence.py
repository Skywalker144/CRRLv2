"""Equivalence of native pipelining, frozen snapshots and compact target assembly."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl.env.schema import ROOT, OPENING_TICKS
from crrl.models import DualLaneCritic, registry
from crrl.profiles import load_profile
from crrl.training import Collector, League, TerminalReplay
from crrl.training.returns import prepare_targets
from crrl.training.trainer import _policy_weights


@pytest.fixture(scope="module")
def cfg():
    threads = torch.get_num_threads()
    old = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield load_profile(ROOT/"configs/smoke").rollout()
    torch.use_deterministic_algorithms(old)
    torch.set_num_threads(threads)


def test_fast_targets(cfg):
    """Mix actual terminal samples while the other bank has unfinished games."""
    actor = registry.build("rs_3m_gru", seed=642, enabled_aux=cfg.enabled_aux).cuda()
    critic = DualLaneCritic(seed=6).cuda()
    with Collector(actor, critic, cfg) as col:
        bank = col.banks[0]
        wait = np.zeros(bank.env.num_envs, np.int32)
        steps = (6055 - OPENING_TICKS)//5
        for _ in range(steps):
            _, _, meta = bank.env.step(wait, wait, wait, wait)
            assert not meta["done"].any()
        bank.decision += steps
        bank.clock += steps
        bank.current = bank.env.pack_v4(**bank.options())
        batch = col.collect()
    assert batch.dones[:, 4].all() and not batch.dones[:, 1::2].any()
    assert batch.stale_rejected.any()
    originals = batch.critic_packed.clone()
    for tasks in (frozenset(), cfg.enabled_aux):
        a, b = (TerminalReplay(capacity=48, stride=1, seed=7) for _ in range(2))
        opts = dict(seed=27, replay_ramp_samples=32, enabled_aux=tasks)
        before = prepare_targets(batch, a, fast_data=False, **opts)
        after = prepare_targets(batch, b, fast_data=True, **opts)
        assert before[2] == after[2]
        assert after[2]["replay_inserted"] == 48 and after[2]["replay_samples"] > 0
        assert torch.equal(batch.critic_packed, originals)
        assert before[0]["sequences"] is after[0]["sequences"]
        for left, right in zip(before[:2], after[:2], strict=True):
            assert left.keys() == right.keys()
            for key in left.keys() - {"sequences"}:
                assert torch.equal(left[key], right[key]), key
        assert 0 < after[1]["win_loss_valid"].sum() < after[1]["is_replay"].sum()
        assert not (after[1]["win_loss_valid"] & ~after[1]["is_replay"]).any()
        assert a._data["is_self_play"].sum() == 24
        for enabled in (False, True):
            _, check, _ = prepare_targets(batch, TerminalReplay(capacity=48, stride=1, seed=7),
                                          **opts, critic_win_loss_self_play_only=False,
                                          replay_mix_frac=.05 if enabled else 0.)
            assert torch.equal(check["win_loss_valid"], check["is_replay"])
            if enabled:
                assert torch.equal(check["y"], after[1]["y"])
                assert torch.equal(check["is_replay"], after[1]["is_replay"])
            else:
                assert not check["win_loss_valid"].any()
        assert after[0]["g"][:, 4].eq(0).all()  # True draw, even if a Critic slot was replaced.
        for key, value in a._data.items():
            np.testing.assert_array_equal(value, b._data[key])
        assert a._pending and a._pending.keys() == b._pending.keys()
        for key, game in a._pending.items():
            for old, new in zip(game.saved, b._pending[key].saved, strict=True):
                assert old["decision_index"] == new["decision_index"]
                np.testing.assert_array_equal(old["u"], new["u"])


def _same(a, b, *, split_values=False):
    fields = ("packed", "critic_packed", "both_actions", "old_logp", "accepted", "stale_rejected",
              "transition_mask", "reset_before", "prev_actions", "dones", "episode_id", "pair_id",
              "opponent_slots", "valid", "obs_belief", "tail_packed")
    for key in fields:
        assert torch.equal(getattr(a, key), getattr(b, key)), key
    for key in ("v", "tail_v"):
        x, y = getattr(a, key), getattr(b, key)
        if split_values:
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            assert (x-y).double().norm() <= 1.e-4*x.double().norm().clamp_min(1.e-20)
        else:
            assert torch.equal(x, y), key


def _same_states(left, right):
    for x, y in zip(left, right, strict=True):
        assert x.keys() == y.keys()
        for key, value in x.items():
            assert torch.equal(value, y[key]), key


@torch.no_grad()
def test_pipelined_rollout_and_frozen_switches(cfg):
    actor = registry.build("rs_10m_gru", seed=123, enabled_aux=cfg.enabled_aux).cuda()
    other = registry.build("rs_10m_gru", seed=312, wait_bias_init=2.).cuda()
    critic = DualLaneCritic(seed=456).cuda()

    def play(fast):
        opts = replace(cfg, envs_per_chip=8, prepack=fast, frozen_graph_rows=16 if fast else 0,
                       value_micro=16 if fast else 0)
        with Collector(actor, critic, opts, opponents={0: actor, 1: other}) as col:
            trajectory = [col.collect(), col.collect()]
            frozen = [bank.frozen_state for bank in col.banks]
            assert len(col.cache) == 2
            assert col.metrics["frozen_inference_rows"] == col.metrics["frozen"]
            assert col.metrics["frozen_inference_calls"] == 2*opts.ticks
            if fast:
                assert col.frozen_graph.capture is not None
                assert col.metrics["frozen_graph_calls"] == 2*opts.ticks
                assert not col.metrics["frozen_eager_calls"]
        return trajectory, frozen

    ref, prev = play(False)
    run, curr = play(True)
    for a, b in zip(ref, run, strict=True):
        _same(a, b, split_values=True)
    _same_states(prev, curr)


@pytest.mark.parametrize('recipe', ['baseline_202612312137', 'board_memento'])
@torch.no_grad()
def test_classic6_parallel_and_adaptive_seats_match_serial(cfg, recipe):
    config = replace(load_profile(ROOT/'configs'/recipe), envs_per_chip=16,
                     bptt_steps=4, rollout_steps_per_env=4, ppo_minibatches=2,
                     critic_minibatches=2, actor_microbatch_size=32, env_workers_per_bank=2)
    actor = registry.build(config.profile, seed=425, enabled_aux=config.enabled_aux).cuda()
    critic = DualLaneCritic(seed=10).cuda()
    opponents = [_policy_weights(registry.build(config.profile, seed=i)) for i in range(6)]

    def play(adaptive, graphs):
        settings = replace(config, pfsp_adaptive=adaptive, frozen_graph_rows=graphs, cuda_graphs=bool(graphs))
        league = settings.make_league()
        for i, model in enumerate(opponents):
            league.register(model, i*50)
        with Collector(actor, critic, settings.rollout(), league=league) as col:
            result = col.collect()
            if graphs:
                assert len(col.frozen_graph.streams) > 1 and not col.metrics['frozen_eager_calls']
                assert col.learner_graph.hits == settings.rollout().ticks
            else:
                assert col.learner_graph is None
            return result, [bank.learner_state for bank in col.banks], [bank.frozen_state for bank in col.banks]

    baseline, live, frozen = play(False, 0)
    parallel, actual, other = play(False, 64)
    _same(baseline, parallel)
    _same_states(live, actual)
    _same_states(frozen, other)
    adaptive, combined, _ = play(True, 64)
    for key in ('both_actions', 'opponent_slots', 'accepted', 'dones', 'packed', 'v'):
        assert torch.equal(getattr(baseline, key), getattr(adaptive, key)), key
    for key in ('actions', 'old_logp', 'learner_valid', 'free', 'prev_actions', 'obs_belief'):
        assert torch.equal(getattr(baseline, key), getattr(adaptive, key)[:, :, :28]), key
    for a, b, pair in zip(live, frozen, combined):
        for key in pair:
            expected = torch.cat((a[key].unflatten(0, (4, 28)), b[key].unflatten(0, (4, 4))), 1)
            assert torch.equal(pair[key], expected.flatten(0, 1)), key


@torch.no_grad()
def test_balanced_frozen_trajectory(cfg):
    cfg = replace(cfg, envs_per_chip=8, workers=2, frozen_graph_budget_rows=64)
    actor = registry.build("rs_3m_gru", seed=300, enabled_aux=cfg.enabled_aux).cuda()
    critic = DualLaneCritic(seed=10).cuda()
    snapshots = [_policy_weights(registry.build("rs_3m_gru", seed=i)) for i in range(6)]

    def play(rows):
        league = League(cfg.seed, cfg.envs_per_chip, deck_pool=cfg.pool, deck=cfg.deck, pfsp_reuse_pairs=1)
        for i, model in enumerate(snapshots):
            league.register(model, i*50)
        with Collector(actor, critic, replace(cfg, frozen_graph_rows=rows), league=league) as c:
            batch = c.collect()
            states = [bank.frozen_state for bank in c.banks]
            if rows:
                assert c.metrics["frozen_graph_shapes"] >= 2
                assert not c.metrics["frozen_eager_calls"]
        return batch, states

    reference, old = play(0)
    accelerated, new = play(64)
    _same(reference, accelerated)
    _same_states(old, new)
