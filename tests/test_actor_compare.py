"""Same native rollouts, 32-step PPO replay and graph backward for each installed arm.

No optimizer steps, published weights, or training runs.
"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, registry
from crrlv2.profiles import load_profile
from crrlv2.training import live, ppo, sequences
from crrlv2.training.collector import Collector, RolloutConfig
from crrlv2.training.learner import Learner
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import prepare_targets
from crrlv2.training.schedules import training_schedule


@pytest.mark.parametrize('name', ('legacy_tf', 'legacy_v2', 'astra_v2', 'claude_v2', 'gemini_v2',
                                   'legacy_v3', 'astra_v3'))
def test_classic6_device_profiles_preserve_recipe(name):
    folder = ROOT / 'configs/actor_compare' / name
    base = load_profile(folder)
    common = load_profile(ROOT / 'configs/board_v2_ablation/old_recipe.cfg')
    assert base == replace(common, profile=name)
    assert registry.is_board(name) == (name not in ('legacy_tf', 'legacy_v2', 'legacy_v3'))
    assert registry.layout_digest(name) == registry.layout_digest(registry.build(base.profile))
    for device in ('rtx5090', 'rtx5080'):
        tuned = load_profile(folder / f'{device}.cfg')
        assert tuned == replace(
            base,
            actor_microbatch_size=tuned.actor_microbatch_size,
            critic_microbatch_size=tuned.critic_microbatch_size,
            critic_inference_batch_size=tuned.critic_inference_batch_size,
            frozen_graph_rows=tuned.frozen_graph_rows,
            frozen_graph_budget_rows=tuned.frozen_graph_budget_rows,
        )


def test_legacy_v2_baseline_lr_only():
    folder = ROOT / 'configs/actor_compare/legacy_v2'
    old = load_profile(folder / 'rtx5090.cfg')
    baseline = load_profile(ROOT / 'configs/baseline')
    arm = load_profile(folder / 'rtx5090_constant_lr.cfg')
    assert arm == replace(old, warmup_updates=baseline.warmup_updates, lr_floor=baseline.lr_floor)
    assert arm.lr_peak == arm.lr_floor == .00015
    assert arm.card_entropy_weight == .006 and arm.card_uniform_kl_weight == 0

    def schedule(cfg, u):
        return training_schedule(u - 1, (u - 1) * 98_304, cfg.total_frames,
                                 **cfg.learner()['schedule_options'])

    # Check the actual warmup boundary, the comparison snapshots and the original floor.
    for u in (1, 40, 50, 750, 875, 1222):
        actual, reference = schedule(arm, u), schedule(old, u)
        assert actual['lr'] == schedule(baseline, u)['lr']
        assert actual == dict(reference, lr=actual['lr'])
        if u >= 750:
            assert actual['lr'] > reference['lr']


def test_legacy_v2_constant_exploration():
    folder = ROOT / 'configs/actor_compare/legacy_v2'
    lr_only = load_profile(folder / 'rtx5090_constant_lr.cfg')
    arm = load_profile(folder / 'rtx5090_constant.cfg')
    assert arm == replace(lr_only, wait_entropy_weight=0., card_entropy_weight=0.,
                         card_uniform_kl_weight=.002, tile_entropy_weight=.002,
                         tile_entropy_mid_ratio=1., tile_entropy_end_ratio=1.)
    learner = arm.learner()
    assert learner['critic_lr_mult'] == 2. and learner['ppo_options']['card_uniform_kl_weight'] == .002
    assert learner['ppo_options']['card_entropy_weight'] == learner['ppo_options']['wait_entropy_weight'] == 0.
    for u in (1, 49, 50, 51, 245, 750, 875, 1222, 10_000, 60_000):
        s = training_schedule(u - 1, (u - 1) * 98_304, arm.total_frames, **learner['schedule_options'])
        assert s['lr'] == pytest.approx(.00015 * min(u / 50., 1.))
        assert s['beta_tile'] == .002 and s['beta_prior'] == 0.


@pytest.mark.parametrize('name', registry.VARIANTS)
def test_comparison_recipe(name):
    run = load_profile(ROOT/'configs/actor_compare'/name)
    common = load_profile(ROOT/'configs/board_v2_ablation/old_recipe.cfg')
    assert run == replace(common, profile=name)
    assert run.bptt_steps == 32 and run.wait_bias_init == 0 and registry.is_board(name)
    with torch.no_grad():
        actor = registry.build(name, seed=642, enabled_aux=run.enabled_aux)
        pure = registry.build(name, seed=642)
        keys = registry.public_parameter_keys(actor)
        assert keys == registry.parameter_map(pure).keys()
        actual = registry.parameter_map(actor)
        assert all(torch.equal(v, actual[k]) for k, v in registry.parameter_map(pure).items())
        assert all(k.startswith('aux.') for k in actual.keys() - keys)
        assert [id(x) for x in actor.parameters()] == [id(x) for x in actual.values()]


@pytest.mark.cuda
@pytest.mark.parametrize('name', (*registry.VARIANTS, 'legacy_v3', *registry.MEMENTO))
def test_replay_and_ppo_backward_without_updates(name):
    run = load_profile(ROOT/'configs/actor_compare'/name)
    cfg = RolloutConfig(envs_per_chip=4, ticks=128, bptt_steps=32, enabled_aux=run.enabled_aux,
                        cuda_graphs=True, frozen_graph_rows=8, workers=2)
    initial = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actor = registry.build(name, seed=3, enabled_aux=run.enabled_aux, dynamics=run.predict_dynamics).cuda()
        critic = DualLaneCritic(seed=7).cuda()
        learner = Learner(actor, critic, **run.learner())
        before = [p.detach().clone() for p in actor.parameters()]
        with Collector(actor, critic, cfg) as collector, torch.no_grad():
            batch = collector.collect()
            assert not collector.metrics['faults'] and batch.valid.all()
            data, _, _ = prepare_targets(batch, TerminalReplay(), seed=np.random.SeedSequence(11),
                                         replay_mix_frac=0., profile=name, dynamics_weight=run.dynamics_weight)
            state = collector.banks[0].learner_state
            restored = actor.initial_state(len(state['echo']), 'cuda')
            live._restore_tensors(restored, live._host(state))
            assert all(torch.equal(state[k], restored[k]) for k in state)

            def evaluate(chunk):
                return sequences.forward(actor, chunk, enabled_aux=run.enabled_aux, penalty=True)

            diffs = []
            groups = sequences.groups(cfg.ticks, 32, 32, np.random.default_rng(2), batch.sequences)
            for ticks in groups:
                for b in sequences.microbatches(data, ticks, 256):
                    out = learner.graphs.evaluate(b, evaluate)
                    options, tiles = ppo.actor_masks(b)
                    assert torch.equal(options, out.act[:, 1:] > -1e8)
                    assert torch.equal(tiles, out.tile > -1e8)
                    lp = ppo.logps(out, options, tiles)
                    diffs.append((ppo.selected(lp, b['actions']) - b['old_logp']).abs())
            errors = torch.cat(diffs)
            assert errors.shape == (3072, 2)
            print(name, 'maximum logp replay error (action, tile)', errors.amax(0).tolist())

        # Include the current actor, its EMA reference and all active auxiliary heads.
        # Call backward directly. Learner._accumulate would also update the weights.
        counts = ppo.actor_counts(b)
        betas = counts.new_tensor([0., run.tile_entropy_weight])
        def backward(chunk):
            prior, tile = chunk['betas'].unbind()
            return learner._backward('ppo', chunk, chunk['counts'], prior, tile, None)

        actor.zero_grad(set_to_none=True)
        ok, terms = backward(dict(b, counts=counts, betas=betas))
        assert ok and terms['loss'].isfinite()
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in actor.parameters()]
        assert learner.graphs.begin()
        ok, replay = learner.graphs.backward('ppo', b, counts, betas, None, True, backward)
        assert ok and torch.equal(terms['loss'], replay['loss'])
        for (key, p), ref, original in zip(actor.named_parameters(), gradients, before):
            assert torch.equal(p, original), key
            assert torch.equal(p.grad, ref) and p.grad.isfinite().all(), key
        assert learner.graphs.flat.norm() > 0
        assert errors.max() <= .02, errors.amax(0)
    finally:
        torch.use_deterministic_algorithms(initial)
