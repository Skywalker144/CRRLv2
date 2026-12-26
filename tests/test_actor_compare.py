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
@pytest.mark.parametrize('name', registry.VARIANTS)
def test_replay_and_ppo_backward_without_updates(name):
    run = load_profile(ROOT/'configs/actor_compare'/name)
    cfg = RolloutConfig(envs_per_chip=4, ticks=128, bptt_steps=32, enabled_aux=run.enabled_aux,
                        cuda_graphs=True, frozen_graph_rows=8, workers=2)
    initial = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actor = registry.build(name, seed=3, enabled_aux=run.enabled_aux).cuda()
        critic = DualLaneCritic(seed=7).cuda()
        learner = Learner(actor, critic, **run.learner())
        before = [p.detach().clone() for p in actor.parameters()]
        with Collector(actor, critic, cfg) as collector, torch.no_grad():
            batch = collector.collect()
            assert not collector.metrics['faults'] and batch.valid.all()
            data, _, _ = prepare_targets(batch, TerminalReplay(), seed=11, replay_mix_frac=0.)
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
