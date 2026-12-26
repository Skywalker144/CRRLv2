"""Board policy boundaries shared by training, PFSP and publication."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.profiles import load_profile
from crrlv2.publication import check_opponent, load_tensors, policy, public_digest, publish
from crrlv2.training import sequences
from crrlv2.training.learner import AdamW, host_params
from crrlv2.training.trainer import _policy_weights, shared_actor_weights


def test_network_names_and_paired_comparison():
    from crrlv2.experiment import experiment_plan
    assert registry.layout_digest('legacy_tf') == registry.layout_digest('rs_3m_gru')
    assert registry.build('legacy_tf').cfg.name == 'rs_3m_gru'
    for gpu, seed, micro in (('5090', 642, 256), ('5080', 643, 128)):
        plan = experiment_plan(ROOT / f'configs/board_compare/{gpu}.cfg')
        assert plan['max_hours'] * 2 < 9 and len(plan['slots']) == 1
        a, b = [load_profile(arm['profile']) for arm in plan['arms']]
        assert a.profile == 'board_tf' and not a.idm_weight
        assert a.seed == seed and a.actor_microbatch_size == micro and a.pool == 'classic6'
        assert (replace(a, profile='board_cnn') if gpu == '5090' else replace(a, idm_weight=.01)) == b


@pytest.fixture(scope='module', autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize('mode,micro', [('classic6', 256), ('xbow', 128)])
def test_board_rollout_alignment(mode, micro):
    cfg = load_profile(ROOT / f'configs/board_{mode}')
    baseline = load_profile(ROOT / f'configs/baseline_{mode}')
    assert cfg == replace(baseline, profile='board_cnn', max_hours=3., envs_per_chip=64,
                          rollout_steps_per_env=128, bptt_steps=128, actor_microbatch_size=micro,
                          frozen_graph_rows=128)
    rollout = cfg.rollout()
    assert rollout.cuda_graphs
    assert rollout.frozen_graph_rows == 4 * (rollout.envs_per_chip - rollout.self_play)
    tape = sequences.SequenceRollout(rollout, 'cpu')
    ids = torch.arange(98_304).reshape(4, 256, 96)
    tape.prev_actions[..., 0] = ids
    tape.reset_before.copy_(ids % 23 == 0)
    for bank in (0, 1):
        first = registry.initial_state(cfg.profile, 384)
        first['h'][:, 0] = ids[:, bank].flatten()
        first['c'][:, 0] = -ids[:, bank].flatten()
        tape.starts[bank] = first
    data = dict(sequences=tape, valid=torch.ones_like(ids, dtype=torch.bool), ids=ids)
    groups = sequences.groups(rollout.ticks, cfg.learner()['macro_ticks'], rollout.bptt_steps,
                              np.random.default_rng(3), tape)
    assert len(groups) == 8
    all_ids = []
    for group in groups:
        assert group.seats.numel() == 96
        for b in sequences.microbatches(data, group, micro):
            chunk = b['ids'].reshape(-1, 128)
            assert chunk.numel() == micro and torch.all(chunk.diff(dim=1) == 192)
            assert torch.equal(b['state']['h'][:, 0], chunk[:, 0])
            assert torch.equal(b['state']['c'][:, 0], -chunk[:, 0])
            assert torch.equal(b['prev_actions'][..., 0], chunk)
            assert torch.equal(b['reset_before'], chunk % 23 == 0)
            all_ids.append(b['ids'])
    assert torch.equal(torch.cat(all_ids).sort().values, ids.flatten())


@pytest.mark.parametrize('name', ['board_cnn', 'board_hybrid', 'board_tf'])
def test_board_heads_outside_publication_and_league(name, tmp_path):
    tasks = load_profile(ROOT / 'configs/board_classic6').enabled_aux
    model = registry.build(name, seed=np.random.SeedSequence(28), enabled_aux=tasks)
    public = _policy_weights(model)
    assert public.keys() == registry.public_parameter_keys(model)
    full = host_params(model)
    heads = full.keys() - public.keys()
    assert {k.split('.')[1] for k in heads} == tasks
    assert public_digest(full) == public_digest(public)
    path = publish(tmp_path / 'policies', model, 13)
    check_opponent(path, model.observation, 'board_hybrid')
    with pytest.raises(ValueError, match='Cannot mix'):
        check_opponent(path, model.observation, 'rs_3m_gru')
    deployed = policy(path, 'cpu').model
    assert public_digest(host_params(deployed)) == public_digest(full)
    assert registry.parameter_map(deployed).keys() == public.keys()
    assert registry.layout_digest(deployed) == registry.layout_digest(model)

    # A training-head sidecar must recover the entire tree, including the
    # multiple weight/bias tensors that share one six-permutation scorer.
    restored = registry.build(name, seed=29, enabled_aux=tasks)
    load_tensors(restored, path.read_bytes(), public.keys())
    load_tensors(restored, (tmp_path / 'analysis_heads' / path.name).read_bytes(), heads)
    for key, array in host_params(restored).items():
        np.testing.assert_array_equal(array, full[key])


def test_board_shared_initialization_and_phase_ownership():
    public = _policy_weights(registry.build('board_cnn', seed=11))
    actor = registry.build('board_cnn', seed=12, enabled_aux=('value', 'self_cycle'), wait_bias_init=1.5)
    expected = host_params(actor)
    merged = shared_actor_weights(actor, public)
    assert merged.keys() == expected.keys()
    assert merged['readout.wait.bias'].item() == 1.5
    for k in expected:
        reference = public[k] if k in public and k != 'readout.wait.bias' else expected[k]
        np.testing.assert_array_equal(merged[k], reference)
    opt = AdamW(actor, enabled_aux=('value',))
    inactive = torch.zeros_like(opt.m, dtype=torch.bool)
    for region in opt.inactive:
        inactive[region] = True
    for key, (_, mask) in zip(opt.keys, opt.parts(inactive)):
        assert torch.all(mask == key.startswith('aux.self_cycle.'))
