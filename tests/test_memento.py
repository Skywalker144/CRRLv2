"""Action binding is causal, public, per seat and invariant to sequence cuts."""
from dataclasses import replace

import pytest
import torch

from crrl.env.schema import ROOT
from crrl.models import registry
from crrl.models.primitives import BF16, FP32, rms
from crrl.models.recurrent_state import mirror_echo, mirror_state
from crrl.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrl.profiles import load_profile
from crrl.training import live
from test_legacy_v2_actor import _scene, _trace


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_v2_value_dynamics_ablation():
    control = load_profile(ROOT/'configs/actor_compare/memento_v2/rtx5090.cfg')
    assert (control.actor_value_weight, control.dynamics_weight) == (.0015, .04)
    for arm, value, dynamics in [('A', .05, .04), ('B', .0015, 0.), ('C', .05, 0.)]:
        cfg = load_profile(ROOT/'configs/memento_v2_value_dynamics'/f'{arm}.cfg')
        assert cfg == replace(control, actor_value_weight=value, dynamics_weight=dynamics)
        assert cfg.predict_dynamics == bool(dynamics)


def test_same_ppo_recipe_and_shared_initialization():
    actors = []
    for name in registry.MEMENTO:
        folder = ROOT/'configs/actor_compare'/name
        base = load_profile(folder)
        assert base.pool == 'classic6' and base.seed == 642
        assert base.bptt_steps == 32 and not base.ppg_every and base.dynamics_weight == .04
        assert base.auto_plot and base.eval_every == 50 and base.probe_games == 8
        assert not base.max_hours and not base.updates and base.total_frames == 6_000_000_000
        assert base.wait_bias_init == base.elixir_prior_kl_weight == base.full_elixir_leak_weight == 0
        assert base.lr_peak == base.lr_floor == .0001 and base.warmup_updates == 50
        assert base.card_uniform_kl_weight == base.tile_entropy_weight == .002
        assert base.tile_entropy_mid_ratio == base.tile_entropy_end_ratio == 1.
        for gpu in (5080, 5090):
            cfg = load_profile(folder/f'rtx{gpu}.cfg')
            assert cfg == replace(base, actor_microbatch_size=cfg.actor_microbatch_size,
                                  critic_microbatch_size=cfg.critic_microbatch_size,
                                  critic_inference_batch_size=cfg.critic_inference_batch_size,
                                  equivalent_5090_factor=cfg.equivalent_5090_factor)
        actor = registry.build(name, seed=642)
        assert registry.public_shapes(name) == {k: tuple(v.shape) for k, v in actor.p.items()}
        assert not registry.is_board(name)
        assert ('cell' in registry.state_schema(name)) == (name == 'memento_lstm')
        actors.append(actor)
    a, b, v2, plan, v3 = actors
    assert "hist_val" not in registry.state_schema(v3)
    assert registry.layout_digest(v3) != registry.layout_digest(v2)
    assert registry.state_schema(plan) == registry.state_schema(v2)
    assert registry.layout_digest(plan) != registry.layout_digest(v2)
    for key in registry.public_parameter_keys(v2):
        assert torch.equal(v2.p[key], plan.p[key]), key
    for key, p in a.p.items():
        if key not in ('memory/x', 'memory/h', 'memory/bias'):
            assert torch.equal(p, b.p[key]), key
    assert registry.layout_digest(a) != registry.layout_digest(b)
    assert registry.layout_digest(v2) != registry.layout_digest(a)
    for key, param in a.p.items():
        if not key.startswith('memory/') or key in ('memory/action', 'memory/slot', 'memory/row', 'memory/col'):
            assert torch.equal(param, v2.p[key]), key


@pytest.mark.parametrize('gpu', (5080, 5090))
def test_v2_and_cycle_control_share_recipe(gpu):
    folder = ROOT/'configs/actor_compare'
    original = load_profile(folder/'memento_gru'/f'rtx{gpu}.cfg')
    control = load_profile(folder/'memento_gru'/f'rtx{gpu}_cycle.cfg')
    new = load_profile(folder/'memento_v2'/f'rtx{gpu}.cfg')
    assert original.opp_cycle_weight == .003
    assert control == replace(original, opp_cycle_weight=.012)
    assert new == replace(control, profile='memento_v2',
                          equivalent_5090_factor=1. if gpu == 5090 else 0.)


def test_v2_planner_supervision():
    tasks = {'opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'}
    args = dict(seed=642, mode=FP32, enabled_aux=tasks | {'value'}, dynamics=True)
    base = registry.build('memento_v2', **args)
    actor = registry.build('memento_v2_plan', **args)
    for key, weight in registry.parameter_map(base).items():
        if key not in {'aux/' + task for task in tasks}:
            assert torch.equal(weight, registry.parameter_map(actor)[key]), key
    u, echo, reset, _ = _trace(6)
    state = actor.initial_state(len(u), 'cpu')
    out, _, (_, _, g, *_) = actor(u, state, echo, reset, actor.enabled_aux, return_features=True)
    for name in actor.enabled_aux:
        expected = g @ actor.p['aux/' + name]
        pred = getattr(out, name + '_logits').reshape_as(expected)
        torch.testing.assert_close(pred, expected)
        grads = torch.autograd.grad(pred.square().mean(), (actor.p['memory/planner'],
                                    actor.p['memory/query']), retain_graph=True)
        assert all(p.isfinite().all() and p.norm() > 0 for p in grads)


def test_v2_memory_supervision_and_policy_read():
    # The four belief tasks must supervise the recurrent state directly.
    tasks = {'opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'}
    actor = registry.build('memento_v2', seed=642, mode=FP32, enabled_aux=tasks | {'value'})
    u, echo, reset, _ = _trace(6)
    out, state, (_, h, g, *_) = actor(u, actor.initial_state(len(u), 'cpu'), echo, reset,
                                      actor.enabled_aux, return_features=True)
    assert state['h_inv'].shape == (len(u), 256)
    for name in actor.enabled_aux:
        target = (rms(h) if name in tasks else g) @ actor.p['aux/' + name]
        torch.testing.assert_close(getattr(out, name + '_logits').reshape_as(target), target)
    read, query = actor.p['memory/planner'], actor.p['memory/query']
    loss = out.opp_cycle_logits.square().mean()
    to_read, to_query = torch.autograd.grad(loss, (read, query), allow_unused=True, retain_graph=True)
    assert to_read is None
    assert to_query.isfinite().all() and (to_query.norm(dim=-1) > 0).all()
    # The policy can still read through both tokens and learn what goes into the GRU.
    to_read, to_query = torch.autograd.grad(out.action_logits[..., 0].sum(), (read, query))
    assert to_read.isfinite().all() and (to_read.view(256, 2, 192).norm(dim=(0, 2)) > 0).all()
    assert to_query.isfinite().all() and (to_query.norm(dim=-1) > 0).all()


@pytest.mark.parametrize('name', registry.MEMENTO)
@pytest.mark.parametrize('mode', (FP32, BF16))
@torch.no_grad()
def test_replay_mirror_and_reset(name, mode):
    model = registry.build(name, seed=642, mode=mode)
    u, echo, reset, actions = _trace(12)
    initial = model.initial_state(len(u), 'cpu')
    whole, end = model(u, initial, echo, reset)
    assert list(initial) == list(end)
    state = initial
    for t in range(u.size(1)):
        state = registry.reset_rows(state, reset[:, t])
        out, state = model(u[:, t:t+1], state, state['echo'][:, None], reset[:, t:t+1])
        for k in ('action_logits', 'tile_logits'):
            torch.testing.assert_close(getattr(out, k)[:, 0], getattr(whole, k)[:, t], rtol=1e-5, atol=1e-5)
        if t < u.size(1) - 1:
            state = registry.record_action(state, u[:, t], actions[:, t])
        if t == 3:
            saved = live._host(state)
            state = registry.initial_state(name, len(u))
            live._restore_tensors(state, saved)
    torch.testing.assert_close(state, end, rtol=1e-5, atol=1e-5)
    mirror = mirror_public(u.flatten(0, 1)).view_as(u)
    other, final = model(mirror, mirror_state(initial), mirror_echo(echo), reset)
    torch.testing.assert_close(whole.action_logits, other.action_logits)
    rev = mirror_tiles(whole.tile_logits.flatten(0, 1), even_hands(u.flatten(0, 1)))
    torch.testing.assert_close(rev, other.tile_logits.flatten(0, 1))
    torch.testing.assert_close(mirror_state(end), final)
    # Cost, form, public ID and the old click flags cannot be used as features.
    fake = echo.clone()
    fake[..., [2, 3, 4, 6]] = 121
    junk = u.clone()
    junk[..., 3200:] = 555
    junk[..., 88:104] = 333
    changed, _ = model(junk, initial, fake, reset)
    torch.testing.assert_close(vars(changed), vars(whole), rtol=0, atol=0)


@pytest.mark.parametrize('name', registry.MEMENTO)
@torch.no_grad()
def test_identical_picture_different_sample(name):
    model = registry.build(name, seed=642, mode=FP32)
    u = _scene().repeat(5, 1)
    state = model.initial_state(len(u), 'cpu')
    state['orientation'].fill_(1)  # a prior asymmetric history, common to all seats
    first, encoded = registry.step(model, u, state)
    assert (first.act == first.act[:1]).all()
    actions = u.new_tensor([[1, 39], [1, 50], [2, 39], [0, 0], [5, 0]])
    state = registry.record_action(encoded, u, actions)
    following, new = registry.step(model, u, state)
    # No manual repeat mask and no acceptance bit. Card 1 remains legal.
    assert (following.act[:, 1] > -1e8).all()
    for x in (new['h_inv'], following.act, following.tile):
        assert (x[1:] - x[:1]).abs().flatten(1).amax(1).min() > 1e-6
    # Changing the clicked key in the old frame affects its owner alone.
    state['hand_keys'][:, 0] = 0
    state['site_keys'][:, 39] = 0
    _, perturbed = registry.step(model, u, state)
    assert (new['h_inv'] != perturbed['h_inv']).any(1).tolist() == [True, True, True, False, False]
    reset = torch.ones(len(u), dtype=torch.bool)
    _, cleared = registry.step(model, u, state, reset_before=reset)
    _, pristine = registry.step(model, u)
    torch.testing.assert_close(cleared, pristine, atol=0, rtol=0)


@pytest.mark.parametrize('name', registry.MEMENTO)
def test_bptt_reaches_the_selected_previous_token(name):
    actor = registry.build(name, seed=642, mode=FP32)
    u, echo, reset, _ = _trace(6)
    echo[:, 2, :2] = u.new_tensor([1, 39])
    _, _, (_, history, *_) = actor(u, actor.initial_state(len(u), 'cpu'), echo, reset,
                                    return_features=True)
    history[2].square().sum().backward()
    for k in ('action', 'cards', 'board', 'slot', 'row', 'col', 'h', 'x'):
        grad = actor.p[f'memory/{k}'].grad
        assert grad.isfinite().all() and grad.norm() > 0, k
