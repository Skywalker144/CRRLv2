"""Astra on delayed public frames, with no learner steps or parameter updates."""
from copy import deepcopy
from itertools import permutations

import pytest
import torch

from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.models.astra import STATE
from crrlv2.models.astra.memory import Memory, Timeline
from crrlv2.models.astra.policy import internal_weights
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution
from crrlv2.profiles import load_profile
from crrlv2.publication import publish, policy
from crrlv2.training import live
from crrlv2.training.graphs import ActorGraphs
from crrlv2.training.trainer import _policy_weights, shared_actor_weights
from test_board_tf_v2 import threats, small_cpu_batches, _run, _decode


AUX = ('value', 'opp_deck', 'opp_elixir', 'opp_cycle')


def actor():
    return registry.build('astra', seed=642, enabled_aux=AUX)


@torch.no_grad()
def test_public_weights_and_history_storage(threats, tmp_path):
    model = actor()
    cfg = load_profile(ROOT/'configs/actor_compare/astra')
    assert cfg.profile == 'astra' and cfg.wait_bias_init == 0 and set(cfg.enabled_aux) == set(AUX)
    assert model.deploy_count == 2978542 and registry.is_board('astra')
    assert set(model.core_fields) == set(STATE)
    public = _policy_weights(model)
    shared_actor_weights(model, public)
    for k, p in registry.parameter_map(registry.build('astra', seed=642)).items():
        assert torch.equal(torch.from_numpy(public[k]), p)
    with pytest.raises(ValueError):
        registry.build('astra', wait_bias_init=1.)
    path = publish(tmp_path/'policies', model, 1)
    pure = policy(path, 'cpu').model
    assert not pure.enabled_aux and set(registry.parameter_map(pure)) == set(public)
    assert all(not k.startswith('aux.') for k in public)
    expected, state = _run(model, threats)
    got, _ = _run(pure, threats)
    assert torch.equal(expected.action_logits, got.action_logits)
    assert torch.equal(expected.tile_logits, got.tile_logits)
    assert sum(x[0].numel()*x.element_size() for x in state.values()) == 137684
    saved = live._host(state)
    restored = model.initial_state(3, 'cpu')
    live._restore_tensors(restored, saved)
    assert all(torch.equal(x, restored[k]) for k, x in state.items())


@torch.no_grad()
def test_all_slot_and_deck_permutations(threats):
    model = actor()
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    x = _decode(model, threats[:1, 9].expand(n, -1))
    y = deepcopy(x)
    ids = torch.arange(n)[:, None]
    order = torch.stack([torch.randperm(8, generator=torch.Generator().manual_seed(i)) for i in range(n)])
    for k in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(y, k)[:, :8] = getattr(x, k)[ids, order]
    inverse = order.argsort(1)
    y.hand = inverse.gather(1, x.hand.gather(1, slots))
    y.preview = inverse[torch.arange(n), x.preview]
    for k in ('even', 'spell', 'legal'):
        setattr(y, k, getattr(x, k)[ids, slots])
    state = model.initial_state(n, 'cpu')
    state = {k: state[k] for k in STATE}
    reset = torch.ones(n, 1, dtype=torch.bool)
    a, sa = model.core(x, state, reset, AUX)
    b, sb = model.core(y, state, reset, AUX)
    act = torch.cat((slots[:, :1]*0, slots+1, torch.tensor([[5, 6]]).expand(n, -1)), 1)
    assert torch.equal(a.action_logits[:, 0][ids, act], b.action_logits[:, 0])
    assert torch.equal(a.tile_logits[:, 0][ids, slots], b.tile_logits[:, 0])
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    for k in AUX:
        assert torch.equal(getattr(a, k+'_logits'), getattr(b, k+'_logits'))


@torch.no_grad()
def test_reflection_and_type_channel(threats):
    model = actor()
    u, v = threats[:2], threats[[2, 1]]
    a, x = _run(model, u, AUX)
    b, y = _run(model, v, AUX)
    direct = distribution(a.flatten_time(), u.flatten(0, 1))
    mirror = distribution(b.flatten_time(), v.flatten(0, 1))
    assert torch.equal(direct.act, mirror.act)
    assert torch.equal(direct.tile[:13], mirror_tiles(mirror.tile[:13], even_hands(u[0])))
    assert all(torch.equal(x[k], y[k]) for k in STATE)
    assert not torch.equal(x['history'][0], x['history'][1])
    assert torch.equal(x['history'][0, :-4], x['history'][1, :-4])
    obs = _decode(model, threats[:, 9])
    record = model.core.records
    _, _, old = record(obs)
    obs.units.features[..., 1:3].add_(.13)
    obs.units.features[..., 8].mul_(.75)
    _, _, new = record(obs)
    assert torch.equal(new, old)
    assert not torch.equal(record.types(old)[0], record.types(old)[1])


def test_causal_window_and_learned_clock():
    m = Memory()
    with torch.no_grad():
        m.relative.normal_()
    torch.manual_seed(53)
    q = torch.randn(1, 6, 256)
    archive = torch.randn(1, 191, 256).bfloat16()
    evidence = torch.randn(2, 256)
    reset = torch.zeros(1, 2, dtype=torch.bool)
    clock = Timeline(reset, ~reset, torch.tensor([191]))
    src = archive.detach().requires_grad_()
    reads, _ = m.retrieve(clock, evidence, q.expand(2, -1, -1), src)
    reads[1].square().sum().backward()
    assert src.grad[0, 0].count_nonzero() == 0  # 192 frames ago
    assert src.grad[0, 1].norm() > 0          # 191 frames ago
    assert m.rate.weight.grad.norm() > 0
    assert m.relative.grad.norm() > 0
    other = evidence.clone()
    other[1] += 54
    changed, _ = m.retrieve(clock, other, q.expand(2, -1, -1), src)
    assert torch.equal(reads[0], changed[0])


def test_internal_weights_empty_and_shift():
    even = torch.tensor([[False, True, False, True]])
    mask = torch.rand(1, 4, 576) < .1
    mask[:, 3] = False
    mask[:, 1, :18] = mask[:, 1, ::18] = False
    mask = mask | mirror_tiles(mask, even)
    z = torch.randn(mask.shape, requires_grad=True)
    def weight(x):
        return internal_weights(x, mask, even, torch.tensor([True]))
    p = weight(z)
    torch.testing.assert_close(p, weight(z + torch.randn(1, 4, 1)*4))
    assert torch.equal(p, mirror_tiles(p, even))
    assert torch.isfinite(p).all() and p[~mask].count_nonzero() == 0
    (p*torch.randn_like(p)).sum().backward()
    assert z.grad.isfinite().all() and z.grad[mask].norm() > 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@torch.no_grad()
def test_step_chunk_reset_and_blank(threats, device):
    model = actor().to(device)
    u = threats[:2].repeat(1, 3, 1)[:, :32].contiguous().to(device)
    reset = torch.zeros(2, 32, device=device, dtype=torch.bool)
    reset[:, [0, 13, 26]] = True
    state = model.initial_state(2, device)
    echo = state['echo'][:, None].expand(-1, 32, -1)
    raw, expected = model(u, state, echo, reset, AUX)
    assert all(not x.count_nonzero() for x in state.values())
    assert expected['length'].tolist() == [5, 5]
    assert not expected['history'][:, :-5].count_nonzero()
    assert raw.action_logits.isfinite().all() and raw.tile_logits.isfinite().all()
    parts = []
    for i in range(32):
        cur, state = model(u[:, i:i+1], state, echo[:, i:i+1], reset[:, i:i+1], AUX)
        parts.append(cur)
        if i in (0, 13, 26):
            assert all(not state[k].count_nonzero() for k in STATE)
    for k in ('action_logits', 'tile_logits', *(task+'_logits' for task in AUX)):
        x = getattr(raw, k)
        y = torch.cat([getattr(z, k) for z in parts], 1)
        torch.testing.assert_close(x, y, atol=.04 if device == 'cuda' else 1e-5, rtol=1e-4)
    torch.testing.assert_close(expected['h'], state['h'], atol=.01 if device == 'cuda' else 1e-5, rtol=0)
    # This input contains an actual blank frame and an internal reset.
    mixed = u.clone()
    mixed[:, :13] = u[:, :13].flip(0)
    after, _ = model(mixed, model.initial_state(2, device), echo, reset, AUX)
    assert torch.equal(after.action_logits[:, 13:], raw.action_logits[:, 13:])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_backward_and_cuda_graph(threats, device):
    model = actor().to(device)
    graph = ActorGraphs(model) if device == 'cuda' else None
    state = model.initial_state(3, device)
    reset = torch.zeros(3, 4, device=device, dtype=torch.bool)
    reset[:, 0] = True
    data = dict(state=state, reset_before=reset, prev_actions=state['echo'][:, None].repeat(1, 4, 1))
    for k in ('valid', 'actions', 'old_logp', 'adv', 'g'):
        data[k] = torch.zeros(12, device=device)
    def backward(batch):
        raw, _ = model(batch['packed'], batch['state'], batch['prev_actions'], batch['reset_before'], AUX)
        loss = sum(x.float().square().mean() for x in vars(raw).values()
                   if x is not None and x.is_floating_point())
        loss.backward()
        return loss.detach()

    initial = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for start in (0, 8):
            data['packed'] = threats[:, start:start+4].contiguous().to(device)
            model.zero_grad(set_to_none=True)
            expected = backward(data)
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
            if graph is not None:
                grads = {k: p.grad.clone() for k, p in model.named_parameters()}
                assert graph.begin()
                got = graph.backward('ppo', data, data['g'], expected.new_zeros(2), None, True, backward)
                assert torch.equal(expected, got)
                for k, p in model.named_parameters():
                    assert torch.equal(p.grad, grads[k]), k
    finally:
        torch.use_deterministic_algorithms(initial)
