"""CPU checks for the unregistered Astra V2 core. No optimizer or league."""
from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
import torch

from crrlv2.board_policy import board_distribution
from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.models.astra_v2 import Actor, STATE
from crrlv2.models.astra_v2.arena import _splat
from crrlv2.models.board_input import BoardFrames, Marks
from crrlv2.models.board_player import BoardPlayer
from crrlv2.models.primitives import FP32
from crrlv2.models.recurrent_state import action_echo, mirror_echo
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution, legal_masks


AUX = ('value', 'opp_deck', 'opp_cycle', 'opp_elixir')
ALL = AUX + ('self_cycle',)


@pytest.fixture(scope='module', autouse=True)
def deterministic_cpu():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(642)
            yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
        torch.set_num_threads(threads)


def _model(tasks=ALL):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(642)
        return Actor(enabled_aux=tasks)


def _state(batch, *, wrapped=False):
    state = {k: torch.zeros((batch, *shape), dtype=dtype) for k, (shape, dtype) in STATE.items()}
    if wrapped:
        state.update(echo=torch.zeros(batch, 7, dtype=torch.int32),
                     orientation=torch.zeros(batch, dtype=torch.int32))
    return state


def _frames(n):
    """Small native-layout example with overlapping effects, gaps and a copied card."""
    gen = torch.Generator().manual_seed(97)

    def rand(*shape):
        return torch.rand(n, *shape, generator=gen)

    def marks(sites, kinds, width):
        features = rand(len(kinds), width)
        return Marks(torch.tensor(sites).repeat(n, 1), torch.tensor(kinds).repeat(n, 1), features)

    units = marks([150, 151, 870, 0], [500, 501, 502, 0], 40)
    effects = marks([75, 75, 0], [900, 901, 0], 16)
    areas = marks([74, 75], [1200, 1201], 16)
    traces = marks([75, 75], [900, 901], 16)
    units.features[:, 0, [3, 32, 33]] = torch.tensor([0., 0., 1.])
    cover = torch.zeros(n, 65, 37, 2, dtype=torch.bool)
    cover[:, 1:5, 1:4] = True
    ids = torch.tensor([5, 12, 123, 3, 10, 8, 11, 6, 0, 5, 150, 151, 10, 0, 0, 0]).repeat(n, 1)
    copied = torch.zeros_like(ids)
    copied[:, 2] = 5
    valid = ids != 0
    valid[:, 8] = True
    located = torch.zeros_like(valid)
    located[:, 9:13] = True
    hand = torch.tensor([0, 2, 3, 4]).repeat(n, 1)
    hand[0, -1] = -1
    preview = torch.ones(n, dtype=torch.long)
    preview[0] = -1
    legal = rand(4, 576) > .3
    legal[0, 0] = False
    return BoardFrames(
        units, effects, traces, rand(65, 37, 5), rand(32, 18, 8), ids, copied, rand(16, 64),
        rand(8, 2, 33), valid, rand(16, 2)*torch.tensor([18, 32]), located, hand, preview,
        torch.tensor([False, False, True, False]).repeat(n, 1), legal,
        torch.tensor([True, False]).repeat(n, 1), torch.ones(n, dtype=torch.int32),
        areas=areas, cover=cover.flatten(1, 2), spell=torch.zeros(n, 4, dtype=torch.bool))


@torch.no_grad()
def test_layout_and_auxiliary_independence():
    full, deploy = _model(), _model(())
    public = {k: p for k, p in full.named_parameters() if not k.startswith('aux.')}
    assert public.keys() == deploy.state_dict().keys()
    assert all(torch.equal(public[k], v) for k, v in deploy.named_parameters())
    assert all(p.dtype == torch.float32 and p.device.type == 'cpu' for p in full.parameters())
    assert sum(p.numel() for p in public.values()) == 1_972_704
    assert sum(p.numel() for p in _model(AUX).aux.parameters()) == 219_504
    assert sum(p.numel() for p in full.aux.parameters()) == 222_198
    assert sum(x.numel()*x.element_size() for x in _state(1, wrapped=True).values()) == 10_273
    deploy.load_state_dict(public, strict=True)
    inputs = (_frames(6), _state(2), torch.zeros(2, 3, dtype=torch.bool))
    out, new = full(*inputs, ALL)
    pure, end = deploy(*inputs)
    subset, _ = full(*inputs, ('opp_elixir',))
    sizes = [(7,), (4, 576), (51,), (124,), (124, 5), (21,), (6,)]
    for key, shape in zip(('action', 'tile', *ALL), sizes):
        value = getattr(out, key + '_logits')
        assert value.shape == (2, 3, *shape) and value.dtype == torch.float32
        assert torch.isfinite(value).all()
        if key in ALL:
            assert getattr(pure, key + '_logits') is None
            assert (getattr(subset, key + '_logits') is None) == (key != 'opp_elixir')
        else:
            assert torch.equal(value, getattr(pure, key + '_logits'))
    for k, x in inputs[1].items():
        assert x.shape == new[k].shape and x.dtype == new[k].dtype
        assert torch.equal(new[k], end[k])
    with pytest.raises(ValueError):
        deploy(*inputs, AUX)
    with pytest.raises(ValueError):
        Actor(('unknown',))


@pytest.mark.parametrize('bf16', [False, True])
def test_legality_and_gradients(bf16, monkeypatch):
    # oneDNN on AVX2_VNNI_2 supports the BF16 forward but rejects its
    # convolution backward. Exercise the BF16 case with native CPU ops.
    if bf16:
        monkeypatch.setattr(torch.backends.mkldnn, 'enabled', False)
    model = _model()
    obs = _frames(6)
    state = _state(2)
    reset = torch.tensor([[True, False, False], [False, True, False]])
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        out, nxt = model(obs, state, reset, ALL)
    assert all(x.dtype == torch.float32 and x.isfinite().all() for x in vars(out).values())
    assert {k: x.dtype for k, x in nxt.items()} == {k: x.dtype for k, x in state.items()}
    policy = board_distribution(out, obs)
    legal = obs.tile_mask()
    assert not legal[:, 2, :18].any() and not legal[:, 2, ::18].any()
    assert not legal[0, [0, 3]].any()
    assert (policy.tile[~legal] == -1e9).all() and (policy.tile[legal] > -1e9).all()
    assert (policy.act[0, [1, 4, 6]] == -1e9).all()
    assert (policy.act[0, [0, 2, 3, 5]] > -1e9).all()
    action_loss = -policy.act.log_softmax(-1)[:, 2].mean()
    query = model.decision.placement.query.weight
    tile_grad, read_grad = torch.autograd.grad(action_loss, query, retain_graph=True)[0].chunk(2)
    assert not tile_grad.count_nonzero() and read_grad.norm() > 0
    placement_loss = -policy.tile.log_softmax(-1)[legal].mean()
    loss = action_loss + placement_loss + sum(getattr(out, k+'_logits').square().mean() for k in ALL)
    loss.backward()
    assert loss.isfinite()
    for k, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), k
    assert model.decision.budget.margin.weight.grad.norm() > 0
    assert query.grad[:32].norm() > 0 and model.memory.recurrent.weight.grad.norm() > 0


def test_overlapping_splats_and_edges():
    points = torch.tensor([[[0., 0.], [18., 32.], [1., 1.], [1., 1.]]])
    values = torch.tensor([[[1.], [2.], [3.], [1.]]], requires_grad=True)
    grid = _splat(points, values)
    assert grid[0, 0, 0] == 2 and grid[0, -1, -1] == 2 and grid[0, 1, 1] == 1
    assert torch.equal(grid, _splat(points.flip(1), values.flip(1)))
    assert grid.sum() == values.sum()
    grid.sum().backward()
    assert torch.equal(values.grad, torch.ones_like(values))


@torch.no_grad()
def test_pair_costs_are_hypotheses_and_do_not_mask_choices():
    obs = _frames(2)
    obs.attributes[:, 8, 5] = .65
    obs.attributes[:, 9, 3] = .4
    obs.valid[0, 9] = False
    obs.attributes[:, :8, 32] = torch.arange(1, 9) * .1
    obs.attributes[:, 10:12, 5] = .2
    obs.legal.fill_(True)
    legal = obs.tile_mask()
    model = _model(())
    margins = []
    model.decision.budget.margin.register_forward_pre_hook(lambda mod, args: margins.append(args[0]))
    out, _ = model(obs, _state(2), torch.zeros(2, 1, dtype=torch.bool))
    assert torch.equal(obs.tile_mask(), legal)
    # The first hand in sorted order is base ID 3 (cost .4). The first
    # skill costs .2. With .65 free, both possibilities must reach the model.
    torch.testing.assert_close(margins[0][1, 1, 4], torch.tensor([.05, -.35, .05, .35]))
    torch.testing.assert_close(margins[0][0, 1, 4], torch.tensor([.05, .05, .05, .05]))
    torch.testing.assert_close(margins[0][1, 0, 6], torch.tensor([.45, .05, .45, .05]))
    assert (board_distribution(out, obs).act[1, :6] > -1e9).all()


@pytest.fixture(scope='module')
def player():
    # The existing Board v2 decoder supplies the same public static tables.
    # Install the core only on this private instance, without registry changes.
    wrapper = BoardPlayer('board_tf_v2', seed=642, mode=FP32, enabled_aux=ALL)
    wrapper.core, wrapper.core_fields = _model(), tuple(STATE)
    return wrapper.eval()


@pytest.fixture(scope='module')
def native():
    """Both delayed seats, including a real click, its echo and later execution."""
    frames, history = [], []
    previous = torch.zeros(2, 7, dtype=torch.int32)
    with vector(1, workers=1) as env:
        env.set_env_decks(0, fixed('xbow'), fixed('hog-cycle'))
        env.set_env_next_seed(0, 642, swap_player_words=False)
        env.reset()
        delay = OpeningReaction()
        for i in range(32):
            packet = env.pack_v4(board=True)
            assert not packet.fault.any()
            u = torch.from_numpy(delay.push(packet.packed).packed.view(np.int32))
            frames.append(u)
            history.append(previous)
            actions = torch.zeros(2, 2, dtype=torch.int32)
            if i == 3:
                _, tiles = legal_masks(u)
                even = even_hands(u)
                for side in range(2):
                    playable = tiles[side].any(-1)
                    choices = (playable & even[side]) if side == 0 else playable
                    hand = choices.nonzero()[0, 0]
                    cell = (tiles[side, hand] & (torch.arange(576) % 18 < 8)).nonzero()[0, 0]
                    actions[side, 0], actions[side, 1] = hand + 1, cell
            previous = action_echo(u, actions)
            s, p = actions.numpy().T.copy()
            step = env.step_v4(s[:1], p[:1], s[1:], p[1:], board=True)
            assert step.accepted.all() and not step.fault.any()
    packed, echo = torch.stack(frames, 1), torch.stack(history, 1)
    assert packed[:, :4, 177].tolist() == [[0, 80, 85, 90]]*2
    assert echo[0, 4, 5] == 1
    return packed, echo


def _run(player, u, echo, reset=None, state=None):
    if reset is None:
        reset = torch.zeros(u.shape[:2], dtype=torch.bool)
        reset[:, 0] = True
    if state is None:
        state = _state(len(u), wrapped=True)
    return player(u, state, echo, reset, ALL)


@torch.no_grad()
def test_native_causality_chunks_resets_and_seats(player, native):
    u, echo = (a.clone() for a in native)
    reset = torch.zeros(2, 32, dtype=torch.bool)
    reset[:, 0] = True
    reset[0, 13] = True
    reset[1, 23] = True
    u[0, 13:], echo[0, 13:] = native[0][0, :19], native[1][0, :19]
    # The other reset starts with a visible frame and an obsolete echo.
    echo[1, 23] = echo[1, 4]
    initial = _state(2, wrapped=True)
    for x in initial.values():
        x.fill_(1)
    saved = deepcopy(initial)
    expected, end = _run(player, u, echo, reset, initial)
    assert all(torch.equal(v, saved[k]) for k, v in initial.items())
    assert all(v.isfinite().all() for v in vars(expected).values())

    for cuts in (range(1, 33), [3, 11, 14, 22, 31, 32]):
        start, state = 0, initial
        for stop in cuts:
            sl = slice(start, stop)
            out, state = _run(player, u[:, sl], echo[:, sl], reset[:, sl], state)
            for key, values in vars(expected).items():
                torch.testing.assert_close(getattr(out, key), values[:, sl], atol=1e-5, rtol=1e-4)
            if stop in (1, 14):
                assert all(not state[key][0].count_nonzero() for key in STATE)
            start = stop
        for key in end:
            torch.testing.assert_close(state[key], end[key], atol=1e-5, rtol=1e-4)

    # Change one seat's future, before its reset. The other seat and the
    # post-reset trajectory must remain independent, even in one batched GEMM.
    changed, altered = u.clone(), echo.clone()
    changed[0, 7:13], altered[0, 7:13] = u[1, 7:13], echo[1, 7:13]
    got, after = _run(player, changed, altered, reset, initial)
    assert not torch.equal(got.tile_logits[0, 7:13], expected.tile_logits[0, 7:13])
    for key, values in vars(expected).items():
        x = getattr(got, key)
        assert torch.equal(x[1], values[1])
        assert torch.equal(x[0, :7], values[0, :7])
        assert torch.equal(x[0, 13:], values[0, 13:])
    assert all(torch.equal(end[k], after[k]) for k in end)
    fresh = echo[1:, 23:].clone()
    fresh[:, 0] = 0
    alone, _ = _run(player, u[1:, 23:], fresh)
    for key, values in vars(expected).items():
        torch.testing.assert_close(getattr(alone, key), values[1:, 23:], atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_native_blank_click_and_physical_reflection(player, native):
    u, history = (a[:, :5].clone() for a in native)
    # Until the first click, both seats have symmetric public histories.
    assert not u[:, :, 188].any()
    # Make the final physical legal maps asymmetric and reflect them too.
    even = even_hands(u[:, -1])
    shifts = torch.arange(32, dtype=torch.int32)
    original = ((u[:, -1, 104:176, None] >> shifts) & 1).reshape(2, 4, 576)
    original[:, :, ::18] = 0
    reflected = u.clone()
    for packet, mask in ((u, original), (reflected, mirror_tiles(original, even))):
        packet[:, -1, 104:176] = (mask.reshape(2, 72, 32) << shifts).sum(-1, dtype=torch.int32)
    a, sa = _run(player, u, history)
    b, sb = _run(player, reflected, mirror_echo(history))
    pa = distribution(a.flatten_time(), u.flatten(0, 1))
    pb = distribution(b.flatten_time(), reflected.flatten(0, 1))
    assert torch.equal(pa.act.view(2, 5, 7)[:, 0].softmax(-1)[:, 0], torch.ones(2))
    assert a.symmetric[:, :4].all() and not a.symmetric[:, -1].any()
    before, _ = legal_masks(u[:, -1])
    allowed, tiles = legal_masks(u[:, -1], a.action_flags[:, -1])
    clicked = history[:, -1, 0].long()-1
    assert before[torch.arange(2), clicked].all()
    before[torch.arange(2), clicked] = False
    assert torch.equal(allowed, before) and not tiles[torch.arange(2), clicked].any()
    torch.testing.assert_close(pa.act, pb.act)
    torch.testing.assert_close(pa.tile, mirror_tiles(pb.tile, even_hands(u.flatten(0, 1))),
                               atol=1e-5, rtol=1e-4)
    for k in STATE:
        torch.testing.assert_close(sa[k], sb[k], atol=1e-5, rtol=1e-4)
    assert torch.equal(sa['orientation'], -sb['orientation'])


@torch.no_grad()
def test_all_display_orders_include_echo_and_masks(player, native):
    perm = torch.tensor(list(permutations(range(4))))
    batch = len(perm)
    order = perm[:, None].expand(-1, 3, -1)
    u, echo = (z[:1, 3:6].expand(batch, -1, -1).contiguous() for z in native)
    changed, history = u.clone(), echo.clone()
    changed[..., 1:5] = u[..., 1:5].gather(2, order)
    for offset, width in ((104, 18), (384+32, 32)):
        src = u[..., offset:offset+4*width].unflatten(-1, (4, width))
        dst = src.gather(2, order[..., None].expand_as(src))
        changed[..., offset:offset+4*width] = dst.flatten(2)
    flags = u[..., 176]
    changed[..., 176] &= ~0xff0f
    for offset in (0, 8, 12):
        bits = (flags[..., None] >> (offset + order)) & 1
        changed[..., 176] |= (bits << (offset + torch.arange(4))).sum(-1, dtype=torch.int32)
    slot = echo[..., 0].long()
    new_slot = order.argsort(2).gather(2, (slot-1).clamp(0, 3)[..., None]).squeeze(-1) + 1
    history[..., 0] = torch.where((slot > 0) & (slot <= 4), new_slot, slot)
    a, sa = _run(player, u, echo)
    b, sb = _run(player, changed, history)
    assert torch.equal(a.action_logits[..., 1:5].gather(2, order), b.action_logits[..., 1:5])
    assert torch.equal(a.action_logits[..., [0, 5, 6]], b.action_logits[..., [0, 5, 6]])
    assert torch.equal(a.tile_logits.gather(2, order[..., None].expand_as(a.tile_logits)), b.tile_logits)
    assert all(torch.equal(sa[k], sb[k]) for k in STATE)
    for name in ALL:
        assert torch.equal(getattr(a, name+'_logits'), getattr(b, name+'_logits'))


@torch.no_grad()
def test_base_identity_permutation_padding_and_collisions():
    model = _model()
    obs = _frames(6)
    other = deepcopy(obs)
    order = torch.rand(6, 8).argsort(1)
    rows = torch.arange(6)[:, None]
    for name in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(other, name)[:, :8] = getattr(obs, name)[rows, order]
    inverse = order.argsort(1)
    other.hand = inverse.gather(1, obs.hand.clamp_min(0)).masked_fill(obs.hand < 0, -1)
    other.preview = inverse[rows[:, 0], obs.preview.clamp_min(0)].masked_fill(obs.preview < 0, -1)
    other.xy[~other.located] = 99
    for group in (other.units, other.traces, other.effects, other.areas):
        group.features[group.kind == 0] = 999
        group.site = group.site.flip(1)
        group.kind = group.kind.flip(1)
        group.features = group.features.flip(1)
    other.cover = other.cover.flip(2)
    args = (_state(2), torch.zeros(2, 3, dtype=torch.bool), ALL)
    a, sa = model(obs, *args)
    b, sb = model(other, *args)
    for k, v in {**vars(a), **sa}.items():
        torch.testing.assert_close(v, {**vars(b), **sb}[k], atol=1e-5, rtol=1e-4)


def test_bptt_32_stops_at_reset_without_future_or_seat_leakage():
    obs = _frames(64)
    obs.attributes.requires_grad_()
    reset = torch.zeros(2, 32, dtype=torch.bool)
    reset[0, 10] = True
    out, _ = _model(())(obs, _state(2), reset)
    out.action_logits[0, 24].square().sum().backward()
    grad = obs.attributes.grad
    assert grad.isfinite().all()
    assert grad[:10].count_nonzero() == grad[25:].count_nonzero() == 0
    assert grad[10, 8].norm() > 0 and grad[23, 9].norm() > 0
