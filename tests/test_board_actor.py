"""Structural tests of the tensor prototype, before simulator integration."""
from copy import deepcopy
from dataclasses import fields
from itertools import permutations

import pytest
import torch

from crrlv2.board_policy import board_distribution
from crrlv2.models.apex import ActorOutput
from crrlv2.models.board_actor import BoardActor
from crrlv2.models.board_input import Marks, motion
from crrlv2.models.symmetry import mirror_tiles
from scripts.benchmark_board_actor import AUX, example_frames


@pytest.fixture(autouse=True, scope='module')
def _small_cpu_jobs():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=('cnn', 'hybrid', 'tf'))
def actor(request):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(124)
        yield BoardActor(request.param, AUX)


def _frame(obs, index):
    def take(x):
        return type(x)(**{f.name: select(getattr(x, f.name)) for f in fields(x)})

    def select(x):
        if x is None:
            return None
        return take(x) if isinstance(x, Marks) else x[index]
    return take(obs)


def _run(actor, obs):
    n = len(obs.maps)
    out, state = actor(obs, actor.initial_state(n, 'cpu'), torch.ones(n, 1, dtype=torch.bool), AUX)
    return board_distribution(out, obs), state


@torch.no_grad()
def test_card_reordering(actor):
    obs = example_frames(1)
    altered = deepcopy(obs)
    order = torch.tensor([7, 6, 2, 1, 3, 4, 0, 5])
    for name in ('card_id', 'copy_id', 'attributes', 'valid', 'components', 'located', 'xy'):
        getattr(altered, name)[:, :8] = getattr(obs, name)[:, order]
    altered.hand = order.argsort()[obs.hand]
    altered.preview = order.argsort()[obs.preview]
    slots = torch.tensor(list(permutations(range(4))))
    altered = _frame(altered, torch.zeros(24, dtype=torch.long))
    for name in ('hand', 'even', 'legal'):
        setattr(altered, name, getattr(altered, name)[0, slots])
    pi, _ = _run(actor, obs)
    other, _ = _run(actor, altered)
    actions = torch.cat((torch.zeros(24, 1, dtype=torch.long), slots + 1,
                         torch.tensor([[5, 6]]).expand(24, 2)), -1)
    torch.testing.assert_close(other.act, pi.act[0, actions], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(other.tile, pi.tile[0, slots], atol=2e-6, rtol=2e-5)
    for name in AUX:
        x = getattr(pi, name + '_logits')
        y = getattr(other, name + '_logits')
        torch.testing.assert_close(y, x.expand_as(y), atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_step_replay_and_blank(actor):
    obs = example_frames(8)
    reset = torch.tensor([[True, False, False, False], [False, False, True, False]])
    obs.valid[[0, 6], :8] = False
    state = actor.initial_state(2, 'cpu')
    state['h'].normal_()
    state['c'].normal_()
    ref, end = actor(obs, state, reset, AUX)
    steps = []
    for t in range(4):
        frame = _frame(obs, [t, 4+t])
        step, state = actor(frame, state, reset[:, t:t+1], AUX)
        steps.append(step)
        if t in (0, 2):
            i = int(t == 2)
            for key in ('h', 'c', 'ready', 'occupancy'):
                assert not state[key][i].any()
    for name, x in vars(ref).items():
        y = torch.cat([getattr(step, name) for step in steps], 1)
        torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)
    for name in end:
        torch.testing.assert_close(end[name], state[name], rtol=2e-5, atol=2e-6)
    pi = board_distribution(ref, obs)
    assert (pi.act[[0, 6]].softmax(-1)[:, 0] == 1).all()


def test_reset_gradient_and_memory_in_policy(actor):
    obs = example_frames(4)
    obs.attributes.requires_grad_()
    out, _ = actor(obs, actor.initial_state(1, 'cpu'),
                   torch.tensor([[True, False, True, False]]), AUX)
    for x in (out.action_logits, out.tile_logits):
        g, = torch.autograd.grad(x[0, -1].square().mean(), obs.attributes, retain_graph=True)
        assert not g[:2].any() and g[2].abs().sum() > 0
    sum(x.square().mean() for x in vars(out).values()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in actor.parameters())


def test_motion_does_not_bridge_empty_frames():
    reset = torch.tensor([[False, True, False, False, False]])
    x = torch.arange(1., 6.).view(5, 1, 1, 1)
    delta, last = motion(x, x[:1]*0, torch.tensor([True]), reset,
                         torch.tensor([[True, True, False, True, True]]))
    assert delta.flatten().tolist() == [1, 0, 0, 0, 1]
    assert last.item() == 5


@torch.no_grad()
def test_cycle_gap_and_inactive_rows(actor):
    obs = example_frames(1)
    obs.hand[0, 0] = -1
    obs.skills.fill_(False)
    a, _ = _run(actor, obs)
    assert a.act.softmax(-1)[0, 1] == 0 and not a.self_cycle_logits.any()
    obs.attributes[~obs.valid] = 5.
    obs.xy[~obs.located] = torch.nan
    b, _ = _run(actor, obs)
    torch.testing.assert_close(a.act, b.act)
    torch.testing.assert_close(a.tile, b.tile)


def test_policy_probability_average_and_building_anchor():
    obs = example_frames(3)
    obs.direction = torch.tensor([1, 0, -1])
    obs.legal.zero_()
    obs.legal[:, 1, [0, 18, 23, 27, 31]] = True
    obs.legal[:, 0, [0, 17]] = True
    tile = torch.zeros(3, 1, 4, 576)
    tile[:, 0, 1, [23, 27, 31]] = torch.tensor([10., 1., -10.])
    tile[:, 0, 0, 0] = 3.
    pi = board_distribution(ActorOutput(torch.zeros(3, 1, 7), tile.requires_grad_()), obs)
    p = pi.tile.softmax(-1)
    torch.testing.assert_close(p[1], (p[0] + p[2])/2)
    torch.testing.assert_close(p[2:], mirror_tiles(p[:1], obs.even[:1]))
    assert p[1, 1, 27] < .002 and p[1, 1, 0] == p[1, 1, 18] == 0
    assert not pi.act.softmax(-1)[:, 3:5].any()
    p[1, 1, 27].backward()
    assert tile.grad.isfinite().all()
    obs.legal[1, 0, 17] = False
    with pytest.raises(RuntimeError, match='Asymmetric'):
        board_distribution(ActorOutput(torch.zeros(3, 1, 7), tile), obs)


@torch.no_grad()
def test_two_overlapping_areas_keep_age_and_side_bound(actor):
    obs = example_frames(1)
    obs.effects.kind.zero_()
    obs.effects.site[:, :2] = 531
    obs.effects.kind[:, :2] = torch.tensor([15, 42])
    obs.effects.features.zero_()
    obs.effects.features[:, 0, 0] = 1
    obs.effects.features[:, :2, 1] = torch.tensor([.1, .7])

    def encode():
        return actor.encoder(obs, torch.zeros_like(obs.occupancy))[2]

    original = encode()
    obs.effects.features[:, :2, 1] = torch.tensor([.7, .1])
    assert (original - encode()).abs().max() > 1e-7
    obs.effects.features[:, :2, 1] = torch.tensor([.1, .7])
    for entry in fields(obs.effects):
        x = getattr(obs.effects, entry.name)
        x[:, :2] = x[:, :2].flip(1)
    torch.testing.assert_close(original, encode())


@torch.no_grad()
def test_echo_and_future_isolation(actor):
    obs = example_frames(3)
    state = actor.initial_state(1, 'cpu')
    reset = torch.tensor([[True, False, False]])
    a, _ = actor(obs, state, reset)
    obs.xy[2, 9, 0] = 1.
    obs.attributes[2, 9] += 1
    b, _ = actor(obs, state, reset)
    torch.testing.assert_close(a.action_logits[:, :2], b.action_logits[:, :2], rtol=0, atol=0)
    assert not torch.equal(a.tile_logits[:, 2], b.tile_logits[:, 2])


@torch.no_grad()
def test_anchor_readout_before_slot_selection():
    from crrlv2.models.board_actor import PlacementHead
    head = PlacementHead()
    coarse = torch.randn(1, 32, 18, 192)
    fine = torch.randn(1, 65, 37, 48)
    anchors = head.anchors(coarse.flatten(1, 2), fine)
    reverse = head.anchors(coarse.flip(2).flatten(1, 2), fine.flip(2))
    expected = mirror_tiles(anchors, torch.tensor([[False, True]]))
    torch.testing.assert_close(reverse, expected, atol=5e-7, rtol=1e-5)
    # Intersection (x=9,y=10) must use only those four cells and its exact fine point.
    coarse[:, 9:11, 8:10] += 1
    changed = head.anchors(coarse.flatten(1, 2), fine)
    assert not torch.equal(changed[0, 1, 189], anchors[0, 1, 189])
    assert torch.equal(changed[0, 1, 191], anchors[0, 1, 191])


def test_patch_coverage_motion_order_and_child_offsets():
    from crrlv2.models.board_actor import _unpatch, PlacementHead
    from crrlv2.models.board_input import _patches
    from crrlv2.models.board_trunks import _BoardRoPE
    points = torch.arange(65*37.).view(1, 65, 37, 1).requires_grad_()
    delta = torch.arange(576.).view(1, 32, 18, 1).expand(-1, -1, -1, 8)
    packed = _patches(points, delta)
    assert packed.shape == (1, 144, 25+32)
    for i in range(144):
        y, x = divmod(i, 9)
        assert torch.equal(packed[0, i, :25], points[0, 4*y:4*y+5, 4*x:4*x+5].flatten())
    cells = packed[..., 25:].unflatten(-1, (4, 8))[..., :1].expand(-1, -1, -1, 32)
    torch.testing.assert_close(_unpatch(cells.contiguous().flatten(2))[..., :8], delta)
    packed.sum().backward()
    assert points.grad.min() == 1 and points.grad.max() == 4
    rope = _BoardRoPE(stride=2)
    assert rope.grid_cos.shape == (144, 8)
    torch.testing.assert_close(rope.grid_cos[-1, [0, 4]], torch.tensor([17., 31.]).cos())
    head = PlacementHead(patches=True)
    # A constant board cannot create a periodic four-colour pattern at initialization.
    rows = torch.randn(1, 1, 192).expand(1, 144, -1)
    fine = torch.ones(1, 65, 37, 48, requires_grad=True)
    anchors = head.anchors(rows, fine)
    torch.testing.assert_close(anchors[:, 0], anchors[:, 0, :1].expand_as(anchors[:, 0]))
    anchors[0, 1, -1].sum().backward()
    assert fine.grad.abs().sum(-1).nonzero().tolist() == [[0, 62, 34]]
