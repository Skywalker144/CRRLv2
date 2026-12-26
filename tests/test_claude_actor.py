"""claude actor: public-frame contract, recurrence, symmetry and gradients. CPU only."""
from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
import torch

from crrlv2.env._tables import load_schema_v2
from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.models._parameters import AUX_DIMS
from crrlv2.models.board_player import BoardPlayer
from crrlv2.models.claude import STATE, Actor
from crrlv2.models.primitives import FP32
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution

NAME = 'claude'
AUX = tuple(AUX_DIMS)
FIELDS = ('action_logits', 'tile_logits') + tuple(k + '_logits' for k in AUX)


@pytest.fixture(autouse=True, scope='module')
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope='module')
def threats():
    """Same fixture as test_board_tf_v2: seats 0/1 differ by one revealed troop, seat 2 mirrors seat 0."""
    with vector(3, workers=1) as env:
        for i in range(3):
            env.set_env_decks(i, fixed('xbow'), fixed('hog-cycle'))
            env.set_env_next_seed(i, 642, swap_player_words=False)
        env.reset()
        delay = OpeningReaction()
        frames = []
        z = np.zeros(3, np.int32)
        ids = load_schema_v2().name_to_v2_card
        for tick in range(80, 141, 5):
            packet = env.pack_v4(board=True)
            assert not packet.fault.any()
            frames.append(delay.push(packet.packed).packed[:3].copy())
            if tick == 95:
                hand = packet.packed[3:, 1:5] & 65535
                target = [ids[k] for k in ('HogRider', 'Musketeer', 'HogRider')]
                slots = [int(np.flatnonzero(h == k).item()+1) for h, k in zip(hand, target)]
                step = env.step_v4(z, z, slots, [266, 266, 255], board=True)
            else:
                step = env.step_v4(z, z, z, z, board=True)
            assert step.accepted.all() and not step.fault.any()
    u = torch.from_numpy(np.stack(frames, axis=1).view(np.int32))
    assert u[0, 9, 188] == -u[2, 9, 188] != 0
    x = 18000 - (u[0, 9:, 1217] & 65535)
    assert ((u[2, 9:, 1217] & 65535) - x).abs().max() <= 1
    u[2, 9:, 1217] = (u[2, 9:, 1217] & -65536) | x
    return u


def build(seed=642, aux=AUX):
    return BoardPlayer(NAME, seed=seed, mode=FP32, enabled_aux=aux)


def decode(player, u):
    return player.decode(u, u.new_zeros(len(u), 7), u[:, 188])


def zero_state(rows):
    return {k: torch.zeros((rows, *shape), dtype=dtype) for k, (shape, dtype) in STATE.items()}


def wake(core, seed=5):
    """Give every zero-initialised path a nonzero value so that it is exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        core.memory.write.weight.normal_(std=.05, generator=g)
        core.head.quality.weight.normal_(std=.1, generator=g)
        core.head.home_half.normal_(std=.2, generator=g)
        core.head.wait_bias.fill_(.3)


def index_frames(frames, rows):
    """Select rows of every BoardFrames field (B*T leading axis)."""
    out = deepcopy(frames)
    for key, value in vars(frames).items():
        if torch.is_tensor(value):
            setattr(out, key, value[rows])
        elif value is not None and hasattr(value, 'site'):
            setattr(out, key, type(value)(value.site[rows], value.kind[rows], value.features[rows]))
    return out


def close(a, b, tol=2e-5):
    for k in FIELDS:
        x, y = getattr(a, k), getattr(b, k)
        if x is None:
            assert y is None
            continue
        torch.testing.assert_close(x, y, atol=tol, rtol=tol, msg=k)


def test_interface_parameters_and_state():
    for key, (shape, dtype) in STATE.items():
        assert key not in ('echo', 'orientation') and all(type(d) is int and d > 0 for d in shape)
        assert dtype in (torch.float32, torch.bfloat16, torch.int32, torch.bool)
    torch.manual_seed(7)
    bare = Actor()
    torch.manual_seed(7)
    full = Actor(AUX)
    deploy = {k: p for k, p in full.named_parameters() if not k.startswith('aux.')}
    assert deploy.keys() == dict(bare.named_parameters()).keys()
    for k, p in bare.named_parameters():
        assert torch.equal(p, deploy[k]), k
    assert all(p.dtype == torch.float32 for p in full.parameters())
    # Deployment constants are nonpersistent buffers. The shared CycleHead keeps its own
    # fixed permutation table, which is identical for every seed.
    assert {k for k in full.state_dict() if not k.startswith('aux.')} == deploy.keys()
    assert set(full.aux) == set(AUX) and not Actor(('value',)).aux.keys() - {'value'}
    player = build()
    count = player.deploy_count
    state_bytes = sum(np.prod(s) * torch.empty((), dtype=d).element_size() for s, d in STATE.values())
    print(f'claude deploy parameters {count:,}; train with aux {sum(p.numel() for p in full.parameters()):,};'
          f' state {state_bytes:,} bytes per seat')
    groups = {name: sum(p.numel() for p in m.parameters()) for name, m in bare.named_children()}
    print('claude parameters by module', groups)
    assert 2_500_000 < count < 4_500_000
    with pytest.raises(ValueError):
        Actor(('not_a_head',))


@torch.no_grad()
def test_step_and_segments_match_sequence(threats):
    player = build(seed=11)
    core = player.core
    wake(core)
    frames = decode(player, threats[0])           # one seat, 13 consecutive delayed frames
    t = len(threats[0])
    reset = torch.zeros(1, t, dtype=torch.bool)
    reset[0, 0] = reset[0, 7] = True              # second game starts inside the segment
    full, end = core(frames, zero_state(1), reset, AUX)
    for split in ((1,) * t, (5, 8), (3, 4, 6)):
        state, start, parts = zero_state(1), 0, []
        for n in split:
            rows = torch.arange(start, start + n)
            out, state = core(index_frames(frames, rows), state, reset[:, start:start + n], AUX)
            parts.append(out)
            start += n
        for k in FIELDS:
            torch.testing.assert_close(torch.cat([getattr(p, k) for p in parts], 1), getattr(full, k),
                                       atol=2e-5, rtol=2e-5, msg=f'{split} {k}')
        for k in STATE:
            torch.testing.assert_close(state[k], end[k], atol=2e-5, rtol=2e-5)
    for value in (full.action_logits, full.tile_logits):
        assert torch.isfinite(value).all()


def test_reset_isolates_earlier_game(threats):
    player = build(seed=38)
    core = player.core
    wake(core)
    frames = decode(player, threats[0, [8, 9, 0, 8, 9, 10]])
    frames.attributes.requires_grad_()
    frames.units.features.requires_grad_()
    reset = torch.tensor([[True, False, True, False, False, False]])
    out, _ = core(frames, zero_state(1), reset)
    loss = out.action_logits[0, 4].square().sum() + out.tile_logits[0, 4].square().sum()
    attrs, units = torch.autograd.grad(loss, (frames.attributes, frames.units.features))
    # Frames 0-1 belong to the previous game, frame 2 is a blank reset frame, 5 is the future.
    for grad in (attrs, units):
        assert not grad[:3].any() and not grad[5].any()
    assert attrs[3].abs().sum() > 0 and attrs[4].abs().sum() > 0 and units[4].abs().sum() > 0
    # The public layer also clears its own direction and echo on a real reset frame.
    state = player.initial_state(1, 'cpu')
    _, state = player(threats[:1, :10], state, state['echo'][:, None].expand(-1, 10, -1),
                      torch.tensor([[True] + [False] * 9]))
    assert state['h'].abs().sum() > 0
    raw, cleared = player(threats[:1, :1], state, state['echo'][:, None], torch.ones(1, 1, dtype=torch.bool))
    assert all(not v.any() for v in cleared.values())
    assert raw.action_logits.isfinite().all()


@torch.no_grad()
def test_blank_frames_and_no_legal_moves(threats):
    player = build(seed=3)
    core = player.core
    wake(core)
    frames = decode(player, threats[0, [0, 9]])
    assert not frames.valid[0, :8].any() and frames.valid[1, :8].any()
    state = zero_state(1)
    state['h'].normal_()
    state['occupancy'].normal_()
    out, nxt = core(index_frames(frames, torch.tensor([0])), state, torch.zeros(1, 1, dtype=torch.bool), AUX)
    # A blank frame writes no memory and does not seed motion history.
    assert torch.equal(nxt['h'], state['h']) and not nxt['ready'].any() and not nxt['occupancy'].any()
    for k in FIELDS:
        assert torch.isfinite(getattr(out, k)).all(), k
    live = index_frames(frames, torch.tensor([1]))
    live.legal = torch.zeros_like(live.legal)
    live.skills = torch.zeros_like(live.skills)
    out, _ = core(live, zero_state(1), torch.ones(1, 1, dtype=torch.bool), AUX)
    for k in FIELDS:
        assert torch.isfinite(getattr(out, k)).all(), k
    dist = distribution(out.flatten_time(), threats[0, 9:10], penalty=False)
    assert torch.isfinite(dist.act).all()


@torch.no_grad()
def test_slot_and_deck_permutations(threats):
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    player = build()
    core = player.core
    wake(core)
    obs = decode(player, threats[:1, 9].expand(n, -1))
    alt = deepcopy(obs)
    order = torch.stack([torch.randperm(8, generator=torch.Generator().manual_seed(i)) for i in range(n)])
    rows = torch.arange(n)[:, None]
    for key in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(alt, key)[:, :8] = getattr(obs, key)[rows, order]
    inverse = order.argsort(1)
    alt.hand = inverse.gather(1, obs.hand.gather(1, slots))
    alt.preview = inverse[torch.arange(n), obs.preview]
    for key in ('legal', 'even', 'spell'):
        setattr(alt, key, getattr(obs, key)[rows, slots])
    reset = torch.ones(n, 1, dtype=torch.bool)
    a, old = core(obs, zero_state(n), reset, AUX)
    b, new = core(alt, zero_state(n), reset, AUX)
    actions = torch.cat((torch.zeros(n, 1, dtype=torch.long), slots + 1, torch.tensor([[5, 6]]).expand(n, 2)), 1)
    assert torch.equal(a.action_logits[:, 0][rows, actions], b.action_logits[:, 0])
    assert torch.equal(a.tile_logits[:, 0][rows, slots], b.tile_logits[:, 0])
    for k in AUX:
        assert torch.equal(getattr(a, k + '_logits'), getattr(b, k + '_logits')), k
    for k in new:
        assert torch.equal(old[k], new[k])


@torch.no_grad()
def test_reflected_history_gives_reflected_policy(threats):
    player = build(seed=642)
    wake(player.core)

    def run(u):
        b, t = u.shape[:2]
        state = player.initial_state(b, 'cpu')
        reset = torch.zeros(b, t, dtype=torch.bool)
        reset[:, 0] = True
        return player(u, state, state['echo'][:, None].expand(-1, t, -1), reset, AUX)

    direct, reflected = threats[:2], threats[[2, 1]]
    raw, state = run(direct)
    other, mirrored_state = run(reflected)
    out = distribution(raw.flatten_time(), direct.flatten(0, 1), penalty=False)
    mirror = distribution(other.flatten_time(), reflected.flatten(0, 1), penalty=False)
    assert torch.equal(out.act, mirror.act)
    assert torch.equal(out.tile.view(2, -1, 4, 576)[0],
                       mirror_tiles(mirror.tile.view(2, -1, 4, 576)[0], even_hands(reflected[0])))
    for k in STATE:
        assert torch.equal(state[k], mirrored_state[k]), k
    # Seats 0 and 1 differ only by one revealed troop; memory must respond to it.
    assert not torch.equal(state['h'][0], state['h'][1])


def test_aux_subsets_gradients_and_training_shape(threats):
    player = build(seed=9)
    core = player.core
    wake(core)
    t = 32
    idx = torch.arange(t) % len(threats[0])
    frames = decode(player, torch.cat((threats[0, idx], threats[1, idx])))
    reset = torch.zeros(2, t, dtype=torch.bool)
    reset[:, 0] = reset[:, 13] = True
    out, nxt = core(frames, zero_state(2), reset, ('value', 'opp_cycle'))
    assert out.action_logits.shape == (2, t, 7) and out.tile_logits.shape == (2, t, 4, 576)
    assert out.value_logits.shape == (2, t, 51) and out.opp_cycle_logits.shape == (2, t, 124, 5)
    assert out.opp_deck_logits is None and out.self_cycle_logits is None
    with pytest.raises(ValueError):
        build(aux=('value',)).core(frames, zero_state(2), reset, ('opp_deck',))
    out, _ = core(frames, zero_state(2), reset, AUX)
    shapes = dict(value=51, opp_deck=124, opp_elixir=21, self_cycle=6)
    for k, w in shapes.items():
        assert getattr(out, k + '_logits').shape == (2, t, w)
    mask = frames.tile_mask().view(2, t, 4, 576)
    loss = (out.action_logits.square().mean() + out.tile_logits.masked_fill(~mask, 0).square().mean()
            + sum(getattr(out, k + '_logits').square().mean() for k in AUX))
    loss.backward()
    grads = {k: p.grad for k, p in core.named_parameters()}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values()), \
        [k for k, g in grads.items() if g is None or not torch.isfinite(g).all()]
    silent = [k for k, g in grads.items() if not g.any()]
    print('parameters without gradient in this batch', silent)
    # The opening has no Mirror copy, no located command, no projectile or area and no
    # trace, so those encoders legitimately see no gradient. Everything else must learn.
    absent = ('semantic.copy.', 'semantic.position.', 'records.effect.', 'records.effect_skip.',
              'records.trace.', 'records.entity.weight', 'semantic.card.weight')
    assert all(k.startswith(absent) for k in silent), [k for k in silent if not k.startswith(absent)]


@torch.no_grad()
def test_bf16_autocast_runs(threats):
    player = build(seed=1)
    core = player.core
    wake(core)
    frames = decode(player, threats[0])
    reset = torch.zeros(1, len(threats[0]), dtype=torch.bool)
    reset[0, 0] = True
    ref, _ = core(frames, zero_state(1), reset, AUX)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out, state = core(frames, zero_state(1), reset, AUX)
    for k in FIELDS:
        x = getattr(out, k)
        assert x.dtype == torch.float32 and torch.isfinite(x).all(), k
    assert all(state[k].dtype == d for k, (_, d) in STATE.items())
    drift = (out.action_logits - ref.action_logits).abs().max().item()
    print('claude CPU BF16 max action logit drift', drift)
    assert drift < .5


def _inject_effects(frames, *, trace=True):
    """Add one enemy projectile, one enemy area and optionally one enemy trace to every frame."""
    out = deepcopy(frames)
    g = torch.Generator().manual_seed(4)
    site = 40 * 37 + 10
    for name, kind in (('effects', 700), ('areas', 800)) + ((('traces', 900),) if trace else ()):
        marks = getattr(out, name)
        marks.kind[:, 0] = kind
        marks.site[:, 0] = site
        marks.features[:, 0] = torch.rand(marks.features[:, 0].shape, generator=g) * .5
        marks.features[:, 0, 0] = 0                                  # enemy side
    y, x = torch.meshgrid(torch.arange(65), torch.arange(37), indexing='ij')
    disc = ((y - 40).square() + (x - 10).square() <= 9).flatten()
    out.cover[:, :, 0] = disc
    return out


def test_effect_and_trace_paths_learn_and_reach_memory(threats):
    player = build(seed=21)
    core = player.core
    wake(core)
    frames = _inject_effects(decode(player, threats[0, 8:11]))
    reset = torch.tensor([[True, False, False]])
    out, state = core(frames, zero_state(1), reset, AUX)
    loss = out.action_logits.square().sum() + sum(getattr(out, k + '_logits').square().sum() for k in AUX)
    loss.backward()
    for prefix in ('records.effect.', 'records.effect_skip.', 'records.trace.'):
        grads = [p.grad for k, p in core.named_parameters() if k.startswith(prefix)]
        assert all(torch.isfinite(g).all() for g in grads) and any(g.any() for g in grads), prefix
    # A trace alone (e.g. an empty-ground Zap) must change the memory.
    with torch.no_grad():
        _, without = core(_inject_effects(decode(player, threats[0, 8:11]), trace=False),
                          zero_state(1), reset, AUX)
    assert (state['h'] - without['h']).abs().max() > 1e-4


def test_stride_two_stem_is_centred_on_action_cells():
    core = Actor()
    fine = torch.zeros(1, 48, 65, 37, requires_grad=True)
    out = core.records.down(fine)
    assert out.shape[-2:] == (32, 18)
    for y, x in ((0, 0), (15, 9), (31, 17)):
        grad, = torch.autograd.grad(out[0, :, y, x].sum(), fine, retain_graph=True)
        rows, cols = grad[0].abs().sum(0).nonzero().unbind(1)
        assert rows.min() == 2*y and rows.max() == 2*y + 2 and cols.min() == 2*x and cols.max() == 2*x + 2
