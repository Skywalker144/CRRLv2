"""claude_v2 actor on real delayed Board frames. CPU only, no registry entry required."""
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
from crrlv2.models.claude_v2 import STATE, Actor
from crrlv2.models.primitives import FP32
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution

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
    """As test_board_tf_v2: seats 0/1 differ by one revealed troop, seat 2 mirrors seat 0."""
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


@pytest.fixture(scope='module')
def decoder():
    # board_tf_v2 decoding gives the same public frames (33-wide components, areas, cover, spell).
    return BoardPlayer('board_tf_v2', mode=FP32)


def decode(decoder, u):
    return decoder.decode(u, u.new_zeros(len(u), 7), u[:, 188])


def build(seed=642, aux=AUX, **kw):
    torch.manual_seed(seed)
    return Actor(aux, **kw)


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
    return core


def select(frames, rows):
    """Select B*T rows of every BoardFrames field."""
    out = deepcopy(frames)
    for key, value in vars(frames).items():
        if torch.is_tensor(value):
            setattr(out, key, value[rows])
        elif value is not None and hasattr(value, 'site'):
            setattr(out, key, type(value)(value.site[rows], value.kind[rows], value.features[rows]))
    return out


def wrapped(core, seed=642):
    """Public BoardPlayer path (direction, echo, mirror restore) around claude_v2, without registry."""
    player = BoardPlayer('claude', seed=seed, mode=FP32, enabled_aux=AUX)
    player.core, player.core_fields = core, tuple(STATE)

    def run(u):
        b, t = u.shape[:2]
        state = zero_state(b)
        state.update(echo=torch.zeros(b, 7, dtype=torch.int32), orientation=torch.zeros(b, dtype=torch.int32))
        reset = torch.zeros(b, t, dtype=torch.bool)
        reset[:, 0] = True
        return player(u, state, state['echo'][:, None].expand(-1, t, -1), reset, AUX)
    return run


def test_interface_parameters_and_state():
    for key, (shape, dtype) in STATE.items():
        assert key not in ('echo', 'orientation') and all(type(d) is int and d > 0 for d in shape)
        assert dtype in (torch.float32, torch.bfloat16, torch.int32, torch.bool)
    bare, full = build(7, ()), build(7, AUX)
    deploy = {k: p for k, p in full.named_parameters() if not k.startswith('aux.')}
    assert deploy.keys() == dict(bare.named_parameters()).keys()
    for k, p in bare.named_parameters():
        assert torch.equal(p, deploy[k]), k
    assert all(p.dtype == torch.float32 for p in full.parameters())
    assert {k for k in full.state_dict() if not k.startswith('aux.')} == deploy.keys()
    count = sum(p.numel() for p in deploy.values())
    train = sum(p.numel() for p in full.parameters())
    state = sum(int(np.prod(s)) * torch.empty((), dtype=d).element_size() for s, d in STATE.values())
    print(f'claude_v2 deploy {count:,}; aux {train - count:,}; state {state:,} B/seat (+32 B echo/orientation)')
    print('claude_v2 parameters by module', {n: sum(p.numel() for p in m.parameters()) for n, m in bare.named_children()})
    assert 2_000_000 < count < 3_500_000
    with pytest.raises(ValueError):
        Actor(('not_a_head',))
    wide = build(7, (), width=192)
    print(f'claude_v2 width=192 ablation deploy {sum(p.numel() for p in wide.parameters()):,}')


@torch.no_grad()
def test_step_segments_and_future_isolation(threats, decoder):
    core = wake(build(11))
    frames = decode(decoder, threats[0])
    t = len(threats[0])
    reset = torch.zeros(1, t, dtype=torch.bool)
    reset[0, 0] = reset[0, 7] = True              # a second game starts inside the segment
    full, end = core(frames, zero_state(1), reset, AUX)
    for split in ((1,) * t, (5, 8), (3, 4, 6)):
        state, start, parts = zero_state(1), 0, []
        for n in split:
            out, state = core(select(frames, torch.arange(start, start + n)), state,
                              reset[:, start:start + n], AUX)
            parts.append(out)
            start += n
        for k in FIELDS:
            torch.testing.assert_close(torch.cat([getattr(p, k) for p in parts], 1), getattr(full, k),
                                       atol=2e-5, rtol=2e-5, msg=f'{split} {k}')
        for k in STATE:
            torch.testing.assert_close(state[k], end[k], atol=2e-5, rtol=2e-5)
    # Perturbing frames 10..12 cannot change any output up to frame 9.
    later = select(frames, torch.arange(t))
    later.units.features[10:] += 1
    later.attributes[10:] += 1
    later.occupancy[10:] += 1
    other, _ = core(later, zero_state(1), reset, AUX)
    for k in FIELDS:
        assert torch.equal(getattr(other, k)[:, :10], getattr(full, k)[:, :10]), k
        assert not torch.equal(getattr(other, k)[:, 10:], getattr(full, k)[:, 10:]), k


@torch.no_grad()
def test_two_seats_are_isolated(threats, decoder):
    core = wake(build(13))
    t = 6
    u = torch.cat((threats[0, 4:4 + t], threats[1, 4:4 + t]))
    frames = decode(decoder, u)
    reset = torch.zeros(2, t, dtype=torch.bool)
    reset[:, 0] = True
    a, sa = core(frames, zero_state(2), reset, AUX)
    alt = select(frames, torch.arange(2 * t))
    alt.units.features[t:] += .5
    alt.attributes[t:] += .5
    b, sb = core(alt, zero_state(2), reset, AUX)
    for k in FIELDS:
        assert torch.equal(getattr(a, k)[0], getattr(b, k)[0]), k
    for k in STATE:
        assert torch.equal(sa[k][0], sb[k][0]), k


def test_reset_isolates_earlier_game(threats, decoder):
    core = wake(build(38))
    frames = decode(decoder, threats[0, [8, 9, 0, 8, 9, 10]])
    frames.attributes.requires_grad_()
    frames.units.features.requires_grad_()
    reset = torch.tensor([[True, False, True, False, False, False]])
    out, _ = core(frames, zero_state(1), reset)
    loss = out.action_logits[0, 4].square().sum() + out.tile_logits[0, 4].square().sum()
    attrs, units = torch.autograd.grad(loss, (frames.attributes, frames.units.features))
    # Frames 0-1 belong to the previous game, frame 2 is the blank reset frame, 5 is the future.
    for grad in (attrs, units):
        assert not grad[:3].any() and not grad[5].any()
    assert attrs[3].abs().sum() > 0 and attrs[4].abs().sum() > 0 and units[4].abs().sum() > 0


@torch.no_grad()
def test_blank_frames_and_no_legal_moves(threats, decoder):
    core = wake(build(3))
    frames = decode(decoder, threats[0, [0, 9]])
    assert not frames.valid[0, :8].any() and frames.valid[1, :8].any()
    state = zero_state(1)
    state['h'].normal_()
    state['occupancy'].normal_()
    out, nxt = core(select(frames, torch.tensor([0])), state, torch.zeros(1, 1, dtype=torch.bool), AUX)
    assert torch.equal(nxt['h'], state['h']) and not nxt['ready'].any() and not nxt['occupancy'].any()
    for k in FIELDS:
        assert torch.isfinite(getattr(out, k)).all(), k
    live = select(frames, torch.tensor([1]))
    live.legal = torch.zeros_like(live.legal)
    live.skills = torch.zeros_like(live.skills)
    out, _ = core(live, zero_state(1), torch.ones(1, 1, dtype=torch.bool), AUX)
    for k in FIELDS:
        assert torch.isfinite(getattr(out, k)).all(), k
    assert torch.isfinite(distribution(out.flatten_time(), threats[0, 9:10], penalty=False).act).all()


@torch.no_grad()
def test_slot_and_deck_permutations(threats, decoder):
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    core = wake(build())
    obs = decode(decoder, threats[:1, 9].expand(n, -1))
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
def test_unit_record_order_does_not_matter(threats, decoder):
    core = wake(build(17))
    obs = decode(decoder, threats[0, 9:11])
    alt = deepcopy(obs)
    perm = torch.randperm(alt.units.kind.size(1), generator=torch.Generator().manual_seed(3))
    for name in ('site', 'kind', 'features'):
        setattr(alt.units, name, getattr(obs.units, name)[:, perm])
    reset = torch.tensor([[True, False]])
    a, sa = core(obs, zero_state(1), reset, AUX)
    b, sb = core(alt, zero_state(1), reset, AUX)
    for k in FIELDS:
        torch.testing.assert_close(getattr(a, k), getattr(b, k), atol=1e-5, rtol=1e-5, msg=k)


@torch.no_grad()
def test_reflected_history_gives_reflected_policy(threats):
    run = wrapped(wake(build(642)))
    direct, reflected = threats[:2], threats[[2, 1]]
    raw, state = run(direct)
    other, mirrored = run(reflected)
    out = distribution(raw.flatten_time(), direct.flatten(0, 1), penalty=False)
    mirror = distribution(other.flatten_time(), reflected.flatten(0, 1), penalty=False)
    assert torch.equal(out.act, mirror.act)
    assert torch.equal(out.tile.view(2, -1, 4, 576)[0],
                       mirror_tiles(mirror.tile.view(2, -1, 4, 576)[0], even_hands(reflected[0])))
    for k in STATE:
        assert torch.equal(state[k], mirrored[k]), k
    # Seats 0 and 1 differ only by one revealed troop; memory must respond to it.
    assert not torch.equal(state['h'][0], state['h'][1])


def _inject_effects(frames, *, trace=True):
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
    out.cover[:, :, 0] = ((y - 40).square() + (x - 10).square() <= 9).flatten()
    return out


def test_aux_gradients_effects_and_training_shape(threats, decoder):
    core = wake(build(9))
    t = 32
    idx = torch.arange(t) % len(threats[0])
    frames = _inject_effects(decode(decoder, torch.cat((threats[0, idx], threats[1, idx]))))
    reset = torch.zeros(2, t, dtype=torch.bool)
    reset[:, 0] = reset[:, 13] = True
    out, _ = core(frames, zero_state(2), reset, ('value', 'opp_cycle'))
    assert out.action_logits.shape == (2, t, 7) and out.tile_logits.shape == (2, t, 4, 576)
    assert out.value_logits.shape == (2, t, 51) and out.opp_cycle_logits.shape == (2, t, 124, 5)
    assert out.opp_deck_logits is None and out.self_cycle_logits is None
    with pytest.raises(ValueError):
        build(aux=('value',))(frames, zero_state(2), reset, ('opp_deck',))
    out, _ = core(frames, zero_state(2), reset, AUX)
    for k, w in dict(value=51, opp_deck=124, opp_elixir=21, self_cycle=6).items():
        assert getattr(out, k + '_logits').shape == (2, t, w)
    mask = frames.tile_mask().view(2, t, 4, 576)
    loss = (out.action_logits.square().mean() + out.tile_logits.masked_fill(~mask, 0).square().mean()
            + sum(getattr(out, k + '_logits').square().mean() for k in AUX))
    loss.backward()
    grads = {k: p.grad for k, p in core.named_parameters()}
    bad = [k for k, g in grads.items() if g is None or not torch.isfinite(g).all()]
    assert not bad, bad
    silent = [k for k, g in grads.items() if not g.any()]
    print('claude_v2 parameters without gradient', silent)
    # This opening has no Mirror copy and no located command.
    assert all(k.startswith(('semantic.copy.', 'semantic.position.')) for k in silent), silent


@torch.no_grad()
def test_trace_alone_reaches_memory(threats, decoder):
    core = wake(build(21))
    reset = torch.tensor([[True, False, False]])
    base = decode(decoder, threats[0, 8:11])
    _, with_trace = core(_inject_effects(base), zero_state(1), reset)
    _, without = core(_inject_effects(base, trace=False), zero_state(1), reset)
    assert (with_trace['h'] - without['h']).abs().max() > 1e-4


def test_splat_is_bilinear_and_mass_one():
    from crrlv2.models.claude_v2.encode import splat
    pos = torch.tensor([[[3.5, 10.5], [3.75, 10.5], [0.0, 0.0], [18.0, 32.0], [9.0, 16.25]]])
    live = torch.tensor([[True, True, True, True, False]])
    w = splat(pos, live, torch.float32)
    torch.testing.assert_close(w.sum(-1), live.float())
    assert w[0, 0, 10 * 18 + 3] == 1                   # exactly on a cell centre
    assert torch.isclose(w[0, 1, 10 * 18 + 3], torch.tensor(.75)) and torch.isclose(w[0, 1, 10 * 18 + 4], torch.tensor(.25))
    assert w[0, 2, 0] == 1 and w[0, 3, 575] == 1        # clamped to the arena corners


@torch.no_grad()
def test_bf16_autocast_runs(threats, decoder):
    core = wake(build(1))
    frames = decode(decoder, threats[0])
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
    print('claude_v2 CPU BF16 max action logit drift', drift)
    assert drift < .5
