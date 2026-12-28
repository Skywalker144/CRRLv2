"""CPU functional, causal, symmetry, and numerical tests for NEON-V2 (profile: gemini_v2)."""
from copy import deepcopy
from itertools import permutations
import math

import numpy as np
import pytest
import torch
from torch import nn

from crrlv2.env._tables import load_schema_v2
from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.models.board_input import BoardFrames, Marks
from crrlv2.models.board_player import BoardOutput, BoardPlayer, _directions
from crrlv2.models.gemini_v2 import STATE, Actor
from crrlv2.models.gemini_v2.lattice import causal_ema_scan
from crrlv2.models.gemini_v2.memory import _prev_delta_vec
from crrlv2.models.primitives import FP32
from crrlv2.models.recurrent_state import choose, mirror_echo
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution

ALL_AUX = ('value', 'opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle')
TRAIN_AUX = ('value', 'opp_deck', 'opp_cycle', 'opp_elixir')


@pytest.fixture(autouse=True, scope='module')
def small_cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope='module')
def native_packets():
    """Real delayed Board Player View packets (3 seats, 13 decision frames).

    Seats 0 and 1 differ only when the opponent reveals HogRider vs Musketeer at tick 120.
    Seat 2 mirrors Seat 0 horizontally (exact Z2 reflection after rounding the 1-unit world offset).
    """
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
                slots = [int(np.flatnonzero(h == k).item() + 1) for h, k in zip(hand, target)]
                step = env.step_v4(z, z, slots, [266, 266, 255], board=True)
            else:
                step = env.step_v4(z, z, z, z, board=True)
            assert step.accepted.all() and not step.fault.any()
    u = torch.from_numpy(np.stack(frames, axis=1).view(np.int32))
    x = 18000 - (u[0, 9:, 1217] & 65535)
    assert ((u[2, 9:, 1217] & 65535) - x).abs().max() <= 1
    u[2, 9:, 1217] = (u[2, 9:, 1217] & -65536) | x
    return u


def _init_state(batch_size: int, device='cpu'):
    return {k: torch.zeros((batch_size, *shape), device=device, dtype=dt) for k, (shape, dt) in STATE.items()}


def _decoder():
    return BoardPlayer('board_tf_v2', seed=0, mode=FP32)


def _decode(u: torch.Tensor, dec: BoardPlayer | None = None) -> BoardFrames:
    if dec is None:
        dec = _decoder()
    flat = u.reshape(-1, 3712)
    return dec.decode(flat, flat.new_zeros((len(flat), 7)), flat[:, 188])


def _synthetic_frames(n: int, *, with_areas: bool = True, with_spell: bool = True) -> BoardFrames:
    """Minimal self-contained synthetic BoardFrames fixture without engine dependency."""
    units = Marks(
        site=torch.zeros(n, 96, dtype=torch.long),
        kind=torch.zeros(n, 96, dtype=torch.long),
        features=torch.zeros(n, 96, 40, dtype=torch.float32),
    )
    units.kind[:, :4] = torch.tensor([10, 20, 30, 40])
    units.site[:, :4] = torch.tensor([2 * (10 * 37 + 8), 2 * (20 * 37 + 12) + 1, 2 * (5 * 37 + 18), 2 * (55 * 37 + 18)])
    units.features[:, :4, 3] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    units.features[:, 2:4, 5] = 1.0  # towers

    effects = Marks(
        site=torch.zeros(n, 96, dtype=torch.long),
        kind=torch.zeros(n, 96, dtype=torch.long),
        features=torch.zeros(n, 96, 16, dtype=torch.float32),
    )
    effects.kind[:, 0] = 500
    effects.site[:, 0] = 15 * 37 + 10
    effects.features[:, 0, 0] = 0.0

    traces = Marks(
        site=torch.zeros(n, 140, dtype=torch.long),
        kind=torch.zeros(n, 140, dtype=torch.long),
        features=torch.zeros(n, 140, 16, dtype=torch.float32),
    )
    traces.kind[:, 0] = 600
    traces.site[:, 0] = 20 * 37 + 14

    areas = None
    cover = None
    if with_areas:
        areas = Marks(
            site=torch.zeros(n, 32, dtype=torch.long),
            kind=torch.zeros(n, 32, dtype=torch.long),
            features=torch.zeros(n, 32, 16, dtype=torch.float32),
        )
        areas.kind[:, 0] = 700
        areas.site[:, 0] = 30 * 37 + 18
        areas.features[:, 0, 3:5] = torch.tensor([0.0, 0.0])
        cover = torch.zeros(n, 2405, 32, dtype=torch.bool)
        cover[:, 30 * 37 + 18, 0] = True

    maps = torch.zeros(n, 65, 37, 5, dtype=torch.float32)
    occupancy = torch.zeros(n, 32, 18, 8, dtype=torch.float32)
    occupancy[:, 10, 5, 0] = 1.0
    card_id = torch.zeros(n, 16, dtype=torch.long)
    card_id[:, :8] = torch.arange(1, 9)
    copy_id = torch.zeros(n, 16, dtype=torch.long)
    attributes = torch.zeros(n, 16, 64, dtype=torch.float32)
    attributes[:, :8, 32] = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.3, 0.4, 0.5, 0.6])
    attributes[:, 8, 5] = 0.5
    components = torch.zeros(n, 8, 4, 33, dtype=torch.float32)
    valid = torch.zeros(n, 16, dtype=torch.bool)
    valid[:, :9] = True
    xy = torch.zeros(n, 16, 2, dtype=torch.float32)
    located = torch.zeros(n, 16, dtype=torch.bool)
    hand = torch.tensor([[0, 1, 2, 3]], dtype=torch.long).expand(n, -1).clone()
    preview = torch.full((n,), 4, dtype=torch.long)
    even = torch.tensor([[False, True, False, False]]).expand(n, -1).clone()
    legal = torch.zeros(n, 4, 576, dtype=torch.bool)
    legal[:, :, 36:180] = True
    skills = torch.zeros(n, 2, dtype=torch.bool)
    direction = torch.ones(n, dtype=torch.int32)
    spell = torch.tensor([[False, False, True, False]]).expand(n, -1).clone() if with_spell else None
    return BoardFrames(
        units=units, effects=effects, traces=traces, maps=maps, occupancy=occupancy,
        card_id=card_id, copy_id=copy_id, attributes=attributes, components=components,
        valid=valid, xy=xy, located=located, hand=hand, preview=preview, even=even,
        legal=legal, skills=skills, direction=direction, areas=areas, cover=cover, spell=spell,
    )


def _run_canonical_wrapper(actor: Actor, dec: BoardPlayer, u: torch.Tensor, prev_actions: torch.Tensor, reset: torch.Tensor, aux=()):
    """Local equivalent of BoardPlayer.forward for an unregistered Scheme A core."""
    b, t = reset.shape
    flat_u = u.flatten(0, 1).view(torch.int32)
    blank = (flat_u[:, 0] == 0) & (flat_u[:, 177] == 0)
    flat_u = flat_u.masked_fill(blank[:, None], 0)
    echo = prev_actions.masked_fill(reset[..., None], 0)
    direction, aligned = _directions(flat_u, echo, reset, torch.zeros(b, dtype=torch.int32))
    frames = dec.decode(flat_u, aligned.flatten(0, 1), direction.flatten())
    out, nxt = actor(frames, _init_state(b), reset, enabled_aux=aux)
    tile = out.tile_logits.flatten(0, 1)
    out.tile_logits = choose(frames.direction < 0, mirror_tiles(tile, frames.even), tile).view_as(out.tile_logits)
    flags = frames.action_flags
    wrapped = BoardOutput(
        **vars(out),
        symmetric=direction == 0,
        action_flags=None if flags is None else flags.view_as(reset),
    )
    return wrapped, nxt, frames, direction


def test_state_schema_params_and_buffers():
    allowed = {torch.float32, torch.bfloat16, torch.int32, torch.bool}
    assert STATE and 'echo' not in STATE and 'orientation' not in STATE and 'g_prev' not in STATE
    core_bytes = 0
    for name, (shape, dt) in STATE.items():
        assert isinstance(name, str) and dt in allowed
        assert all(type(d) is int and d > 0 for d in shape)
        core_bytes += math.prod(shape) * torch.empty((), dtype=dt).element_size()
    assert core_bytes == 56_577

    m0 = Actor()
    deploy = sum(p.numel() for k, p in m0.named_parameters() if not k.startswith('aux.'))
    assert 2_700_000 <= deploy <= 3_300_000
    assert all(p.dtype == torch.float32 for p in m0.parameters())
    assert set(m0.state_dict().keys()) == {k for k, _ in m0.named_parameters()}
    for mod in m0.modules():
        assert not isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.BatchNorm1d, nn.BatchNorm2d))

    # Synthetic input smoke test (no engine required).
    obs = _synthetic_frames(2)
    out, nxt = m0(obs, _init_state(2), torch.ones(2, 1, dtype=torch.bool))
    assert out.action_logits.shape == (2, 1, 7) and out.tile_logits.shape == (2, 1, 4, 576)
    assert torch.isfinite(out.action_logits).all() and torch.isfinite(out.tile_logits).all()
    assert set(nxt.keys()) == set(STATE.keys())


@pytest.mark.parametrize("autocast", [False, True])
def test_causal_ema_scan_matches_step_reference(autocast):
    """Fuzz vectorized causal_ema_scan against exact step-by-step recurrence across random resets & blanks."""
    gen = torch.Generator().manual_seed(1234)
    b, t, d = 5, 17, 11
    x = torch.randn(b, t, d, generator=gen)
    p0 = torch.randn(b, d, generator=gen)
    f0 = torch.randn(b, d, generator=gen)
    s0 = torch.randn(b, d, generator=gen)
    r0 = torch.tensor([False, True, True, False, True])
    reset = torch.rand(b, t, generator=gen) < 0.22
    visible = torch.rand(b, t, generator=gen) < 0.72
    # Guarantee edge cases: all-blank row, back-to-back reset, reset-on-blank.
    reset[1, :] = False
    visible[1, :] = False
    reset[2, [4, 5]] = True
    visible[2, [4, 5]] = True
    reset[3, 8] = True
    visible[3, 8:] = False

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        dp, df, ds, pn, fn, sn = causal_ema_scan(x, p0, f0, s0, r0, reset, visible)

    # Exact step-by-step reference.
    p, f, s, r = p0.clone(), f0.clone(), s0.clone(), r0.clone()
    ref_dp, ref_df, ref_ds = [], [], []
    for step in range(t):
        dp_t, df_t, ds_t, p, f, s = causal_ema_scan(
            x[:, step:step + 1], p, f, s, r, reset[:, step:step + 1], visible[:, step:step + 1]
        )
        r = (r & ~reset[:, step]) | visible[:, step]
        ref_dp.append(dp_t)
        ref_df.append(df_t)
        ref_ds.append(ds_t)

    torch.testing.assert_close(dp, torch.cat(ref_dp, dim=1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(df, torch.cat(ref_df, dim=1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ds, torch.cat(ref_ds, dim=1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pn, p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fn, f, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sn, s, atol=1e-5, rtol=1e-5)


def test_stationary_history_under_autocast():
    # Bilinear weights that cannot be represented in BF16. A late blank
    # and a reset must not produce spurious events, even across chunks.
    x = torch.tensor([.81, .09, .09, .01]).repeat(2, 32, 1)
    reset = torch.zeros(2, 32, dtype=torch.bool)
    reset[1, 13] = True
    visible = ~reset
    visible[0, -1] = False
    ready = torch.tensor([True, False])
    init = x[:, 0].clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scan = causal_ema_scan(x, init, init, init, ready, reset, visible)
        du, u_next, r_next = _prev_delta_vec(x.flatten(0, 1), init, ready, reset, visible)
    for delta in (*scan[:3], du):
        torch.testing.assert_close(delta, torch.zeros_like(delta), atol=2e-7, rtol=0)
    for state in (*scan[3:], u_next):
        torch.testing.assert_close(state, init, atol=2e-7, rtol=0)
    assert r_next.all()


def test_aux_head_isolation_and_weight_parity(native_packets):
    torch.manual_seed(642)
    m_plain = Actor(enabled_aux=())
    torch.manual_seed(642)
    m_full = Actor(enabled_aux=ALL_AUX)

    plain_p = dict(m_plain.named_parameters())
    full_deploy = {k: v for k, v in m_full.named_parameters() if not k.startswith('aux.')}
    assert list(plain_p.keys()) == list(full_deploy.keys())
    for k in plain_p:
        assert plain_p[k].shape == full_deploy[k].shape and torch.equal(plain_p[k], full_deploy[k]), k
    assert len(m_plain.aux) == 0 and set(m_full.aux.keys()) == set(ALL_AUX)

    with pytest.raises(ValueError):
        Actor(enabled_aux=('bad_head',))

    obs = _decode(native_packets[:2, 8:11])
    st = _init_state(2)
    rst = torch.tensor([[True, False, False], [True, False, False]])

    with pytest.raises(ValueError):
        m_plain(obs, st, rst, enabled_aux=('value',))

    o_plain, s_plain = m_plain(obs, st, rst, enabled_aux=())
    o_sub, s_sub = m_full(obs, st, rst, enabled_aux=('value', 'opp_cycle'))
    o_all, s_all = m_full(obs, st, rst, enabled_aux=ALL_AUX)

    assert torch.equal(o_plain.action_logits, o_sub.action_logits)
    assert torch.equal(o_plain.tile_logits, o_sub.tile_logits)
    assert torch.equal(o_plain.action_logits, o_all.action_logits)
    assert torch.equal(o_plain.tile_logits, o_all.tile_logits)
    for k in STATE:
        assert torch.equal(s_plain[k], s_sub[k]) and torch.equal(s_plain[k], s_all[k])

    assert o_plain.value_logits is None and o_sub.opp_deck_logits is None and o_sub.self_cycle_logits is None
    assert o_sub.value_logits.shape == (2, 3, 51) and o_sub.opp_cycle_logits.shape == (2, 3, 124, 5)
    assert o_all.opp_deck_logits.shape == (2, 3, 124) and o_all.opp_elixir_logits.shape == (2, 3, 21)
    assert o_all.self_cycle_logits.shape == (2, 3, 6)

    with torch.no_grad():
        for p in m_full.aux.parameters():
            p.add_(0.5)
    o_pert, _ = m_full(obs, st, rst, enabled_aux=ALL_AUX)
    assert torch.equal(o_all.action_logits, o_pert.action_logits)
    assert torch.equal(o_all.tile_logits, o_pert.tile_logits)


@torch.no_grad()
def test_step_vs_chunk_and_segment_continuation(native_packets):
    torch.manual_seed(17)
    actor = Actor(enabled_aux=TRAIN_AUX)
    dec = _decoder()

    u = native_packets[:2, :12]
    b, t = u.shape[:2]
    reset = torch.zeros(b, t, dtype=torch.bool)
    reset[:, 0] = True
    reset[1, 6] = True

    st0 = _init_state(b)
    snap0 = {k: v.clone() for k, v in st0.items()}
    out_full, st_full = actor(_decode(u, dec), st0, reset, enabled_aux=TRAIN_AUX)
    for k in STATE:
        assert torch.equal(st0[k], snap0[k]), f'input state mutated: {k}'

    # 1. Step-by-step T=1 equivalence.
    st_step = _init_state(b)
    acts, tiles, vals = [], [], []
    for step in range(t):
        out_t, st_step = actor(_decode(u[:, step:step + 1], dec), st_step, reset[:, step:step + 1], enabled_aux=TRAIN_AUX)
        acts.append(out_t.action_logits)
        tiles.append(out_t.tile_logits)
        vals.append(out_t.value_logits)

    torch.testing.assert_close(torch.cat(acts, dim=1), out_full.action_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(tiles, dim=1), out_full.tile_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(vals, dim=1), out_full.value_logits, atol=1e-5, rtol=1e-5)
    for k in STATE:
        if st_full[k].dtype == torch.bool:
            assert torch.equal(st_step[k], st_full[k]), k
        else:
            torch.testing.assert_close(st_step[k], st_full[k], atol=1e-5, rtol=1e-5)

    # 2. Multi-segment continuation: [0:5] -> pass state -> [5:12] matches [0:12].
    o_s1, st_mid = actor(_decode(u[:, :5], dec), _init_state(b), reset[:, :5], enabled_aux=TRAIN_AUX)
    o_s2, st_end = actor(_decode(u[:, 5:], dec), st_mid, reset[:, 5:], enabled_aux=TRAIN_AUX)
    torch.testing.assert_close(torch.cat((o_s1.action_logits, o_s2.action_logits), dim=1), out_full.action_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat((o_s1.tile_logits, o_s2.tile_logits), dim=1), out_full.tile_logits, atol=1e-5, rtol=1e-5)
    for k in STATE:
        if st_full[k].dtype == torch.bool:
            assert torch.equal(st_end[k], st_full[k]), k
        else:
            torch.testing.assert_close(st_end[k], st_full[k], atol=1e-5, rtol=1e-5)


def test_causality_reset_and_two_seat_isolation(native_packets):
    torch.manual_seed(29)
    actor = Actor(enabled_aux=TRAIN_AUX)
    dec = _decoder()

    # 1. Mid-chunk reset isolation + future-frame perturbation invariance.
    seq_a = native_packets[:1, [8, 9, 10, 8, 9, 10]].clone()
    seq_past_diff = seq_a.clone()
    seq_past_diff[:, :3] = native_packets[1:2, [9, 10, 11]]
    seq_future_diff = seq_a.clone()
    seq_future_diff[:, 5] = native_packets[1:2, 11]
    reset = torch.tensor([[True, False, False, True, False, False]])

    obs_a = _decode(seq_a, dec)
    obs_p = _decode(seq_past_diff, dec)
    obs_f = _decode(seq_future_diff, dec)
    st = _init_state(1)

    with torch.no_grad():
        oa, sa = actor(obs_a, st, reset, enabled_aux=TRAIN_AUX)
        op, sp = actor(obs_p, st, reset, enabled_aux=TRAIN_AUX)
        of, _ = actor(obs_f, st, reset, enabled_aux=TRAIN_AUX)
        # Reset isolates episode 2 (steps 3..5) from episode 1 (steps 0..2).
        assert torch.equal(oa.action_logits[:, 3:], op.action_logits[:, 3:])
        assert torch.equal(oa.tile_logits[:, 3:], op.tile_logits[:, 3:])
        for k in STATE:
            assert torch.equal(sa[k], sp[k]), k
        # Perturbing step 5 must not affect steps 0..4.
        assert torch.equal(oa.action_logits[:, :5], of.action_logits[:, :5])
        assert torch.equal(oa.tile_logits[:, :5], of.tile_logits[:, :5])
        for k in TRAIN_AUX:
            assert torch.equal(getattr(oa, k + '_logits')[:, :5], getattr(of, k + '_logits')[:, :5])

    # 2. Autograd causality: step 4 loss cannot leak into episode 1 (0..2) or future step 5.
    obs_a.attributes.requires_grad_()
    og, _ = actor(obs_a, st, reset, enabled_aux=TRAIN_AUX)
    loss = og.action_logits[:, 4].square().sum() + og.value_logits[:, 4].square().sum()
    grad, = torch.autograd.grad(loss, obs_a.attributes)
    assert not grad[:3].any() and not grad[5].any()
    assert grad[3].abs().sum() > 0 and grad[4].abs().sum() > 0

    # 3. Two-seat batch isolation: perturbing seat 1 must not change seat 0.
    with torch.no_grad():
        u_pair = native_packets[:2, 8:12].clone()
        u_alt = u_pair.clone()
        u_alt[1] = native_packets[2, 8:12]
        r2 = torch.zeros(2, 4, dtype=torch.bool)
        r2[:, 0] = True
        o1, s1 = actor(_decode(u_pair, dec), _init_state(2), r2, enabled_aux=TRAIN_AUX)
        o2, s2 = actor(_decode(u_alt, dec), _init_state(2), r2, enabled_aux=TRAIN_AUX)
        torch.testing.assert_close(o1.action_logits[0], o2.action_logits[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(o1.tile_logits[0], o2.tile_logits[0], atol=1e-6, rtol=1e-6)
        for k in STATE:
            if s1[k].dtype == torch.bool:
                assert torch.equal(s1[k][0], s2[k][0]), k
            else:
                torch.testing.assert_close(s1[k][0], s2[k][0], atol=1e-6, rtol=1e-6)


@torch.no_grad()
def test_blank_frames_and_zero_legal_edge_cases(native_packets):
    torch.manual_seed(41)
    actor = Actor(enabled_aux=TRAIN_AUX)
    dec = _decoder()

    # Advance state on live frames.
    obs_live = _decode(native_packets[:2, 8:11], dec)
    _, mem = actor(obs_live, _init_state(2), torch.tensor([[True, False, False], [True, False, False]]), TRAIN_AUX)
    assert mem['ready'].all() and mem['h'].abs().max() > 0

    # Two consecutive blank frames without reset preserve state strictly unchanged.
    obs_blank = _decode(native_packets[:2, [0, 0]], dec)
    assert not obs_blank.valid[:, :8].any()
    snap = {k: v.clone() for k, v in mem.items()}
    o_b, mem_after = actor(obs_blank, mem, torch.zeros(2, 2, dtype=torch.bool), TRAIN_AUX)
    assert torch.isfinite(o_b.action_logits).all() and torch.isfinite(o_b.tile_logits).all()
    for k in STATE:
        assert torch.equal(mem_after[k], snap[k]), k

    # Reset on a blank frame clears all state fields to zero.
    _, mem_cleared = actor(obs_blank, mem, torch.tensor([[True, False], [True, False]]))
    for k in STATE:
        assert not mem_cleared[k].any(), k

    # Zero legal tiles & zero skills + missing areas/spell.
    obs_nol = _synthetic_frames(2, with_areas=False, with_spell=False)
    obs_nol.legal.zero_()
    obs_nol.skills.zero_()
    o_nol, _ = actor(obs_nol, mem, torch.zeros(2, 1, dtype=torch.bool), TRAIN_AUX)
    assert torch.isfinite(o_nol.action_logits).all() and torch.isfinite(o_nol.tile_logits).all()


@torch.no_grad()
def test_slot_deck_permutation_and_z2_mirror_equivariance(native_packets):
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    torch.manual_seed(642)
    actor = Actor(enabled_aux=ALL_AUX)
    # Activate zero-init quality_proj so every head path is exercised under permutations.
    actor.policy.quality_proj.weight.fill_(0.1)
    dec = _decoder()

    # 1. 24-way hand-slot x 8-card deck permutation equivariance.
    obs = _decode(native_packets[:1, 9].expand(n, -1), dec)
    alt = deepcopy(obs)
    order = torch.stack([torch.randperm(8, generator=torch.Generator().manual_seed(i + 50)) for i in range(n)])
    rows = torch.arange(n)[:, None]
    for key in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(alt, key)[:, :8] = getattr(obs, key)[rows, order]
    inv = order.argsort(1)
    alt.hand = inv.gather(1, obs.hand.gather(1, slots))
    alt.preview = inv[torch.arange(n), obs.preview]
    for key in ('legal', 'even', 'spell'):
        setattr(alt, key, getattr(obs, key)[rows, slots])

    st = _init_state(n)
    rst = torch.ones(n, 1, dtype=torch.bool)
    a, sa = actor(obs, st, rst, enabled_aux=ALL_AUX)
    b, sb = actor(alt, st, rst, enabled_aux=ALL_AUX)

    act_perm = torch.cat((torch.zeros(n, 1, dtype=torch.long), slots + 1, torch.tensor([[5, 6]]).expand(n, 2)), dim=1)
    assert torch.equal(a.action_logits[:, 0][rows, act_perm], b.action_logits[:, 0])
    assert torch.equal(a.tile_logits[:, 0][rows, slots], b.tile_logits[:, 0])
    for k in ALL_AUX:
        assert torch.equal(getattr(a, k + '_logits'), getattr(b, k + '_logits')), k
    for k in STATE:
        assert torch.equal(sa[k], sb[k]), k

    # 2. Z2 horizontal mirror equivariance + mirrored prev_actions + threat response through canonical wrapper.
    actor.policy.home_half.copy_(torch.arange(288, dtype=torch.float32).view(32, 9) * 0.01)
    direct, reflected = native_packets[:2], native_packets[[2, 1]]
    t = direct.size(1)
    rst_seq = torch.zeros(2, t, dtype=torch.bool)
    rst_seq[:, 0] = True
    prev_direct = torch.zeros(2, t, 7, dtype=torch.int32)
    # Include a non-trivial card click echo at frame 10 (after asymmetry at frame 9) mirrored on seat 0.
    card_id_slot1 = int(direct[0, 10, 1].item() & 65535)
    prev_direct[0, 10] = torch.tensor([1, 18 * 8 + 3, card_id_slot1, 30, 0, 0, 1], dtype=torch.int32)
    prev_reflected = prev_direct.clone()
    prev_reflected[0] = mirror_echo(prev_direct[0])

    raw_d, st_d, _, _ = _run_canonical_wrapper(actor, dec, direct, prev_direct, rst_seq, TRAIN_AUX)
    raw_r, st_r, _, _ = _run_canonical_wrapper(actor, dec, reflected, prev_reflected, rst_seq, TRAIN_AUX)
    pol_d = distribution(raw_d.flatten_time(), direct.flatten(0, 1), penalty=False)
    pol_r = distribution(raw_r.flatten_time(), reflected.flatten(0, 1), penalty=False)

    assert torch.equal(pol_d.act, pol_r.act)
    assert torch.equal(
        pol_d.tile.view(2, -1, 4, 576)[0],
        mirror_tiles(pol_r.tile.view(2, -1, 4, 576)[0], even_hands(reflected[0])),
    )
    for k in STATE:
        assert torch.equal(st_d[k], st_r[k]), k
    for k in TRAIN_AUX:
        assert torch.equal(getattr(raw_d, k + '_logits'), getattr(raw_r, k + '_logits')), k

    # Enemy reveal (HogRider vs Musketeer at frame 9) immediately shifts conditional card policy.
    act = pol_d.act.view(2, -1, 7)
    cond = act[:2, 9, 1:5].softmax(-1)
    assert 0.5 * (cond[0] - cond[1]).abs().sum().item() > 1e-5


@torch.no_grad()
def test_borrowing_jitter_invariance_and_determinism(native_packets):
    torch.manual_seed(91)
    actor = Actor()
    dec = _decoder()
    obs_a = _decode(native_packets[:1, 9:10], dec)
    obs_b = deepcopy(obs_a)

    # Shift an active unit's assigned grid site by +/-1 col while preserving true world (x, y).
    active_idx = int((obs_a.units.kind[0] != 0).nonzero()[0].item())
    site = int(obs_a.units.site[0, active_idx].item())
    col = (site // 2) % 37
    shift = 1 if col < 36 else -1
    obs_b.units.site[0, active_idx] = site + 2 * shift
    obs_b.units.features[0, active_idx, 1] -= 0.5 * shift

    oa, _ = actor(obs_a, _init_state(1), torch.ones(1, 1, dtype=torch.bool))
    ob, _ = actor(obs_b, _init_state(1), torch.ones(1, 1, dtype=torch.bool))
    torch.testing.assert_close(oa.action_logits, ob.action_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(oa.tile_logits, ob.tile_logits, atol=1e-5, rtol=1e-5)

    # Deterministic mode compatibility check on CPU (zero scatter_add_ nondeterminism).
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        o1, s1 = actor(obs_a, _init_state(1), torch.ones(1, 1, dtype=torch.bool))
        o2, s2 = actor(obs_a, _init_state(1), torch.ones(1, 1, dtype=torch.bool))
        assert torch.equal(o1.action_logits, o2.action_logits)
        assert torch.equal(o1.tile_logits, o2.tile_logits)
        for k in STATE:
            assert torch.equal(s1[k], s2[k])
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_finite_gradients_fp32_bf16_and_t32(native_packets):
    dec = _decoder()
    torch.manual_seed(73)
    actor = Actor(enabled_aux=ALL_AUX)

    # 1. FP32 backward across real frames + K=0 zero-legal frame + all 5 aux heads.
    obs = _decode(native_packets[:2, 7:11], dec)
    obs.legal[0].zero_()
    obs.skills[0].zero_()
    rst = torch.zeros(2, 4, dtype=torch.bool)
    rst[:, 0] = True
    out, st = actor(obs, _init_state(2), rst, enabled_aux=ALL_AUX)
    loss = (
        out.action_logits.square().mean()
        + out.tile_logits.square().mean()
        + out.value_logits.square().mean()
        + out.opp_deck_logits.square().mean()
        + out.opp_cycle_logits.square().mean()
        + out.opp_elixir_logits.square().mean()
        + out.self_cycle_logits.square().mean()
        + st['h'].square().mean()
    )
    loss.backward()
    for name, p in actor.named_parameters():
        assert p.grad is not None, f'missing grad: {name}'
        assert torch.isfinite(p.grad).all(), f'non-finite grad: {name}'

    # 2. T=32 training chunk FP32 + CPU BF16 autocast forward/backward.
    idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 3
    obs32 = _decode(native_packets[:1, idx[:32]], dec)
    rst32 = torch.zeros(1, 32, dtype=torch.bool)
    rst32[0, 0] = True
    rst32[0, 16] = True

    actor.zero_grad(set_to_none=True)
    with torch.backends.mkldnn.flags(enabled=False):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            o32, s32 = actor(obs32, _init_state(1), rst32, enabled_aux=TRAIN_AUX)
            loss32 = o32.action_logits.square().mean() + o32.tile_logits.square().mean() + o32.value_logits.square().mean()
        assert torch.isfinite(o32.action_logits).all() and torch.isfinite(o32.tile_logits).all()
        assert s32['h'].dtype == torch.float32 and s32['occ_prev'].dtype == torch.float32
        loss32.backward()
    for name, p in actor.named_parameters():
        if name.startswith('aux.') and not name.startswith('aux.value.'):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
