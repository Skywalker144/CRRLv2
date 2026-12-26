"""CPU functional and protocol tests for NEON (profile: gemini) Actor."""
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
from crrlv2.models import registry
from crrlv2.models.board_input import BoardFrames
from crrlv2.models.board_player import BoardPlayer
from crrlv2.models.gemini import STATE, Actor
from crrlv2.models.primitives import FP32
from crrlv2.models.recurrent_state import mirror_state, zero_state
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

    Seat 0 and Seat 1 differ only when the opponent reveals HogRider vs Musketeer at tick 120.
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


def _init_core_state(batch_size: int, device='cpu'):
    return {k: torch.zeros((batch_size, *shape), device=device, dtype=dt) for k, (shape, dt) in STATE.items()}


def _decode(u: torch.Tensor, player: BoardPlayer | None = None) -> BoardFrames:
    if player is None:
        player = BoardPlayer('board_tf_v2', seed=0, mode=FP32)
    flat = u.reshape(-1, 3712)
    return player.decode(flat, flat.new_zeros((len(flat), 7)), flat[:, 188])


def _run_player(model: BoardPlayer, u: torch.Tensor, aux=()):
    b, t = u.shape[:2]
    state = model.initial_state(b, u.device)
    reset = torch.zeros(b, t, device=u.device, dtype=torch.bool)
    reset[:, 0] = True
    return model(u, state, state['echo'][:, None].expand(-1, t, -1), reset, aux)


def test_state_schema_params_and_buffers():
    allowed_dtypes = {torch.float32, torch.bfloat16, torch.int32, torch.bool}
    assert STATE and 'echo' not in STATE and 'orientation' not in STATE
    total_bytes = 0
    for name, (shape, dt) in STATE.items():
        assert isinstance(name, str) and dt in allowed_dtypes
        assert all(type(d) is int and d > 0 for d in shape)
        total_bytes += math.prod(shape) * torch.empty((), dtype=dt).element_size()
    assert total_bytes == 92_337

    model = Actor()
    deploy_params = sum(p.numel() for k, p in model.named_parameters() if not k.startswith('aux.'))
    assert 2_700_000 <= deploy_params <= 3_300_000
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert set(model.state_dict().keys()) == {k for k, _ in model.named_parameters()}
    for mod in model.modules():
        assert not isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.BatchNorm1d, nn.BatchNorm2d))

    bp = registry.build('gemini', seed=642, mode=FP32, enabled_aux=TRAIN_AUX)
    assert bp.deploy_count == deploy_params
    st = zero_state('gemini', 2, 'cpu')
    assert set(mirror_state(st).keys()) == set(st.keys())


def test_aux_head_isolation_and_weight_parity(native_packets):
    torch.manual_seed(642)
    m_plain = Actor(enabled_aux=())
    torch.manual_seed(642)
    m_full = Actor(enabled_aux=ALL_AUX)

    plain_params = dict(m_plain.named_parameters())
    full_deploy = {k: v for k, v in m_full.named_parameters() if not k.startswith('aux.')}
    assert list(plain_params.keys()) == list(full_deploy.keys())
    for k in plain_params:
        assert plain_params[k].shape == full_deploy[k].shape
        assert torch.equal(plain_params[k], full_deploy[k]), k
    assert len(m_plain.aux) == 0 and set(m_full.aux.keys()) == set(ALL_AUX)

    with pytest.raises(ValueError):
        Actor(enabled_aux=('unknown_aux',))

    obs = _decode(native_packets[:2, 8:11])
    state = _init_core_state(2)
    reset = torch.zeros(2, 3, dtype=torch.bool)
    reset[:, 0] = True

    with pytest.raises(ValueError):
        m_plain(obs, state, reset, enabled_aux=('value',))

    out_plain, st_plain = m_plain(obs, state, reset, enabled_aux=())
    out_sub, st_sub = m_full(obs, state, reset, enabled_aux=('value', 'opp_cycle'))
    out_all, st_all = m_full(obs, state, reset, enabled_aux=ALL_AUX)

    assert torch.equal(out_plain.action_logits, out_sub.action_logits)
    assert torch.equal(out_plain.tile_logits, out_sub.tile_logits)
    assert torch.equal(out_plain.action_logits, out_all.action_logits)
    assert torch.equal(out_plain.tile_logits, out_all.tile_logits)
    for k in STATE:
        assert torch.equal(st_plain[k], st_sub[k]) and torch.equal(st_plain[k], st_all[k])

    assert out_plain.value_logits is None and out_plain.opp_cycle_logits is None
    assert out_sub.value_logits.shape == (2, 3, 51)
    assert out_sub.opp_cycle_logits.shape == (2, 3, 124, 5)
    assert out_sub.opp_deck_logits is None and out_sub.opp_elixir_logits is None and out_sub.self_cycle_logits is None
    assert out_all.opp_deck_logits.shape == (2, 3, 124)
    assert out_all.opp_elixir_logits.shape == (2, 3, 21)
    assert out_all.self_cycle_logits.shape == (2, 3, 6)

    # Perturbing auxiliary head weights must not change policy logits.
    with torch.no_grad():
        for p in m_full.aux.parameters():
            p.add_(0.5)
    out_perturbed, _ = m_full(obs, state, reset, enabled_aux=ALL_AUX)
    assert torch.equal(out_all.action_logits, out_perturbed.action_logits)
    assert torch.equal(out_all.tile_logits, out_perturbed.tile_logits)


@torch.no_grad()
def test_step_vs_chunk_equivalence_and_state_immutability(native_packets):
    torch.manual_seed(17)
    actor = Actor(enabled_aux=TRAIN_AUX)
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)

    u = native_packets[:2, :12]  # includes opening blank frames and real frames
    b, t = u.shape[:2]
    reset = torch.zeros(b, t, dtype=torch.bool)
    reset[:, 0] = True
    reset[1, 6] = True  # mid-sequence reset on seat 1 only

    state0 = _init_core_state(b)
    snap0 = {k: v.clone() for k, v in state0.items()}
    chunk_obs = _decode(u, decoder)
    out_chunk, st_chunk = actor(chunk_obs, state0, reset, enabled_aux=TRAIN_AUX)

    # Input state must not be mutated in place.
    for k in STATE:
        assert torch.equal(state0[k], snap0[k])

    st_step = _init_core_state(b)
    step_acts, step_tiles, step_vals = [], [], []
    for step in range(t):
        obs_t = _decode(u[:, step:step + 1], decoder)
        out_t, st_step = actor(obs_t, st_step, reset[:, step:step + 1], enabled_aux=TRAIN_AUX)
        step_acts.append(out_t.action_logits)
        step_tiles.append(out_t.tile_logits)
        step_vals.append(out_t.value_logits)

    torch.testing.assert_close(torch.cat(step_acts, dim=1), out_chunk.action_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(step_tiles, dim=1), out_chunk.tile_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(step_vals, dim=1), out_chunk.value_logits, atol=1e-5, rtol=1e-5)
    for k in STATE:
        if st_chunk[k].dtype == torch.bool:
            assert torch.equal(st_step[k], st_chunk[k]), k
        elif st_chunk[k].dtype == torch.bfloat16:
            torch.testing.assert_close(st_step[k].float(), st_chunk[k].float(), atol=2e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(st_step[k], st_chunk[k], atol=1e-5, rtol=1e-5)


def test_mid_chunk_reset_isolation_and_gradient_causality(native_packets):
    torch.manual_seed(29)
    actor = Actor(enabled_aux=TRAIN_AUX)
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)

    seq_a = native_packets[:1, [8, 9, 10, 8, 9, 10]].clone()
    seq_b = seq_a.clone()
    # Replace episode 1 (steps 0..2) with completely different frames; episode 2 (steps 3..5) identical.
    seq_b[:, :3] = native_packets[1:2, [9, 10, 11]]
    reset = torch.tensor([[True, False, False, True, False, False]])

    obs_a = _decode(seq_a, decoder)
    obs_b = _decode(seq_b, decoder)
    state = _init_core_state(1)

    with torch.no_grad():
        out_a, st_a = actor(obs_a, state, reset, enabled_aux=TRAIN_AUX)
        out_b, st_b = actor(obs_b, state, reset, enabled_aux=TRAIN_AUX)
        assert not torch.equal(out_a.action_logits[:, :3], out_b.action_logits[:, :3])
        assert torch.equal(out_a.action_logits[:, 3:], out_b.action_logits[:, 3:])
        assert torch.equal(out_a.tile_logits[:, 3:], out_b.tile_logits[:, 3:])
        for k in TRAIN_AUX:
            assert torch.equal(getattr(out_a, k + '_logits')[:, 3:], getattr(out_b, k + '_logits')[:, 3:])
        for k in STATE:
            assert torch.equal(st_a[k], st_b[k]), k

    # Autograd causality: step 4 loss must not backpropagate into episode 1 (steps 0..2) or future step 5.
    obs_a.attributes.requires_grad_()
    out_grad, _ = actor(obs_a, state, reset, enabled_aux=TRAIN_AUX)
    loss = out_grad.action_logits[:, 4].square().sum() + out_grad.value_logits[:, 4].square().sum()
    grad, = torch.autograd.grad(loss, obs_a.attributes)
    assert not grad[:3].any() and not grad[5].any()
    assert grad[3].abs().sum() > 0 and grad[4].abs().sum() > 0


@torch.no_grad()
def test_blank_frames_preserve_memory_and_zero_legal_edge_case(native_packets):
    torch.manual_seed(41)
    actor = Actor(enabled_aux=TRAIN_AUX)
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)

    # First advance memory on real visible frames.
    obs_live = _decode(native_packets[:2, 8:11], decoder)
    reset_live = torch.tensor([[True, False, False], [True, False, False]])
    _, mem_state = actor(obs_live, _init_core_state(2), reset_live, enabled_aux=TRAIN_AUX)
    assert mem_state['ready'].all() and mem_state['h'].abs().max() > 0

    # All-blank frames without reset must keep memory state strictly unchanged and output finite logits.
    obs_blank = _decode(native_packets[:2, [0, 0]], decoder)  # two consecutive reset blanks
    assert not obs_blank.valid[:, :8].any()
    mem_snap = {k: v.clone() for k, v in mem_state.items()}
    out_blank, mem_after = actor(obs_blank, mem_state, torch.zeros(2, 2, dtype=torch.bool), enabled_aux=TRAIN_AUX)
    assert torch.isfinite(out_blank.action_logits).all()
    assert torch.isfinite(out_blank.tile_logits).all()
    assert (out_blank.action_logits == 0.0).all()
    for k in STATE:
        assert torch.equal(mem_after[k], mem_snap[k]), k

    # Reset on a blank frame must clear memory to all zeros.
    _, mem_cleared = actor(obs_blank, mem_state, torch.tensor([[True, False], [True, False]]))
    for k in STATE:
        assert not mem_cleared[k].any(), k

    # Visible frame with ZERO legal tiles and ZERO available skills (K=0), plus obs.areas=None / obs.spell=None.
    obs_nol = deepcopy(_decode(native_packets[:2, 9:10], decoder))
    obs_nol.legal.zero_()
    obs_nol.skills.zero_()
    obs_nol.areas = None
    obs_nol.cover = None
    obs_nol.spell = None
    out_nol, _ = actor(obs_nol, mem_state, torch.zeros(2, 1, dtype=torch.bool), enabled_aux=TRAIN_AUX)
    assert torch.isfinite(out_nol.action_logits).all()
    assert torch.isfinite(out_nol.tile_logits).all()
    assert (out_nol.action_logits == 0.0).all()


@torch.no_grad()
def test_zero_prior_wait_invariance_across_legal_counts(native_packets):
    torch.manual_seed(642)
    actor = Actor()
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)
    base = _decode(native_packets[:1, 9:10], decoder)
    state = _init_core_state(1)
    reset = torch.ones(1, 1, dtype=torch.bool)

    for k_cards, k_skills in ((1, 0), (2, 0), (4, 0), (4, 2)):
        obs = deepcopy(base)
        obs.legal.zero_()
        obs.legal[0, :k_cards, 40:120] = True
        obs.skills.zero_()
        if k_skills:
            obs.skills[0, :k_skills] = True
            obs.valid[0, 10:10 + k_skills] = True
        out, _ = actor(obs, state, reset)
        raw = out.action_logits[0, 0]
        valid = torch.cat((torch.tensor([True]), obs.tile_mask()[0].any(-1), obs.skills[0] & obs.valid[0, 10:12]))
        probs = raw.masked_fill(~valid, -1e9).softmax(-1)
        p_wait = probs[0].item()
        assert 0.44 <= p_wait <= 0.56, f'K={k_cards}+{k_skills}: P(WAIT)={p_wait:.4f}'


@torch.no_grad()
def test_slot_and_deck_permutation_equivariance(native_packets):
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    torch.manual_seed(642)
    actor = Actor(enabled_aux=ALL_AUX)
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)
    obs = _decode(native_packets[:1, 9].expand(n, -1), decoder)
    alt = deepcopy(obs)

    order = torch.stack([torch.randperm(8, generator=torch.Generator().manual_seed(i + 100)) for i in range(n)])
    rows = torch.arange(n)[:, None]
    for key in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(alt, key)[:, :8] = getattr(obs, key)[rows, order]
    inv = order.argsort(1)
    alt.hand = inv.gather(1, obs.hand.gather(1, slots))
    alt.preview = inv[torch.arange(n), obs.preview]
    for key in ('legal', 'even', 'spell'):
        setattr(alt, key, getattr(obs, key)[rows, slots])

    state = _init_core_state(n)
    reset = torch.ones(n, 1, dtype=torch.bool)
    a, st_a = actor(obs, state, reset, enabled_aux=ALL_AUX)
    b, st_b = actor(alt, state, reset, enabled_aux=ALL_AUX)

    act_perm = torch.cat((torch.zeros(n, 1, dtype=torch.long), slots + 1, torch.tensor([[5, 6]]).expand(n, 2)), dim=1)
    assert torch.equal(a.action_logits[:, 0][rows, act_perm], b.action_logits[:, 0])
    assert torch.equal(a.tile_logits[:, 0][rows, slots], b.tile_logits[:, 0])
    for k in ALL_AUX:
        assert torch.equal(getattr(a, k + '_logits'), getattr(b, k + '_logits')), k
    for k in STATE:
        assert torch.equal(st_a[k], st_b[k]), k


@torch.no_grad()
def test_board_player_z2_reflection_and_threat_response(native_packets):
    model = registry.build('gemini', seed=642, mode=FP32, enabled_aux=TRAIN_AUX)
    direct, reflected = native_packets[:2], native_packets[[2, 1]]
    raw_d, st_d = _run_player(model, direct, TRAIN_AUX)
    raw_r, st_r = _run_player(model, reflected, TRAIN_AUX)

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

    # Enemy reveal (HogRider vs Musketeer at frame 9) must affect conditional card choice immediately.
    act = pol_d.act.view(2, -1, 7)
    cond = act[:2, 9, 1:5].softmax(-1)
    tv = 0.5 * (cond[0] - cond[1]).abs().sum().item()
    assert tv > 1e-5


def test_finite_gradients_fp32_bf16_and_t32_smoke(native_packets):
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)

    # 1. FP32 backward across real frames + zero-legal edge frame + all aux heads.
    torch.manual_seed(73)
    actor = Actor(enabled_aux=ALL_AUX)
    u = native_packets[:2, 7:11]
    obs = _decode(u, decoder)
    # Force one frame to have zero legal options to verify zero-NaN gradients on K=0.
    obs.legal[0].zero_()
    obs.skills[0].zero_()
    reset = torch.zeros(2, 4, dtype=torch.bool)
    reset[:, 0] = True
    out, st = actor(obs, _init_core_state(2), reset, enabled_aux=ALL_AUX)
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

    # 2. Full T=32 training chunk forward+backward in FP32 with mid-chunk reset and WAIT-only gradient check.
    actor.zero_grad(set_to_none=True)
    idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 3
    u32 = native_packets[:1, idx[:32]]
    obs32 = _decode(u32, decoder)
    reset32 = torch.zeros(1, 32, dtype=torch.bool)
    reset32[0, 0] = True
    reset32[0, 16] = True
    out32, st32 = actor(obs32, _init_core_state(1), reset32, enabled_aux=TRAIN_AUX)
    assert out32.action_logits.shape == (1, 32, 7) and out32.tile_logits.shape == (1, 32, 4, 576)
    assert torch.isfinite(out32.action_logits).all() and torch.isfinite(out32.tile_logits).all()
    assert st32['ema_prev'].dtype == torch.bfloat16 and st32['h'].dtype == torch.float32
    # Verify WAIT-only loss still flows differentiable gradients back into placement, EMA, and memory.
    wait_loss = out32.action_logits[:, :, 1:].square().mean() + out32.value_logits.square().mean()
    wait_loss.backward()
    for key in ('policy.tile_film.weight', 'decoder.odd_read.weight', 'spatial.ema_proj.weight',
                'memory.w_x.weight', 'memory.layer_offset', 'policy.wait_score.weight'):
        p = dict(actor.named_parameters())[key]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, key

    # 3. CPU BF16 autocast T=32 forward + backward (disable mkldnn on CPUs without native BF16 conv backward).
    actor.zero_grad(set_to_none=True)
    with torch.backends.mkldnn.flags(enabled=False):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out_bf, st_bf = actor(obs32, _init_core_state(1), reset32, enabled_aux=TRAIN_AUX)
            loss_bf = (
                out_bf.action_logits.square().mean()
                + out_bf.tile_logits.square().mean()
                + out_bf.value_logits.square().mean()
            )
        assert torch.isfinite(out_bf.action_logits).all() and torch.isfinite(out_bf.tile_logits).all()
        assert st_bf['ema_prev'].dtype == torch.bfloat16 and st_bf['h'].dtype == torch.float32
        loss_bf.backward()
    for name, p in actor.named_parameters():
        if name.startswith('aux.') and not name.startswith('aux.value.'):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@torch.no_grad()
def test_borrowing_jitter_invariance_and_even_home_prior(native_packets):
    torch.manual_seed(91)
    actor = Actor()
    decoder = BoardPlayer('board_tf_v2', seed=0, mode=FP32)
    obs_a = _decode(native_packets[:1, 9:10], decoder)
    obs_b = deepcopy(obs_a)
    # Simulate cell borrowing: shift an active unit's assigned grid cell by +1 col while keeping
    # its true world coordinate identical (dx decreases by 0.5 full tile = 1 half-grid step).
    active_idx = int((obs_a.units.kind[0] != 0).nonzero()[0].item())
    site = int(obs_a.units.site[0, active_idx].item())
    col = (site // 2) % 37
    shift = 1 if col < 36 else -1
    obs_b.units.site[0, active_idx] = site + 2 * shift
    obs_b.units.features[0, active_idx, 1] -= 0.5 * shift

    canvas_a = actor.spatial._build_canvas(obs_a, actor.entity_emb)
    canvas_b = actor.spatial._build_canvas(obs_b, actor.entity_emb)
    torch.testing.assert_close(canvas_a, canvas_b, atol=1e-6, rtol=1e-6)
    u_a = actor.memory._type_set_summary(obs_a, actor.entity_emb)
    u_b = actor.memory._type_set_summary(obs_b, actor.entity_emb)
    torch.testing.assert_close(u_a, u_b, atol=1e-6, rtol=1e-6)

    # Symmetric home prior holds identically for odd cells and even building intersections.
    actor.policy.home_half.copy_(torch.arange(288, dtype=torch.float32).view(32, 9))
    even = torch.tensor([[False, True, False, True]])
    prior = actor.policy._home_prior(even)
    assert torch.equal(prior, mirror_tiles(prior, even))
