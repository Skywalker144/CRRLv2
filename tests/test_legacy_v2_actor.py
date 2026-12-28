"""CPU checks for the isolated strict V4 candidate. No profile registration required."""
from io import BytesIO

import numpy as np
import pytest
import torch

from crrlv2.env.decks import fixed
from crrlv2.env.engine import DEFAULT_LIB_V2_PATH, OpeningReaction, vector
from crrlv2.env.reaction import legal_intents, stale_rejections
from crrlv2.models import ActorOutput, registry
from crrlv2.models.apex_deploy import extract_legal_masks
from crrlv2.models.export import _archive
from crrlv2.models.legacy_v2 import Actor, STATE, public_shapes
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.models.recurrent_state import (
    action_echo, mirror_echo, mirror_state, record_action, reset_rows,
)
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles, sanitize_public_obs
from crrlv2.policy import distribution, legal_masks
from crrlv2.training import sequences
from crrlv2.training.learner import AdamW

AUX = ("value", "opp_deck", "opp_cycle", "opp_elixir")
VALID = 1 << 16
MARKER = 1 << 20


def _blank():
    w = torch.zeros(3712, dtype=torch.int32)
    w[178] = MARKER
    w[192:366] = -1
    return w


def _dyn(w):
    return w[..., 384:3200].view(torch.bfloat16).unflatten(-1, (88, 64))


def _scene():
    """Minimal symmetric frame with ordinary, even and spell masks and one skill."""
    w = _blank()
    w[:6] = VALID | torch.tensor([1792, 2, 90, 98, 124, 106])
    w[9], w[23] = VALID | 193, VALID | 1793
    w[176], w[177] = 31 | (2 << 8) | (4 << 12), 90
    cells = np.ones((4, 32, 18), dtype=np.uint8)
    cells[1, 0] = cells[1, :, 0] = 0
    cells[3, 16:] = 0
    w[104:176] = torch.from_numpy(np.packbits(cells, bitorder="little").view(np.int32))
    f = _dyn(w)
    f[0, 1], f[0, 4:6] = 0.33, 0.8
    f[1:5, 0] = torch.tensor([0.3, 0.4, 0.4, 0.6])
    f[1:5, 1], f[1:5, 19], f[2, 5], f[4, 16] = 1, 1, 1, 1
    f[9, 5] = 0.2
    return w


def _trace(length=5):
    """First asymmetry is a click. Later two visible entities share a moving point."""
    u = _scene().repeat(2, length, 1)
    t = torch.arange(length, dtype=torch.int32)
    u[..., 177] += 5 * t
    x = 7000 + 100 * t[2:] + torch.tensor([[0], [1800]], dtype=torch.int32)
    u[:, 2:, 198:200] = ((15000 << 16) | x)[..., None]
    u[:, 2:, 46:48] = ((VALID | (1 << 17)) + ((x > 9000).int() << 18))[..., None] + u.new_tensor([300, 301])
    f = _dyn(u)
    f[:, 2:, 46:48, 1] = ((x - 9000).abs() / 9000)[..., None]
    f[:, 2:, 46:48, 2] = 15 / 32
    f[:, 2:, 46:48, 9], f[:, 2:, 46, 16] = 1, 1
    reset = torch.zeros(2, length, dtype=torch.bool)
    reset[:, 0] = True
    if length >= 8:
        reset[1, length // 2] = True
    u[reset] = _blank()
    actions = u.new_zeros(2, length, 2)
    actions[:, 1::4] = u.new_tensor([[[1, 40]], [[2, 49]]])
    actions[:, 2::4, 0] = 5
    actions[reset] = 0
    prev = action_echo(u, actions).roll(1, 1)
    return u, prev, reset, actions


@torch.no_grad()
def _activate(actor):
    # Zero-initialized gates would otherwise hide echo, h and placement errors.
    rng = torch.Generator().manual_seed(95)
    for k in ("echo/decision", "echo/tile", "gru/planner", "gru/inv/bias", "4_heads/home_half"):
        actor.p[k].normal_(std=0.04, generator=rng)
    return actor


def _heads(out):
    return {k: v for k, v in vars(out).items() if v is not None}


def _equal(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.no_grad()
def test_layout_initialization_and_optional_heads():
    seed = np.random.SeedSequence(642).spawn(2)[0]
    original = registry.build("legacy_tf", seed=seed, enabled_aux=AUX)
    actor = Actor(seed=seed, enabled_aux=AUX)
    bare = Actor(seed=seed)
    assert original.cfg.name == "rs_3m_gru" and actor.cfg.name == "legacy_v2"
    removed = {f"grid32/d{d}/{part}/pair" for d in (1, 2, 4) for part in ("up", "down")}
    assert registry.public_parameter_keys(original) - removed == set(public_shapes())
    assert public_shapes() == {k: tuple(p.shape) for k, p in bare.p.items()}
    assert len(bare.p) == 68 and set(actor.p) == set(bare.p) | {"aux/" + k for k in AUX}
    assert original.deploy_count == 2_985_109 and actor.deploy_count == bare.deploy_count == 2_960_533
    assert sum(p.numel() for p in actor.parameters()) == 3_117_205
    assert sum(bare.expand_weight(k, p).numel() for k, p in bare.p.items()) == 3_018_901
    for k, p in actor.p.items():
        assert p.dtype == torch.float32 and torch.equal(p, original.p[k])
        if k in bare.p:
            assert torch.equal(p, bare.p[k])
    assert not actor.p["4_heads/wait_bias"].any()
    state = actor.initial_state(1, "cpu")
    _equal(state, original.initial_state(1, "cpu"))
    assert STATE == {k: (list(x.shape[1:]), x.dtype) for k, x in state.items()}
    assert sum(x.numel() * x.element_size() for x in state.values()) == 166_561
    inputs = (_scene()[None, None], state, state["echo"][:, None], torch.zeros(1, 1, dtype=torch.bool))
    out, _ = actor(*inputs, AUX)
    assert isinstance(out, ActorOutput) and out.self_cycle_logits is None
    assert {k: v.shape[2:] for k, v in _heads(out).items()} == dict(
        action_logits=(7,), tile_logits=(4, 576), value_logits=(51,), opp_deck_logits=(124,),
        opp_cycle_logits=(124, 5), opp_elixir_logits=(21,))
    assert all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in _heads(out).values())
    assert _heads(bare(*inputs)[0]).keys() == {"action_logits", "tile_logits"}
    _equal(vars(bare(*inputs)[0]), vars(actor(*inputs)[0]))
    with pytest.raises(ValueError, match="disabled"):
        actor(*inputs, ("self_cycle",))
    with pytest.raises(ValueError, match="Unknown"):
        Actor(enabled_aux=("missing",))
    extra, _ = Actor(enabled_aux=("self_cycle",))(*inputs, ("self_cycle",))
    assert extra.self_cycle_logits.shape == (1, 1, 6) and extra.value_logits is None


@pytest.mark.parametrize("mode", [FP32, BF16, COMPENSATED])
def test_legacy_with_zero_mlp_outputs(mode):
    """Constrained oracle only. The unmodified baseline can learn nonzero residuals."""
    actor = _activate(Actor(mode=mode, enabled_aux=AUX))
    ref = _activate(registry.build("legacy_tf", mode=mode, enabled_aux=AUX))
    actor.fast_embedding = ref.fast_embedding = True
    for d in (1, 2, 4):
        ref.p[f"grid32/d{d}/up/pair"].requires_grad_(False)
        ref.p[f"grid32/d{d}/down/pair"].requires_grad_(False).zero_()
    u, prev, reset, _ = _trace()
    state = actor.initial_state(2, "cpu")
    results = []
    for model in (actor, ref):
        out, end = model(u, state, prev, reset, AUX)
        results.append((vars(out), end))
        sum(x.square().mean() for x in _heads(out).values()).backward()
    _equal(*results)
    for k, p in actor.p.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
        _equal(p.grad, ref.p[k].grad)
    # One synthetic optimizer unit check. Exclude the six retired tensors even
    # from clipping and decay. No collector, learner or training data involved.
    if mode == FP32:
        shared = torch.nn.ParameterDict({k: ref.p[k] for k in actor.p})
        for model in (actor, shared):
            _, finite = AdamW(model, enabled_aux=AUX).step(1.5e-4)
            assert finite
        _equal(dict(actor.p), dict(shared))


def test_detached_evidence_and_recurrent_gradients():
    actor = _activate(Actor(mode=FP32))
    u, prev, reset, _ = _trace()
    state = actor.initial_state(2, "cpu")
    state["g_init"].fill_(True)
    h, g = state["h_inv"].requires_grad_(), state["g_prev"].requires_grad_()
    # Start with an enemy present so the first grid read enters the GRU.
    reset[0, 2] = True
    out, _ = actor(u[:, 2:], state, prev[:, 2:], reset[:, 2:])
    p = actor.p
    film, local, home = (p["4_heads/" + key] for key in ("tile_film", "tile_local", "home_half"))
    out.action_logits[:, -1].square().sum().backward(retain_graph=True)
    assert local.grad is None and home.grad is None
    a, b, q = film.grad.chunk(3, -1)
    assert a.any() and b.any() and not q.any() and p["grid32/tile"].grad.any()
    for x in (h, g):
        assert not x.grad[0].any() and x.grad[1].any()
    actor.zero_grad(set_to_none=True)
    out.tile_logits[:, -1].square().mean().backward()
    assert local.grad.any() and home.grad.any() and film.grad.chunk(3, -1)[2].any()


def test_bf16_sequence_wrapper_backward():
    actor = _activate(Actor(mode=BF16, enabled_aux=AUX))
    actor.fast_embedding = True
    u, prev, reset, _ = _trace(32)
    batch = dict(packed=u[0], state=actor.initial_state(1, "cpu"),
                 prev_actions=prev[:1], reset_before=reset[:1])
    policy = sequences.forward(actor, batch, AUX, penalty=True)
    # Use WAIT and a legal ordinary cell on nonblank frames.
    loss = policy.act[:, 0].mean() + policy.tile[1:, 0, 40].square().mean()
    loss += sum(getattr(policy, k + "_logits").square().mean() for k in AUX)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters())
    assert not actor.p["4_heads/econ_proj"].grad[6:15].any()
    assert not actor.p["0_input/dec_slots"].grad[6:9].any()
    for d in (1, 2, 4):
        assert actor.p[f"grid32/d{d}/conv"].grad.any()


@torch.no_grad()
def test_sequence_replay_and_physical_action_writeback():
    actor = _activate(Actor(mode=FP32, enabled_aux=AUX))
    u, prev, reset, actions = _trace(32)
    initial = actor.initial_state(2, "cpu")
    out, end = actor(u, initial, prev, reset, AUX)
    assert all(not x.any() for x in initial.values())
    assert out.action_logits.shape == (2, 32, 7) and out.tile_logits.shape == (2, 32, 4, 576)
    # Whole sequence vs 7+25 vs consuming each seat's previous intent live.
    for lengths in ((7, 25), (1,) * 32):
        state, start = initial, 0
        parts = []
        for size in lengths:
            stop = start + size
            echo = prev[:, start:stop]
            if size == 1:
                state = reset_rows(state, reset[:, start])
                _equal(state["echo"], echo[:, 0].masked_fill(reset[:, start, None], 0))
                echo = state["echo"][:, None]
            part, state = actor(u[:, start:stop], state, echo, reset[:, start:stop], AUX)
            parts.append(_heads(part))
            if size == 1 and stop < 32:
                if start == 1:
                    assert not state["orientation"].any()
                state = record_action(state, u[:, start], actions[:, start])
                if start == 1:
                    _equal(state["orientation"], u.new_tensor([1, -1]))
            start = stop
        joined = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
        torch.testing.assert_close((joined, state), (_heads(out), end), rtol=0, atol=2e-6)


@torch.no_grad()
def test_causality_seat_isolation_and_blank_reset():
    actor = _activate(Actor(mode=FP32, enabled_aux=AUX))
    u, prev, reset, _ = _trace(10)
    initial = actor.initial_state(2, "cpu")
    _, state = actor(u[:, :3], initial, prev[:, :3], reset[:, :3])
    saved = {k: v.clone() for k, v in state.items()}
    u, prev, reset = u[:, 3:], prev[:, 3:], reset[:, 3:]
    out, end = actor(u, state, prev, reset, AUX)
    _equal(state, saved)
    # Seat 1 resets at index 2. Replace its old state and pre-reset history.
    v, alt = u.clone(), prev.clone()
    v[1, :2], alt[1, :3] = _blank(), 0
    dirty = {k: x.clone() for k, x in state.items()}
    for x in dirty.values():
        x[1].zero_()
    diff, finish = actor(v, dirty, alt, reset, AUX)
    for k, y in _heads(out).items():
        _equal(y[0], getattr(diff, k)[0])
        _equal(y[1, 2:], getattr(diff, k)[1, 2:])
    _equal(end, finish)
    # Change both seats' future, including the intentions entering the suffix.
    v, alt = u.clone(), prev.clone()
    v[:, 4:], alt[:, 4:] = _blank(), 0
    changed, _ = actor(v, state, alt, reset, AUX)
    for k, y in _heads(out).items():
        _equal(y[:, :4], getattr(changed, k)[:, :4])
    assert not torch.equal(out.action_logits[:, 4:], changed.action_logits[:, 4:])
    swapped = {k: x.flip(0) for k, x in state.items()}
    other, last = actor(u.flip(0), swapped, prev.flip(0), reset.flip(0), AUX)
    # Swapping rows also changes the CPU reduction order in the original actor.
    torch.testing.assert_close({k: x.flip(0) for k, x in _heads(out).items()},
                               _heads(other), rtol=0, atol=2e-6)
    _equal({k: x.flip(0) for k, x in end.items()}, last)
    blank = _blank().repeat(2, 1, 1)
    r = torch.ones(2, 1, dtype=torch.bool)
    raw, fresh = actor(blank, state, prev[:, :1], r, AUX)
    clean, expected = actor(blank, initial, initial["echo"][:, None], r, AUX)
    _equal((vars(raw), fresh), (vars(clean), expected))
    assert fresh["h_inv"].any()  # GRU bias still acts on the blank.
    assert all(not x.any() for k, x in fresh.items() if k != "h_inv")
    assert distribution(raw, blank).act.softmax(-1)[..., 0].eq(1).all()


@torch.no_grad()
def test_strict_sanitization_and_v4_masks():
    actor = _activate(Actor(mode=FP32, enabled_aux=AUX))
    u, prev, reset, _ = _trace()
    state = actor.initial_state(2, "cpu")
    poison = u.clone()
    for a, b in ((15, 23), (24, 40), (88, 104)):
        poison[..., a:b] = 13579
        poison[..., 384+32*a:384+32*b] = 123456
    poison[..., 40:88] |= 0x7ff80000
    poison[..., 187:192], poison[..., 240:336] = 1337, 17
    poison[..., 342:384], poison[..., 3200:] = 998, 1155
    out, end = actor(u, state, prev, reset, AUX)
    safe, last = actor(poison.view(torch.uint32), state, prev, reset, AUX)
    _equal((vars(out), end), (vars(safe), last))
    poison[1, 2, 178] = 0
    with pytest.raises(RuntimeError, match="Player View"):
        actor(poison, state, prev, reset)

    # Single legal cell, ability only, all invalid, even-footprint boundary.
    w = _scene().repeat(4, 1)
    w[:3, 104:176] = 0
    w[0, 104], w[0, 176], w[1, 176], w[2, 176] = 1, 1, 16, 0
    w[3, 122:140] = -1
    x, *_, tiles, avail = actor._decode_public(sanitize_public_obs(w), actor.p)
    _equal(x[:, 4, 64:128], actor.static[230].expand(4, -1))
    _equal(x[:, 4, 128:], actor.p["0_input/ids"][124].expand(4, -1))
    _equal((avail, tiles), legal_masks(w))
    for i, packet in enumerate(w.numpy().view(np.uint32)):
        expected = extract_legal_masks(packet)
        _equal((avail[i], tiles[i]), tuple(torch.from_numpy(x) for x in expected))
    assert tiles[0].sum() == 1 and avail[1].nonzero().tolist() == [[4]] and not avail[2].any()
    assert not tiles[3, 1, :18].any() and not tiles[3, 1, ::18].any()
    policy, _ = registry.step(actor, w)
    assert torch.isfinite(policy.act).all() and torch.isfinite(policy.tile).all()
    _equal((policy.act[:, 1:] > -1e8, policy.tile > -1e8), (avail, tiles))


@torch.no_grad()
def test_mirror_locked_and_tied_history():
    actor = _activate(Actor(mode=FP32, enabled_aux=AUX))
    u, prev, reset, _ = _trace()
    initial = actor.initial_state(2, "cpu")
    _, locked = actor(u, initial, prev, reset)
    for state, start in ((initial, 0), (locked, 2)):
        w, e, r = u[:, start:], prev[:, start:], reset[:, start:]
        flat = w.flatten(0, 1)
        other = mirror_public(flat)
        _equal(mirror_public(other), flat)
        _equal(mirror_state(mirror_state(state)), state)
        out, end = actor(w, state, e, r, AUX)
        rev, last = actor(other.reshape_as(w), mirror_state(state), mirror_echo(e), r, AUX)
        even = even_hands(flat)
        _equal(legal_masks(other)[1], mirror_tiles(legal_masks(flat)[1], even))
        tiles = mirror_tiles(rev.tile_logits.flatten(0, 1), even).reshape_as(out.tile_logits)
        _equal(dict(vars(rev), tile_logits=tiles), vars(out))
        _equal(mirror_state(end), last)


@torch.no_grad()
def test_hand_permutation_preserves_physical_mapping_but_exposes_slots():
    actor = _activate(Actor(mode=FP32))
    u, prev, reset, actions = _trace()
    order = [2, 0, 3, 1]
    v = u.clone()
    v[..., 1:5] = u[..., 1:5][..., order]
    _dyn(v)[..., 1:5, :] = _dyn(u)[..., 1:5, :][..., order, :]
    masks = u[..., 104:176].unflatten(-1, (4, 18))
    v[..., 104:176] = masks[..., order, :].flatten(-2)
    v[..., 176] &= ~0xff0f
    for offset in (0, 8, 12):
        for new, old in enumerate(order):
            v[..., 176] |= ((u[..., 176] >> (old + offset)) & 1) << (new + offset)
    opts, tiles = legal_masks(u)
    _equal(legal_masks(v), (opts[..., order + [4, 5]], tiles[..., order, :]))
    slots = u.new_tensor([0] + [order.index(i) + 1 for i in range(4)] + [5, 6])
    actions[..., 0] = slots[actions[..., 0].long()]
    moved = action_echo(v, actions).roll(1, 1)
    _equal(moved[..., 1:], prev[..., 1:])
    _equal(moved[..., 0], slots[prev[..., 0].long()])
    state = actor.initial_state(2, "cpu")
    out, _ = actor(u, state, prev, reset)
    other, _ = actor(v, state, moved, reset)
    action_error = (other.action_logits[..., slots.long()] - out.action_logits).abs().max()
    tile_error = (other.tile_logits[..., slots[1:5].long() - 1, :] - out.tile_logits).abs().max()
    print(f"slot permutation |delta| max: action={action_error:.6g}, tile={tile_error:.6g}")
    assert action_error > 0 and tile_error > 0


@torch.no_grad()
def test_public_npz_and_expanded_frozen_weights():
    actor = _activate(Actor(mode=COMPENSATED, enabled_aux=AUX)).eval()
    payload = _archive(actor, public_shapes())
    frozen = Actor(mode=COMPENSATED, seed=99).eval().requires_grad_(False)
    with np.load(BytesIO(payload)) as arrays:
        assert set(arrays) == set(public_shapes())
        registry.load_parameters(frozen, arrays)
        with pytest.raises(ValueError, match="Parameter names"):
            registry.load_parameters(registry.build("legacy_tf"), arrays)
    u, prev, reset, _ = _trace()
    state = actor.initial_state(2, "cpu")
    inputs = (u, state, prev, reset)
    out, end = actor(*inputs)
    direct, last = frozen(*inputs)
    _equal((vars(out), end), (vars(direct), last))
    # registry.expand_frozen_weights needs the future V4 registration.
    frozen._rollout_weights = {k: frozen.expand_weight(k, w) for k, w in frozen.p.items()}
    cached, last = frozen(*inputs)
    _equal((vars(out), end), (vars(cached), last))


@pytest.mark.skipif(not DEFAULT_LIB_V2_PATH.is_file(), reason="native simulator not built")
@torch.no_grad()
def test_native_delayed_v4_click_is_intent_not_receipt():
    actor = _activate(Actor(mode=FP32))
    state = actor.initial_state(2, "cpu")
    deck = fixed("GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons".split())
    delay = OpeningReaction()
    with vector(1, workers=1) as env:
        env.set_env_decks(0, deck, deck)
        env.set_env_next_seed(0, 1)
        env.reset()
        current = env.pack_v4().packed
        for t in range(80, 126, 5):
            assert (current[:, 177] == t).all()
            w = delay.push(current).packed
            u = torch.from_numpy(w.view(np.int32))
            assert (u[:, 177] == (0 if t == 80 else t - 5)).all()
            policy, state = registry.step(actor, u, state)
            opts, tiles = legal_masks(u)
            _equal((policy.act[:, 1:] > -1e8, policy.tile > -1e8), (opts, tiles))
            assert torch.isfinite(policy.act).all() and torch.isfinite(policy.tile).all()
            acts = u.new_zeros(2, 2)
            if t < 95:
                assert not opts.any()
            if t in (95, 100):
                assert w[0, 185] == 0 and tiles[0, 0, 199]
                if t == 100:
                    assert state["echo"][0, :2].tolist() == [1, 199]
                acts[0] = u.new_tensor([1, 199])  # still legal in the delayed picture
            if t == 105:
                assert w[0, 185] == 1 and _dyn(u)[0, 0, 6] > 0
                assert state["echo"][0, :2].tolist() == [1, 199]
            if t == 125:
                assert w[0, 185] == 0 and w[0, 46] != 0
            state = record_action(state, u, acts)
            slots, cells = acts.numpy().T
            legal = legal_intents(w, slots, cells)
            batch = env.step_v4(slots[:1], cells[:1], slots[1:], cells[1:])
            assert not batch.fault.any()
            stale = stale_rejections(legal[None], batch.accepted, batch.fault)
            assert stale.tolist() == [[t == 100, False]]
            current = batch.packed


@pytest.mark.skipif(not DEFAULT_LIB_V2_PATH.is_file(), reason="native simulator not built")
@torch.no_grad()
def test_native_private_hand_and_pending_opponent_order():
    """Only the opponent changes hand order and submits in one of two worlds."""
    actor = _activate(Actor(mode=FP32, enabled_aux=AUX))
    states = [actor.initial_state(1, "cpu") for _ in range(2)]
    first = fixed("GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons".split())
    second = fixed("GoblinBarrel Knight Tesla Poison Ghost Fireball Skeletons Archer".split())
    delay = OpeningReaction()
    with vector(2, workers=1) as env:
        for i, opponent in enumerate((first, second)):
            env.set_env_decks(i, first, opponent)
            env.set_env_next_seed(i, 1)
        env.reset()
        current = env.pack_v4().packed
        assert not np.array_equal(current[2, 1:5], current[3, 1:5])
        wait = np.zeros(2, dtype=np.int32)
        for t in range(80, 125, 5):
            if t == 100:
                assert current[2:, 185].tolist() == [1, 0]
            u = torch.from_numpy(delay.push(current).packed[:2].view(np.int32))
            _equal(u[0], u[1])
            # Keep the same CPU batch geometry and row index for bitwise checks.
            outputs = []
            for i, packet in enumerate(u.split(1)):
                raw, end = actor(packet[:, None], states[i], states[i]["echo"][:, None],
                                 torch.full((1, 1), t == 80), AUX)
                states[i] = record_action(end, packet, u.new_zeros(1, 2))
                outputs.append((vars(raw), states[i]))
            _equal(*outputs)
            red = ([1, 0], [199, 0]) if t == 95 else (wait, wait)
            batch = env.step_v4(wait, wait, *red)
            assert batch.accepted.all() and not batch.fault.any()
            current = batch.packed
        visible = delay.push(current).packed
        assert visible[0, 177] == 120 and visible[0, 46] and not visible[1, 46]
