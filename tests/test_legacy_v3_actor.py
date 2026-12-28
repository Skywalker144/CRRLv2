"""Strict V4 identity, spatial-history and replay regressions for Legacy v3."""
from functools import partial

import numpy as np
import pytest
import torch

from crrlv2.models import registry
from crrlv2.models.apex_deploy import _xy
from crrlv2.models.legacy_v3 import Actor, cards, field, public_shapes
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.models.recurrent_state import mirror_echo, mirror_state
from crrlv2.models.spatial import splat_weights
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrlv2.policy import legal_masks
from crrlv2.publication import policy, publish
from test_legacy_v2_actor import AUX, _blank, _dyn, _scene, _trace


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(642)
        yield
    torch.set_num_threads(old)


def _cards_trace(t=32):
    u, echo, reset, _ = _trace(t)
    f = _dyn(u)
    f[:, :, 23, 2:10] = torch.tensor([2, 17, 42, 90, 98, 106, 123, 124]) / 256.
    f[:, :, 1:5, 22] = torch.tensor([2, 90, 98, 124]) / 256.
    f[:, :, 1:5, 23] = 1
    u[reset] = _blank()
    return u, echo, reset


def _active(mode=FP32):
    actor = Actor(mode=mode, seed=642, enabled_aux=AUX)
    with torch.no_grad():
        actor.p['gru/planner'].normal_(std=.03)
        actor.p['gru/inv/bias'].normal_(std=.03)
        actor.p['4_heads/home_half'].normal_(std=.04)
    return actor


def test_layout_and_base_identity():
    seed = np.random.SeedSequence(642).spawn(1)[0]
    full = Actor(seed=seed, enabled_aux=AUX)
    pure = registry.build('legacy_v3', seed=seed)
    assert not registry.is_board(full)
    assert sum(t.nbytes for t in pure.initial_state(1, 'cpu').values()) == 2609
    assert public_shapes() == {k: tuple(v.shape) for k, v in pure.p.items()}
    assert len(pure.p) == 68 and pure.deploy_count == 2_220_633
    assert sum(p.numel() for p in full.parameters()) == 2_377_305
    for k, v in pure.p.items():
        assert torch.equal(v, full.p[k])
    u = _scene().repeat(4, 1)
    u[:, 2] = u[:, 1]
    f = _dyn(u)
    f[:, 1:5, 22] = torch.tensor([2, 123, 98, 124]) / 256.
    prev = cards.pack_hand(u, f.float())
    echo = torch.tensor([[2, 0, 2, 4, 0, 0, 1], [1, 0, 2, 3, 0, 0, 1],
                         [2, 0, 3, 3, 0, 0, 1], [4, 0, 124, 6, 0, 0, 1]], dtype=torch.int32)
    base, high, matched = cards.clicked_base(echo, prev)
    assert base.tolist() == [123, 2, 0, 124]
    assert matched.tolist() == [True, True, False, True] and high[3] == 1


@pytest.mark.parametrize('mode', [FP32, BF16, COMPENSATED])
@torch.no_grad()
def test_segments_and_async_reset(mode):
    actor = _active(mode)
    u, echo, reset = _cards_trace()
    reset[0, 11] = True  # visible reset
    state = actor.initial_state(2, 'cpu')
    for x in state.values():
        x.fill_(1)
    original = {k: v.clone() for k, v in state.items()}
    ref, end = actor(u, state, echo, reset, AUX)
    torch.testing.assert_close(state, original)
    assert not ref.tile_logits[:, 0].any() and not ref.action_logits[:, 0].any()
    assert end['hist_val'].untyped_storage().nbytes() == 2 * 48 * 8 * 4
    for cuts in [[7, 32], list(range(1, 33))]:
        start, at = state, 0
        for i in cuts:
            out, start = actor(u[:, at:i], start, echo[:, at:i], reset[:, at:i], AUX)
            for k, v in vars(out).items():
                if v is not None:
                    torch.testing.assert_close(v, getattr(ref, k)[:, at:i], atol=1e-5, rtol=1e-5)
            if i == 1:
                assert not any(x.any() for x in start.values())
            at = i
        torch.testing.assert_close(start, end, atol=1e-5, rtol=1e-5)
    u[0, :11] = u[0, :11].flip(0)
    echo[0, :11] = 0
    u[1, :, 88:104] = 928
    u[1, :, 3200:] = 236
    changed, _ = actor(u, state, echo, reset)
    torch.testing.assert_close(changed.action_logits[0, 11:], ref.action_logits[0, 11:])
    torch.testing.assert_close(changed.tile_logits[1], ref.tile_logits[1])


@torch.no_grad()
def test_mirrored_anchor_and_deck_use():
    actor = _active()
    u, echo, reset = _cards_trace(6)
    state = actor.initial_state(2, 'cpu')
    out, end = actor(u, state, echo, reset)
    mirror = mirror_public(u.flatten(0, 1)).reshape_as(u)
    flipped, final = actor(mirror, mirror_state(state), mirror_echo(echo), reset)
    rev = mirror_tiles(out.tile_logits.flatten(0, 1), even_hands(u.flatten(0, 1)))
    torch.testing.assert_close(flipped.action_logits, out.action_logits)
    torch.testing.assert_close(flipped.tile_logits.flatten(0, 1), rev)
    torch.testing.assert_close(mirror_state(end), final)
    # Changing an unshown base identity can affect the plan but never legality.
    alt = u.clone()
    _dyn(alt)[:, 1:, 23, 3] = 18 / 256.
    torch.testing.assert_close(legal_masks(alt), legal_masks(u))
    after, _ = actor(alt, state, echo, reset)
    assert not torch.equal(out.action_logits, after.action_logits)
    alt[:, 2, 1:6] = 0
    empty, _ = actor(alt, state, echo, reset)
    assert empty.action_logits.isfinite().all() and not empty.tile_logits[:, 2].any()


@torch.no_grad()
def test_non_tower_row_order_does_not_define_a_track():
    actor = _active()
    u, echo, reset = _cards_trace(6)
    state = actor.initial_state(2, 'cpu')
    # Fill all 42 non-tower rows. Renumber the two overlapping objects only
    # on the last frame of one segment, then consume the snapshot in the next.
    u[:, 2:, 48:88] = u[:, 2:, 46:47] + torch.arange(2, 42, dtype=torch.int32)
    u[:, 2:, 200:240] = u[:, 2:, 198:199]
    f = _dyn(u)
    f[:, 2:, 48:88] = f[:, 2:, 46:47]
    alt = u.clone()
    alt[:, 3, 46:48] = u[:, 3, 46:48].flip(1)
    alt[:, 3, 198:200] = u[:, 3, 198:200].flip(1)
    _dyn(alt)[:, 3, 46:48] = f[:, 3, 46:48].flip(1)
    old, original = actor(u[:, :4], state, echo[:, :4], reset[:, :4])
    new, permuted = actor(alt[:, :4], state, echo[:, :4], reset[:, :4])
    torch.testing.assert_close(vars(old), vars(new), atol=1e-5, rtol=1e-4)
    a, end = actor(u[:, 4:], original, echo[:, 4:], reset[:, 4:])
    b, changed = actor(u[:, 4:], permuted, echo[:, 4:], reset[:, 4:])
    torch.testing.assert_close(vars(a), vars(b), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(end, changed, atol=1e-5, rtol=1e-4)


def test_occupancy_and_history_gradient():
    actor = _active()
    state = actor.initial_state(1, 'cpu')
    # Coincident enemies, one deploying. A third enemy has no position.
    tag = torch.zeros(2, 48, dtype=torch.int32)
    tag[:, 6:9] = torch.tensor([300 | 32768 | 16384, 301 | 32768, 302])
    xy = torch.full_like(tag, 7000 + (20000 << 16))
    xy[1, 6] += 1000
    w = splat_weights(*_xy(xy, (tag & 32768) != 0))
    v = torch.randn(2, 48, 16, requires_grad=True)
    lookup = partial(torch.nn.functional.embedding, weight=actor.p['0_input/ids'])
    current = field.measure(tag, w, v, lookup)
    assert current[0][0, :, 4].sum() == 2 and current[0][0, :, 7].sum() == 1
    assert current[3][0, :, 0].tolist() == [3, 1]
    use = torch.tensor([[False, True]])
    dr, de, du = field.changes(state, current, use, lookup)
    assert not du.any() and dr[1].any() and not dr[0].any() and not de[0].any()
    de[1].sum().backward()
    assert (v.grad[0, 6, :8] == -1).all() and (v.grad[1, 6, :8] == 1).all()
    tag[1, 6] ^= 16384
    changed = field.measure(tag, w, v, lookup)
    _, _, du = field.changes(state, changed, use, lookup)
    assert not du[:, :64].any() and du[1, 64] == -1
    _, de, du = field.changes(state, changed, torch.zeros_like(use), lookup)
    assert not de.any() and not du.any()


def test_head_gradient_and_recurrent_initialization():
    u, echo, reset = _cards_trace(6)
    actor = Actor(seed=642, mode=FP32, enabled_aux=AUX)
    out, _ = actor(u, actor.initial_state(2, 'cpu'), echo, reset, AUX)
    out.action_logits.square().sum().backward(retain_graph=True)
    p = actor.p
    assert p['gru/planner'].grad.any() and not p['gru/inv/x'].grad.any()
    assert p['4_heads/query'].grad is None and p['4_heads/home_half'].grad is None
    assert p['4_heads/odd'].grad.any() and p['4_heads/even'].grad.any()
    out.tile_logits.square().mean().backward()
    assert p['4_heads/query'].grad.any() and p['4_heads/home_half'].grad.any()
    actor = _active(BF16)
    out, _ = actor(u, actor.initial_state(2, 'cpu'), echo, reset, AUX)
    sum(x.square().mean() for x in vars(out).values() if x is not None).backward()
    assert actor.p['gru/inv/x'].grad.any() and actor.p['gru/inv/h'].grad.any()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in actor.parameters())


@torch.no_grad()
def test_export_and_frozen_selection(tmp_path):
    source = _active()
    path = publish(tmp_path / 'policies', source, 2)
    model = policy(path, 'cpu', mode=BF16).model
    weights = registry.expand_frozen_weights(model)
    assert sum(x.numel() for x in weights.values()) == 2_248_281
    u, echo, reset = _cards_trace(6)
    other = Actor(seed=1, mode=BF16).requires_grad_(False).eval()
    state = other.initial_state(2, 'cpu')
    expected = model(u, state, echo, reset)
    for target in (model, other, model):
        initial = target(u, state, echo, reset)
        other._rollout_weights = registry.expand_frozen_weights(target)
        actual = other(u, state, echo, reset)
        del other._rollout_weights
        torch.testing.assert_close(vars(actual[0]), vars(initial[0]))
        torch.testing.assert_close(actual[1], initial[1])
    torch.testing.assert_close(vars(expected[0]), vars(actual[0]))
