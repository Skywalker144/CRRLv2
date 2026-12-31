"""Public visual timing and the Memento v3 read/write path."""
import numpy as np
import pytest
import torch

from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.eval_suite import check_seeds
from crrlv2.models import registry
from crrlv2.models.apex_deploy import _xy
from crrlv2.models.memento.v3 import visible_features
from crrlv2.models.primitives import FP32
from crrlv2.models.symmetry import VISIBLE_AGE, mirror_public, mirror_tiles, even_hands, sanitize_public_obs
from test_human_protocol_gatekeeper import launch, probe, ready


@pytest.mark.parametrize('mode', [1, 2, 3, 5, 6])
def test_private_changes_cannot_change_visible_age(probe, mode):
    if mode == 3:
        launch(probe, 1, [165, 165], seed=1)
    elif mode in (2, 6):
        launch(probe, 3, [199, 483 if mode == 2 else 199], card='Fireball')
    else:
        ready(probe)
    assert probe.lib.perturb(probe._vec, mode) == 1
    private = probe.pack_v4(include_privileged=True).packed
    assert not np.array_equal(private[0], private[1])
    batch = probe.pack_v4(visible_age=True)
    assert not batch.fault.any()
    np.testing.assert_array_equal(batch.packed[0], batch.packed[1])


def xbow():
    seed = 38303
    check_seeds(seed, 1)
    deck = fixed('xbow', exclude7=False, exclude8=False)
    with vector(1, seed=seed, workers=1, include_privileged=True) as env:
        env.set_env_decks(0, deck, deck)
        env.set_env_next_seed(0, seed, swap_player_words=False)
        env.reset()
        with pytest.raises(ValueError):
            env.pack_v4(visible_age=True, board=True)
        with pytest.raises(ValueError):
            env.pack_v4(visible_age=True, include_privileged=True)
        batch = env.pack_v4(visible_age=True)
        for i in range(23):
            assert not batch.fault.any()
            assert (batch.packed[:, 187] == VISIBLE_AGE).all()
            u = torch.from_numpy(batch.packed.copy().view(np.int32))
            bare = torch.from_numpy(env.pack_v4().packed.copy().view(np.int32))
            assert torch.equal(sanitize_public_obs(u), sanitize_public_obs(bare))
            yield u
            batch = env.step_v4([3 if i == 3 else 0], [167 if i == 3 else 0],
                                [0], [0], visible_age=True, out=batch)


def test_memento_v3_visible_clock_d20_and_delay():
    actor = registry.build('memento_v3')
    delay = OpeningReaction()
    for i, u in enumerate(xbow()):
        delayed = delay.push(u.numpy().view(np.uint32)).packed
        assert (delayed[:, 46] >> 19 == max(0, (i-8)*5)).all()
        header = u[:, 46]
        if i <= 7:
            assert not header.any()
            if 3 < i:
                assert u[0, 185] == 1 and u[1, 185] == 0
            continue
        assert ((header & 65535) == 948).all()
        assert (header >> 19 == (i-7)*5).all()
        f = u[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64)[:, 46].float()
        assert not f[:, 26].any()
        z = visible_features(header, f, actor.static[header & 65535], _xy(u[:, 198], header != 0))
        assert z[:, 3].all()
        assert (z[:, 6] == (i < 21)).all()
        if i < 21:
            torch.testing.assert_close(z[:, 7], ((header >> 19)-1)/70)
        else:
            assert not z[:, 7].any()


@torch.no_grad()
def test_memento_v3_clock_read_and_legacy_invariance():
    u = list(xbow())[9]
    changed = u.clone()
    changed[:, 46] -= 5 << 19
    for name in ('legacy_v3', 'memento_v2', 'memento_v3'):
        actor = registry.build(name, seed=642, mode=FP32)
        _, a = registry.step(actor, u)
        _, b = registry.step(actor, changed)
        assert torch.equal(a['h_inv'], b['h_inv']) == (name != 'memento_v3')
    m = mirror_public(u)
    assert torch.equal(mirror_public(m), u)
    out, _ = registry.step(actor, u)
    rev, _ = registry.step(actor, m)
    torch.testing.assert_close(out.act, rev.act)
    torch.testing.assert_close(mirror_tiles(out.tile, even_hands(u)), rev.tile)
    assert not {'hist_tag', 'hist_val', 'hist_xy'} & registry.state_schema(actor).keys()
    assert not any(k.startswith(('1_entity/', 'memory/query')) for k in actor.p)


def test_memento_v3_both_recipes_share_policy():
    old = registry.build('memento_v3', seed=642, enabled_aux=('value','opp_cycle','opp_elixir','opp_deck'))
    new = registry.build('memento_v3', seed=642, enabled_aux=(*old.enabled_aux, 'self_cycle'), dynamics=True)
    for k in registry.public_parameter_keys(new):
        assert torch.equal(old.p[k], new.p[k])
    assert old.p['aux/opp_cycle'].shape == (256, 620)
    assert old.p['aux/value'].shape == (192, 51)
