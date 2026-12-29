"""Only delayed, same-seat public frames can supervise the training forecast."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.models.symmetry import mirror_public
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config, manifest_config, matches_planned_config
from crrlv2.publication import policy, publish
from crrlv2.training import dynamics, ppo, sequences


def test_config_initialization_and_export(tmp_path):
    directory = ROOT/'configs/actor_compare/legacy_v2'
    cfg = load_profile(directory/'rtx5090_dynamics.cfg')
    k = replace(load_profile(directory/'rtx5090_constant.cfg'), eval_every=0, probe_games=0, auto_plot=True)
    assert replace(cfg, dynamics_weight=0.) == k
    assert 'dynamics_weight' not in manifest_config(k)
    assert matches_planned_config(manifest_config(k), effective_config(k))
    assert not matches_planned_config(manifest_config(k), effective_config(cfg))
    with pytest.raises(ValueError, match='Dynamics'):
        replace(cfg, profile='legacy_v3')
    seed = np.random.SeedSequence(cfg.seed).spawn(2)[0]
    plain = registry.build(cfg.profile, seed=seed, enabled_aux=cfg.enabled_aux)
    rng = torch.get_rng_state()
    actor = registry.build(cfg.profile, seed=seed, enabled_aux=cfg.enabled_aux, dynamics=True)
    assert torch.equal(rng, torch.get_rng_state())
    params = registry.parameter_map(actor)
    assert any(k.startswith('aux.dynamics.') for k in params)
    assert all(torch.equal(params[k], v) for k, v in registry.parameter_map(plain).items())
    path = publish(tmp_path/'policies', actor, 0)
    assert not hasattr(policy(path, 'cpu').model, 'aux')
    for f in (path, tmp_path/'analysis_heads'/path.name):
        with np.load(f) as z:
            assert all('dynamics' not in name for name in z.files)


def test_temporal_sampling():
    shape = (2, 128, 3)
    packed = torch.zeros(2, 128, 4, 178, dtype=torch.int32)
    packed[..., 177] = 80 + (torch.arange(128)[:, None] // 2) * 5
    reset = torch.zeros(shape, dtype=torch.bool)
    valid = torch.ones_like(reset)
    done = torch.zeros(2, 128, 2, dtype=torch.bool)
    reset[0, 24, 1] = True
    done[0, 38, 0] = True
    valid[0, 18, 1] = False
    packed[0, 22, 1, 177] = 0
    valid[1, 1::2] = False
    b = SimpleNamespace(sequences=SimpleNamespace(length=32, reset_before=reset),
                        learner_valid=valid, packed=packed, dones=done)
    rng = torch.get_rng_state()
    seed = np.random.SeedSequence(236)
    h = dynamics.horizons(b, seed)
    assert torch.equal(h, dynamics.horizons(b, seed)) and torch.equal(rng, torch.get_rng_state())
    assert not h[1, 1::2].any() and set(h.unique().tolist()) == {0, 2, 4, 5}
    for chip, t, r in (h > 0).nonzero().tolist():
        start, end = t-2, t+2*int(h[chip, t, r])
        assert start // 64 == end // 64
        assert not done[chip, start:end:2, r % 2].any()
        assert valid[chip, start:end+1:2, r].all()
        assert not reset[chip, t:end+1:2, r].any()
        assert (packed[chip, start:end+1:2, r, 177].diff() == 5).all()


def test_before_and_after_d20():
    deck = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())
    delay = OpeningReaction()
    with vector(2, workers=1, command_delay_ticks=20) as env:
        for i in range(2):
            env.set_env_decks(i, deck, deck)
            env.set_env_next_seed(i, 1)
        env.reset()
        packet = env.pack_v4().packed
        wait = np.zeros(2, dtype=np.int32)
        for t in range(80, 126, 5):
            u = torch.from_numpy(delay.push(packet).packed.view(np.int32))
            if t >= 95:
                assert u[0, 177] == t-5
                field = dynamics.board(u)
                for side in (0, 2):
                    assert torch.equal(field[side], field[side+1]) == (t <= 120)
                if t == 105:
                    assert u[:2, 185].tolist() == [1, 0]
            blue = ([1, 0], [199, 0]) if t == 95 else (wait, wait)
            batch = env.step_v4(*blue, wait, wait)
            assert batch.accepted.all() and not batch.fault.any()
            packet = batch.packed


def test_forecast_gradient_and_no_future_input():
    n = 16
    u = torch.zeros(n, 3712, dtype=torch.int32)
    u[:, 178] = 1 << 20
    u[:, 177] = torch.arange(n) * 5 + 100
    u[:, 0] = 65536 | 1792
    u[:, 46] = 65536 | 300
    u[:, 198] = (15000 << 16) + 3000 + torch.arange(n) * 250
    u[:, 384+32*46:384+32*47].view(torch.bfloat16)[:, 9] = 1.
    board = dynamics.board(u)
    torch.testing.assert_close(dynamics.board(mirror_public(u)), board.flip(2))
    junk = u.clone()
    junk[:, :40] = 3
    junk[:, 185:187] = 37
    junk[:, 3200:] = 120
    assert torch.equal(board, dynamics.board(junk))
    actor = registry.build('legacy_v2', dynamics=True)
    b = dict(packed=u, prev_actions=torch.zeros(1, n, 7, dtype=torch.int32),
             reset_before=torch.zeros(1, n, dtype=torch.bool), state=actor.initial_state(1,'cpu'),
             actions=torch.zeros(n, 2, dtype=torch.long), valid=torch.ones(n, dtype=torch.bool),
             dynamics_horizon=torch.zeros(n, dtype=torch.long))
    b['dynamics_horizon'][4] = 5
    count = ppo.actor_counts(b)[ppo.DYNAMICS]
    assert count == 1
    out, features = sequences.forward(actor, b, return_features=True)
    terms = dynamics.losses(actor, features, b, count)
    terms['dynamics'].backward()
    for p in (actor.p['grid32/d1/conv'], actor.p['gru/planner'], actor.aux['dynamics'].delta.weight):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
    with torch.no_grad():
        u[9,198] += 4000
        out2, other = sequences.forward(actor, b, return_features=True)
        assert torch.equal(out.act[:5], out2.act[:5])
        assert all(torch.equal(x[:5], y[:5]) for x, y in zip(features, other))
        changed = dynamics.losses(actor, other, b, count)
        assert terms['dynamics'] != changed['dynamics']
        b['dynamics_horizon'].zero_()
        assert all(v.item() == 0 for v in dynamics.losses(actor, other, b, count*0).values())
