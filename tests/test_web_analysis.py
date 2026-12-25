"""Web-only branching and telemetry. Policy sampling must match a full native replay."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from crrlv2.env.engine import Engine
from crrlv2.env.schema import STRIDE_U32, OPENING_TICKS
from crrlv2.models import registry
from crrlv2.models._parameters import AUX_KEYS
from crrlv2.models.apex_deploy import PRESETS
from crrlv2.publication import policy, publish
from web.cr.analysis import load_heads, placements, predictions
from web.cr.play_server import BadRequest, Match, PlayableMatch


def test_heat_uses_sampling_and_even_intersections():
    packet = np.zeros(STRIDE_U32, np.uint32)
    packet[176] = 3 | (256 << 1)
    packet[1:3] = 65537
    packet[104], packet[104+18] = 1, 1 << 19
    act = np.array([0., 0., np.log(2.), -1e9, -1e9, -1e9, -1e9], np.float32)
    tiles = np.zeros((4, 576), np.float32)
    for mode, second in [('standard', 4/5), ('sharp', 16/17), ('greedy', 1)]:
        prob, points = placements(packet, act, tiles, PRESETS[mode])
        assert prob == pytest.approx(.75)
        assert sum(p[2] for p in points) == pytest.approx(1.)
        assert points[-1] == pytest.approx((17, 1, second))
        if mode != 'greedy':
            assert points[0] == pytest.approx((17.5, .5, 1-second))
    packet[176] = 0
    assert placements(packet, act, tiles, PRESETS['standard']) == (0., [])


def test_conditional_hand_and_elixir_expectation():
    names = {i: str(i) for i in range(1,125)}
    deck = torch.full((1,124),-20.)
    deck[0,:5] = 10.
    cycle = torch.zeros(1,124,5)
    cycle[0,0,0] = -20.  # Known member of the deck, absent from hand.
    cycle[0,5,0] = 20.   # Conditional hand probability high, deck probability near zero.
    elixir = torch.full((1,21),-100.)
    elixir[0,5] = 100.
    out = SimpleNamespace(opp_deck_logits=deck,opp_cycle_logits=cycle,opp_elixir_logits=elixir)
    assert predictions(out,{'opp_cycle'},names)=={}
    assert predictions(out,{'opp_deck','opp_cycle','opp_elixir'},names)==dict(
        predicted_hand=['2','3','4','5'],predicted_elixir=2.5)


def test_optional_head_binding_and_disabled_republish(tmp_path):
    enabled = {'opp_elixir'}
    model = registry.build('rs_3m_gru', seed=15, enabled_aux=enabled)
    path = publish(tmp_path/'policies', model, 1)
    with np.load(path) as arrays:
        assert set(arrays.files)==registry.public_parameter_keys(model)
    actor = policy(path, 'cpu')
    assert not actor.model.enabled_aux and load_heads(path,actor)==enabled
    assert set(actor.model.p) - registry.public_parameter_keys(model)=={'aux/opp_elixir'}
    torch.testing.assert_close(actor.model.p['aux/opp_elixir'],model.p['aux/opp_elixir'])
    # Reusing an update with the same public weights must not load a stale sidecar.
    bare = registry.build('rs_3m_gru',seed=15)
    with pytest.raises(ValueError,match='analysis heads'):
        publish(path.parent,bare,1)
    fresh_path = publish(tmp_path/'new'/'policies',bare,1)
    fresh = policy(fresh_path,'cpu')
    assert fresh.manifest['npz_sha256']==actor.manifest['npz_sha256']
    assert not load_heads(fresh_path,fresh) and not fresh.model.enabled_aux


@pytest.mark.cuda
def test_rewind_same_branch_and_changed_inputs(tmp_path):
    enabled = {'value','opp_deck','opp_cycle','opp_elixir','self_cycle'}
    model = registry.build('rs_3m_gru', seed=8, enabled_aux=enabled)
    path = publish(tmp_path/'policies', model, 24)
    actor = policy(path, 'cuda')
    plain = policy(path, 'cuda')
    assert not plain.model.enabled_aux
    target = tmp_path/'analysis_heads'/path.name
    with np.load(path) as weights, np.load(target) as heads:
        assert set(weights.files).isdisjoint(AUX_KEYS) and set(heads.files)==AUX_KEYS
    meta = json.loads(target.with_suffix('.json').read_bytes())
    target.with_suffix('.json').write_text(json.dumps(dict(meta, update=25)))
    with pytest.raises(ValueError, match='do not match'):
        load_heads(path, actor)
    target.with_suffix('.json').write_text(json.dumps(meta))
    assert load_heads(path, actor)==enabled and actor.model.enabled_aux==enabled

    def fingerprint(g):
        return (g.battle.state_hash(), g.rng, g.accepted.copy(), g.stale,
                g.delay.previous.packed.tobytes(),
                [x.cpu().numpy().tobytes() for x in g.memory.values()])

    def play(g):
        i, y, x = (int(v) for v in np.argwhere(g.mask)[0])
        g.action(dict(slot=i, col=x, row=y))

    with Engine(web=True) as engine:
        web = PlayableMatch(engine, actor)
        ref = Match(engine, plain)
        try:
            for seat in (0, 1):
                options = dict(human_deck='xbow', opponent_deck='xbow', seed=5, human_seat=seat)
                ref.new_game(options)
                web.new_game(options)
                assert ref.frame['tick'] == OPENING_TICKS and ref.delay.previous is None
                assert len(web.trace) == 1 and web.prediction['observed_tick'] == 85
                while ref.frame['play_open_in_ticks']:
                    ref.step()
                assert web.frame['tick'] == ref.frame['tick'] == 90
                assert fingerprint(web) == fingerprint(ref)
                for i in range(47):
                    if i == 26:
                        for g in (web, ref):
                            play(g)
                    if i == 27:
                        old = web.state(perspective=True)
                        original = fingerprint(web)
                        assert old['human']['pending']
                    web.step()
                    ref.step()
                assert fingerprint(web) == fingerprint(ref)
                old_id = web.id
                web.rewind(dict(game_id=old_id))
                assert web.paused and web.id != old_id and fingerprint(web) == original
                restored = web.state(perspective=True)
                assert restored['tick'] == old['tick'] and restored['human'] == old['human']
                assert restored['ai']['win_history'] == old['ai']['win_history']
                assert restored['ai']['placements'] == old['ai']['placements']
                assert len(restored['ai']['predicted_hand']) == 4
                assert 0 <= restored['ai']['predicted_elixir'] <= 10
                assert 0 <= restored['ai']['win_probability'] <= 1
                assert all('ai' not in row for row in web.trace)
                with pytest.raises(BadRequest):
                    web.action(dict(game_id=old_id))
                for _ in range(20):
                    web.step()
                assert fingerprint(web) == fingerprint(ref)
                web.rewind(dict(game_id=web.id))
                web.rewind(dict(game_id=web.id))
                assert web.frame['tick'] == 125
                for _ in range(20):
                    web.step()
                assert web.accepted[seat] == 0 and not web.frame['human']['pending']
                # D20 orders are pending here. Compare the physical world after deployment.
                assert web.frame['human'] != old['human']
                for _ in range(20):
                    web.step()
                assert web.frame['tick'] == ref.frame['tick']
                assert web.battle.state_hash() != ref.battle.state_hash()
        finally:
            web.close()
            ref.battle.close()
