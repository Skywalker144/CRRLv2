import numpy as np
import pytest
import torch

from crrlv2.env.coordinates import from_world, mirror, mirror_world, tile_and_world, to_world, ui_mask
from crrlv2.env.decks import (CLASSIC6, POOLS, assert_generated_deck, classic_core_80, fixed,
                              load_decks, sample_pair)
from crrlv2.env.engine import Battle, Engine
from crrlv2.models.apex_deploy import (apply_eval_temp_7way, extract_legal_masks, temperatures)
from crrlv2.env.schema import verify_files, Observation
from web.cr.play_server import View


def test_release():
    assert verify_files()
    for bad in [dict(command_delay_ticks=25),dict(reaction_delay_ticks=0),dict(strict_human_obs=False)]:
        with pytest.raises(ValueError):
            Observation(**bad)


def test_pools():
    assert len(load_decks()) == 900 and len(classic_core_80()) == 80
    assert fixed().avg_elixir == 3 and len(CLASSIC6) == 6
    with pytest.raises(ValueError, match='seven-card'):
        fixed(exclude7=True)
    assert fixed(exclude8=True) == fixed()
    with pytest.raises(ValueError):
        fixed(['Tesla']*8)
    for pool in POOLS:
        rng = np.random.default_rng(42)
        pairs = [sample_pair(pool, rng) for _ in range(60)]
        for pair in pairs:
            for d in pair:
                assert len(set(d.card_ids)) == 8
                if pool not in ('fixed', 'classic6'):
                    assert assert_generated_deck(d.card_ids)
        if pool == 'mixed900':
            assert any(d.deck_id.startswith('m_') for pair in pairs for d in pair)


def test_temperature():
    z = np.array([1., -1e9, -3., -1., 2., -1e9, -1e9], np.float32)
    legal = z[1:] > -1e8
    for temp in (.25, .5, .7, 1.):
        logits = apply_eval_temp_7way(z, legal, temp)
        torch.testing.assert_close(logits.softmax(0)[0], torch.from_numpy(z).softmax(0)[0])
    for bad in ['nan,1,1', '1,-1,1', '1,0,1', '1,1', '0,1,1']:
        with pytest.raises(ValueError):
            temperatures(bad)


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('even', [False, True])
def test_every_grid_point(seat, even):
    for tid in range(576):
        y, x = divmod(tid, 18)
        if even and (not x or not y):
            with pytest.raises(ValueError):
                to_world(seat, tid, even)
            with pytest.raises(ValueError):
                mirror(tid, even)
            continue
        world = to_world(seat, tid, even)
        assert from_world(seat, *world, even) == tid
        reflected = mirror(tid, even)
        assert reflected == 18*y+(18 if even else 17)-x
        assert mirror(reflected, even) == tid
        assert to_world(seat, reflected, even) == mirror_world(*world)


@pytest.mark.parametrize('seat', [0, 1])
@pytest.mark.parametrize('name', ['Fireball', 'Knight', 'Xbow', 'Tesla', 'GoblinDrill'])
def test_every_legal_command(name, seat):
    deck = fixed([*CLASSIC6['xbow'][:-1], 'GoblinDrill'])
    with Engine(web=True) as engine, Battle(engine) as battle, Battle(engine) as copy:
        view = View(engine)
        cid = engine.schema.name_to_v2_card[name]
        even = engine.card_is_even_fp(cid)
        assert even == (name in ('Tesla', 'GoblinDrill'))
        for seed in range(30):
            battle.init_paired_deck(pair_seed=seed, blue_deck=deck, red_deck=deck)
            battle.step(120)
            w = view.strict(battle, seat)
            hand = list(w[1:5] & 65535)
            if cid in hand:
                break
        slot = hand.index(cid)
        raw = np.unpackbits(w[104:176].view(np.uint8), bitorder='little').reshape(4, 576)
        legal = extract_legal_masks(w)[1][slot]
        assert legal.any() and np.array_equal(raw[slot], legal)
        if even:
            assert not legal[:18].any() and not legal[::18].any()
        seen = set()
        for row, col in np.argwhere(ui_mask(w, seat)[slot]):
            tid, x, y = tile_and_world(seat, even, col, row)
            battle.clone_active_to(copy)
            assert copy.submit_action(seat, slot+1, tid) == (True, 0)
            pending = view.read(copy, seat)[-2]
            # PlacementSearch::find applies symmetrical_snap after world conversion.
            if name == 'Knight':
                x -= int(x < 9000)
                y -= seat
            assert pending[0][:3] == [cid, x, y]
            seen.add(tid)
        assert seen == set(np.flatnonzero(legal))
        print(name, seat, len(seen), flush=True)
