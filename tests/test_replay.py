"""Real batch-one replay vs pinned release traces and both native targets."""
import hashlib
import json
from pathlib import Path
import struct

import torch

from crrlv2.env.coordinates import offset
from crrlv2.env.decks import fixed
from crrlv2.env.engine import Battle, Engine, public
from crrlv2.models.apex_deploy import Apex18MActor, init_seat_rng
from web.cr.play_server import Match


def compare(a, b, tick):
    assert a.state_hash() == b.state_hash()
    packets = []
    for side in (0, 1):
        w, o = public(a, side)
        x, y = public(b, side)
        assert int(w[177]) == tick
        assert w.tobytes() == x.tobytes() and o.tobytes() == y.tobytes()
        packets.append((w, o))
    return packets


def replay(main, web, actor, seed, terminal, expected):
    human = seed % 2
    game = Match(web, actor)
    game.new_game(dict(seed=seed, human_seat=human, human_deck='xbow', opponent_deck='xbow'))
    rng = [init_seat_rng(seed, side) for side in (0, 1)]
    trace = hashlib.sha256()
    with game.battle, Battle(main) as ref, Battle(web) as twin:
        for b in ref, twin:
            b.init_paired_deck(pair_seed=seed, blue_deck=fixed(), red_deck=fixed())
        submitted = []
        submit = game.battle.submit_action

        def record(side, slot, tid):
            submitted.append((side, slot, tid))
            return submit(side, slot, tid)

        game.battle.submit_action = record
        obs = compare(ref, twin, 0)
        for tick in range(0, terminal, 5):
            assert ref.state_hash() == game.battle.state_hash()
            assert game.rng == rng[game.ai] and not game.frame['ended']
            moves = []
            for side, (w, o) in enumerate(obs):
                slot, tid, rng[side] = actor.sample_action(w, o, rng_state=rng[side])
                trace.update(struct.pack('<HHQ', slot, tid, rng[side]))
                moves.append((side, slot, tid))
                if slot and side == human:
                    card = main.schema.card_names[int(w[slot]) & 65535]
                    dx, dy = offset(side, card == 'Tesla')
                    assert game.action(dict(slot=slot-1, card=card, col=tid%18-dx,
                                            row=tid//18-dy, game_id=game.id))['accepted']
            submitted.clear()
            game.step()
            assert submitted == moves and game.rng == rng[game.ai]
            for move in moves:
                assert ref.submit_action(*move) == twin.submit_action(*move) == (True, 0)
            for t in range(tick+1, min(tick+5, terminal)+1):
                ref.step()
                twin.step()
                obs = compare(ref, twin, t)
            if tick+5 > terminal:
                ref.step(tick+5-terminal)
                twin.step(tick+5-terminal)
            assert game.battle.state_hash() == ref.state_hash() == twin.state_hash()
        assert game.frame['ended'] and game.frame['tick'] == terminal
        assert trace.hexdigest() == expected
    print(seed, terminal, game.accepted, game.frame['result'], flush=True)
    return sum(game.accepted)


def test_full_replay():
    torch.set_num_threads(1)
    actor = Apex18MActor(device='cuda')
    assert actor.bf16 and actor.low
    traces = json.loads(Path(__file__).with_name('xbow.json').read_text())
    assert len(traces) == 16 and sum(t for t, _ in traces.values()) == 79060
    with Engine() as main, Engine(web=True) as web:
        assert main.lib._handle != web.lib._handle
        plays = sum(replay(main, web, actor, int(seed), *case) for seed, case in traces.items())
    print('total plays', plays)
