"""Offline release audit. The immutable upstream actor runs only as a test oracle."""
import hashlib
import runpy

import numpy as np
import torch

from .env.decks import CLASSIC6, check_classic, fixed
from .env.engine import Battle, Engine, public, vector
from .env.schema import ACTOR, ROOT, WEIGHTS, CONTRACT, verify_files, check_oracles
from .models.apex_deploy import Apex18MActor, init_seat_rng, STANDARD, SHARP


def check(value, reason):
    if not value:
        raise RuntimeError(reason)


def observer():
    with Engine() as engine, Battle(engine) as battle:
        for name in CLASSIC6:
            d = fixed(name)
            battle.init_paired_deck(pair_seed=8100, blue_deck=d, red_deck=d)
            for seat in (0, 1):
                check(public(battle, seat)[0][177] == 0, name)
        for key, getter in [('static_tab', engine.static_tables_v4), ('card_desc', engine.card_desc_v4)]:
            array, digest = getter()
            check(CONTRACT[key+'_sha256'] == digest, key)
            np.testing.assert_array_equal(np.load(WEIGHTS/f'{key}_v4.npy'), array)
    totals = []
    with vector(8) as env:
        for i in range(8):
            env.set_env_decks(i, fixed(), fixed('hog-cycle'))
            env.set_env_next_seed(i, 8100+i)
        env.reset()
        first = np.arange(8, dtype=np.uint8) % 2
        empty = np.zeros(8, np.int32)
        batch = env.pack_v4()
        for k in range(65):
            if k in (0, 20, 40, 64):
                dense = env.pack_v4(layout=2, n_chip=4, first_side=first)
                compact = env.oracle_h2c(first_side=first)
                totals.append(check_oracles(dense, compact))
            if k == 64:
                break
            slots, tiles = empty.copy(), empty.copy()
            if k in (23, 41):
                for i, w in enumerate(batch.packed[:8]):
                    legal = np.flatnonzero(np.unpackbits(w[104:176].view(np.uint8), bitorder='little'))
                    if len(legal):
                        slots[i], tiles[i] = 1+legal[0]//576, legal[0]%576
            env.step_v4(slots, tiles, empty, empty, out=batch)
            check(batch.accepted.all() and not batch.fault.any(), 'invalid step')
    check(sum(totals) > 0, 'empty Oracle')
    return dict(classic_cards=check_classic(), classic_openings=len(CLASSIC6), oracle_cards=totals)


def compare_release(samples):
    ref = ROOT/'data/reference/apex18m_torch.py'
    check(hashlib.sha256(ref.read_bytes()).hexdigest() ==
          'fe544ca3cefeaacf625bdca0d0d025f877d131c5e04140a9e1199029fb2276cc', 'wrong reference')
    original = runpy.run_path(str(ref))['Apex18MActor']
    w, o = map(np.stack, zip(*samples))
    result = {}
    for device in ('cpu', 'cuda'):
        ours = Apex18MActor(device=device)
        theirs = original(ACTOR, device=device)
        if device == 'cuda':
            check(ours.bf16 and theirs.bf16 and len(ours.low) == len(theirs.low) > 0, 'BF16 disabled')
        errors = []
        for x, y in zip(ours.forward_batch(w, o), theirs.forward_batch(w, o), strict=True):
            check(np.isfinite(x).all() and x.tobytes() == y.tobytes(), device+' logits mismatch')
            errors.append(float(np.max(abs(x-y))))
        for packet in samples:
            for temp in (STANDARD, SHARP, (1, .8, .7)):
                check(ours.sample_action(*packet, temps=temp, rng_state=42) ==
                      theirs.sample_action(*packet, temps=temp, rng_state=42), 'sampler drift')
        result[device] = dict(max_abs=errors, rows=len(w), bf16_layers=len(ours.low))
    return result


def privacy():
    # Release fixture uses a different in-deck ordering from Classic6.
    hog = fixed('HogRider Musketeer IceGolemite IceSpirits Skeletons Cannon Fireball Log'.split())
    bait = fixed('GoblinBarrel Knight Princess GoblinGang InfernoTower IceSpirits Rocket Log'.split())
    actor = Apex18MActor(device='cuda')
    states = [init_seat_rng(8100, s) for s in (0, 1)]
    checked, plays, samples = {}, [], []
    with Engine() as engine, Battle(engine) as battle, Battle(engine) as clone:
        battle.init_paired_deck(pair_seed=8100, blue_deck=hog, red_deck=bait)
        for tick in range(0, 600, 5):
            observations = [public(battle, s) for s in (0, 1)]
            if tick in (0, 125, 300, 595):
                samples.extend(observations)
            for s, (w, o) in enumerate(observations):
                check(w[177] == tick, 'wrong tick')
                if tick >= 300 and s not in checked and o.view(np.int8).reshape(-1, 16)[:, :15].any():
                    battle.clone_active_to(clone)
                    check(clone.state_hash() == battle.state_hash(), 'clone drift')
                    clone.debug_perturb_private_state(target_side=1-s, new_elixir_units=100000,
                        new_rng_state=1234567, inject_hidden_play_slot=0, inject_hidden_tile_self=135)
                    x, y = public(clone, s)
                    check(clone.state_hash() != battle.state_hash(), 'no private perturbation')
                    check(w.tobytes() == x.tobytes() and o.tobytes() == y.tobytes(), 'privacy leak')
                    checked[s] = tick
            for s, obs in enumerate(observations):
                slot, tile, states[s] = actor.sample_action(*obs, rng_state=states[s])
                check(battle.submit_action(s, slot, tile) == (True, 0), 'action rejected')
                if slot:
                    plays.append([tick, s, slot, tile])
            battle.step(5)
        check(public(battle, 0)[0][177] == 600 and plays and len(checked) == 2, 'incomplete game')
    return dict(ticks=600, plays=plays, perturbed_at=checked, diff_bits=0,
                reference=compare_release(samples))


def verify():
    torch.set_num_threads(1)
    return dict(files=verify_files(), device=torch.cuda.get_device_name(), **observer(), **privacy())
