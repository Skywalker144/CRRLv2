"""Side-balanced, common-random-number evaluation of public Apex policies."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .env.decks import sample_pair
from .env.engine import vector
from .env.schema import ACTOR
from .publication import policy
from .models.apex_deploy import init_seat_rng, sample_logits, temperatures
from .solvers import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash


def summarize(records, n):
    wins, games = np.zeros((2, n, n))
    for game in records:
        i, j = game['blue'], game['red']
        score = (game['winner'] + 1)/2
        wins[i, j] += score
        wins[j, i] += 1-score
        games[i, j] += 1
        games[j, i] += 1
    if (games + np.eye(n) <= 0).any():
        raise ValueError('Incomplete round robin')
    rates = np.divide(wins, games, out=np.full_like(wins, .5), where=games > 0)
    return dict(win_rates=rates.tolist(), games=games.tolist(),
                elo=bradley_terry_elo(wins, games).tolist(),
                nash=solve_symmetric_nash(rates).as_dict(),
                prd=solve_projected_replicator_dynamics(rates).as_dict())


def play(env, records, actors, temps):
    n = len(records)
    owners = np.array([r[seat] for seat in ('blue', 'red') for r in records])
    states = [init_seat_rng(r['seed'], seat) for seat in (0, 1) for r in records]
    env.reset()
    batch = env.pack_v4()
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    for pair in range(0, n, 2):
        if env.get_env_state_hash(pair) != env.get_env_state_hash(pair+1):
            raise RuntimeError('Paired opening drift')
    done = np.zeros(n, bool)
    for _ in range(1600):
        slots, tiles = np.zeros((2, 2*n), np.int32)
        for actor in dict.fromkeys(actors):
            rows = np.flatnonzero([actors[k] is actor and not done[i%n] for i, k in enumerate(owners)])
            if not len(rows):
                continue
            actions, cells = actor.forward_batch(batch.packed[rows], batch.oracle[rows])
            for j, row in enumerate(rows):
                slots[row], tiles[row], states[row] = sample_logits(
                    batch.packed[row], actions[j], cells[j], temps[owners[row]], states[row])
                if slots[row]:
                    records[row%n]['plays'][row//n] += 1
        active = ~done
        env.step_v4(slots[:n], tiles[:n], slots[n:], tiles[n:], out=batch)
        if batch.fault[active].any() or not batch.accepted[active].all():
            raise RuntimeError(f'Faults {np.flatnonzero(active & (batch.fault != 0))}, '
                               f'rejected {np.argwhere(active[:,None] & (batch.accepted == 0))}')
        for i in np.flatnonzero(batch.meta['done'] & ~done):
            winner = int(batch.meta['winner'][i])
            if winner not in (-1, 0, 1):
                raise RuntimeError('Invalid verdict')
            records[i].update(winner=winner, tick=int(batch.meta['tick'][i]))
            done[i] = True
        if done.all():
            return
    raise RuntimeError('Incomplete games')


def evaluate(entrants, *, pairs, seed, pool, deck, exclude7, exclude8, device):
    if len(entrants) < 2 or pairs < 1 or seed < 0 or seed+pairs > 2**64:
        raise ValueError('Expected at least two entrants, positive pairs and uint64 seeds')
    training = pool not in ('fixed', 'classic6')
    filters = dict(exclude7=training if exclude7 is None else exclude7,
                   exclude8=training if exclude8 is None else exclude8)
    rng = np.random.default_rng(seed)
    openings = [sample_pair(pool, rng, deck=deck, **filters) for _ in range(pairs)]
    cache, actors, temps, policies = {}, [], [], []
    for entry in entrants:
        name, _, path = entry.partition('@')
        path = Path(path or ACTOR).resolve()
        temps.append(temperatures(name))
        if path not in cache:
            cache[path] = policy(path, device)
        actors.append(cache[path])
        policies.append(dict(name=entry, temps=temps[-1], npz_sha256=actors[-1].manifest['npz_sha256']))
    records = []
    for i, j in combinations(range(len(actors)), 2):
        for k, decks in enumerate(openings):
            # Keep both decks, shuffle words and RNG tied to physical seats.
            for blue, red in ((i, j), (j, i)):
                records.append(dict(blue=blue, red=red, seed=seed+k, plays=[0, 0],
                                    decks=[d.card_ids for d in decks]))
    for start in range(0, len(records), 128):
        block = records[start:start+128]
        with vector(len(block), workers=min(len(block), 20), seed=seed) as env:
            for i, r in enumerate(block):
                env.set_env_decks(i, *openings[r['seed']-seed])
                env.set_env_next_seed(i, r['seed'])
            play(env, block, actors, temps)
    return dict(policies=policies, seed=seed, pairs=pairs, pool=pool, device=device,
                **filters, results=records, rejections=0, **summarize(records, len(actors)))


def save(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    lines = ['# Apex evaluation', '',
             f"Seed {report['seed']} · {report['pool']} · {len(report['results'])} games", '',
             '| ID | Policy | BT Elo | Nash | PRD |', '|---|---|---:|---:|---:|']
    for i, p in enumerate(report['policies']):
        lines.append(f"| {i} | `{p['name']}` | {report['elo'][i]:.2f} | "
                     f"{report['nash']['weights'][i]:.4f} | {report['prd']['weights'][i]:.4f} |")
    lines += ['', '## Win rates (draw = 0.5)', '', '| ID | ' +
              ' | '.join(map(str, range(len(report['policies']))))+' |',
              '|---|'+'---:|'*len(report['policies'])]
    for i, row in enumerate(report['win_rates']):
        lines.append(f'| {i} | '+' | '.join(f'{x:.2%}' for x in row)+' |')
    lines += ['', '| Seed | Blue | Red | Winner | Tick |', '|---|---|---|---|---:|']
    for r in report['results']:
        verdict = {1:'blue', -1:'red', 0:'draw'}[r['winner']]
        lines.append(f"| {r['seed']} | {r['blue']} | {r['red']} | {verdict} | {r['tick']} |")
    (output/'results.md').write_text('\n'.join(lines)+'\n')


def summary_counts(records):
    """Score each opening twice from the first policy's perspective."""
    outcomes = [g['winner']*(1 if g['blue']==0 else -1) for g in records]
    pairs = [(2+a+b)/4 for a, b in zip(outcomes[::2], outcomes[1::2])]
    return dict(wins=outcomes.count(1), draws=outcomes.count(0), losses=outcomes.count(-1),
                pair_scores=pairs, score=sum(pairs)/len(pairs))


def frozen_match(cfg, path, expected, update):
    from time import perf_counter
    from .training.learner import random_state, restore_random
    from .training.checkpoint import digest
    before = random_state()
    start = perf_counter()
    try:
        opponent = Path(cfg.eval_opponent).resolve()
        if digest(opponent) != expected:
            raise ValueError('Frozen reference changed during training')
        temp = cfg.eval_temperature
        match = evaluate([f'{temp}@{p}' for p in (path, opponent)], pairs=cfg.eval_pairs,
                         seed=cfg.eval_seed, pool=cfg.pool, deck=cfg.deck, exclude7=cfg.exclude7,
                         exclude8=cfg.exclude8, device='cuda')
        if match['policies'][1]['npz_sha256'] != expected:
            raise ValueError('Opponent identity mismatch')
        return dict(update=update, seconds=perf_counter()-start, opponent_sha256=expected,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    actor_sha256=match['policies'][0]['npz_sha256'], temperature=temp,
                    **summary_counts(match['results']), **match)
    finally:
        restore_random(before)
