"""Evaluation-compatible frozen matches. Persist compact seat trajectories and a stratified bank."""
from hashlib import sha256
from itertools import permutations, product
import json
from time import perf_counter

import numpy as np

from ..env.decks import CLASSIC6, fixed
from ..env.engine import vector
from ..env.schema import CONTRACT, PINS, ACTOR
from ..models.apex_deploy import init_seat_rng, sample_logits, STANDARD
from ..publication import policy
from . import TIMES, events, public, targets, trajectory, vocabulary


def schedule(args):
    games = []
    for match, decks in enumerate(permutations(CLASSIC6, 2)):
        if match >= args.matchups:
            break
        for k in range(args.openings_per_matchup):
            oid = match*args.openings_per_matchup+k
            for blue, red in product(range(len(args.actors)), repeat=2):
                games.append(dict(opening=oid, match=match, fold=k % args.folds, seed=args.seed+oid,
                                  decks=decks, blue=blue, red=red))
    return games


class Reservoir:
    """Uniform random priorities within time × source strata. Keep only legal PLAY states."""
    def __init__(self, size, seed, both):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.cap = max(1, int(np.ceil(size/((len(TIMES)+1)*(2 if both else 1)))))
        self.bank = {}

    def add(self, b, active, opening, official, step):
        idx = np.flatnonzero(np.tile(active, 2) & ((b.packed[:, 176] & 15) != 0))
        bucket = int(np.searchsorted(TIMES, step/4, side='right'))
        for flag in (0, 1):
            rows = idx[official[idx % len(active)] == flag]
            if not len(rows):
                continue
            key = bucket, flag
            scores = self.rng.random(len(rows))
            prev = self.bank.get(key)
            if prev is not None and len(prev[0]) == self.cap and scores.min() >= prev[0].max():
                continue
            values = (scores, b.packed[rows], b.oracle[rows], opening[rows % len(active)],
                      np.full(len(rows), bucket), np.full(len(rows), flag))
            if prev is not None:
                values = tuple(np.concatenate(pair) for pair in zip(prev, values))
            keep = np.argsort(values[0])[:self.cap]
            self.bank[key] = tuple(v[keep] for v in values)

    def save(self, path):
        if not self.bank:
            raise ValueError('No playable seats in state bank, increase --max-steps')
        _, *cols = (np.concatenate(z) for z in zip(*self.bank.values()))
        sample = self.rng.permutation(len(cols[0]))[:self.size]
        np.savez_compressed(path, **{k:v[sample] for k,v in zip(
            ('packed','h1','opening','bucket','official'), cols)})
        return len(sample)


def play(env, block, actors, bank, official, limit, audit, hashes):
    n = len(block)
    owners = np.array([g[k] for k in ('blue','red') for g in block])
    seeds = [init_seat_rng(g['seed'], s) for s in (0,1) for g in block]
    opening = np.array([g['opening'] for g in block])
    source = np.isin(owners.reshape(2, n), official).any(0)
    for i, g in enumerate(block):
        env.set_env_decks(i, *(fixed(name) for name in g['decks']))
        env.set_env_next_seed(i, g['seed'])
    env.reset()
    b = env.pack_v4()
    for i, g in enumerate(block):
        h = env.get_env_state_hash(i)
        if h != hashes.setdefault(g['opening'], h):
            raise RuntimeError('Paired opening drift')
        g['initial_hash'] = h
    active = np.ones(n, bool)
    frames = []
    for step in range(limit):
        if b.fault[active].any() or (b.packed[np.tile(active, 2), 177] != step*5).any():
            raise RuntimeError('Invalid pre-action observation')
        bank.add(b, active, opening, source, step)
        slots, tiles = np.zeros((2, 2*n), np.int32)
        for k, actor in enumerate(actors):
            rows = np.flatnonzero((owners == k) & np.tile(active, 2))
            if not len(rows):
                continue
            a, z = actor.forward_batch(b.packed[rows], b.oracle[rows])
            for j, row in enumerate(rows):
                slots[row], tiles[row], seeds[row] = sample_logits(
                    b.packed[row], a[j], z[j], STANDARD, seeds[row])
        for i, digest in audit.items():
            if active[i]:
                r = [i, n+i]
                for v in (b.packed, b.oracle, slots, tiles):
                    digest.update(v[r].tobytes())
                if slots[r].any():
                    block[i].setdefault('commands', []).append([step,*slots[r].tolist(),*tiles[r].tolist()])
        # Inactive vector lanes may have auto-reset. Never append them to a trajectory.
        r = np.flatnonzero(np.tile(active, 2))
        w = b.packed[r]
        f = public(w)
        other = np.roll(np.arange(len(w)), len(w)//2)
        f.update(action=targets(w, slots[r], tiles[r])[other], own=targets(w, slots[r], tiles[r], False),
                 opponent_pending=f['pending'][other],
                 oracle=np.column_stack((f['cards'][other, :4], f['base'][other, 4])).astype(np.float16))
        frames.append((r, f))
        env.step_v4(slots[:n], tiles[:n], slots[n:], tiles[n:], out=b)
        if b.fault[active].any() or not b.accepted[active].all():
            raise RuntimeError('Engine fault or rejected command')
        for i in np.flatnonzero(active & b.meta['done']):
            winner = int(b.meta['winner'][i])
            if winner not in (-1,0,1):
                raise ValueError('Invalid verdict')
            block[i].update(length=step+1, winner=winner, terminal_tick=int(b.meta['tick'][i]))
            active[i] = False
        if not active.any():
            break
    if limit == 1600 and active.any():
        raise RuntimeError('Unfinished game')
    for i in np.flatnonzero(active):
        block[i].update(length=limit, truncated=True)
    for i, digest in audit.items():
        block[i]['audit_sha256'] = digest.hexdigest()
    # Stable grouping retains chronological order within physical seats.
    order = np.argsort(np.concatenate([r for r,_ in frames]), kind='stable')
    units = np.concatenate([f.pop('units') for _,f in frames])
    counts = np.concatenate([f['nunit'] for _,f in frames])
    data = {k:np.concatenate([f[k] for _,f in frames])[order] for k in frames[0][1]}
    delta = counts.cumsum(dtype=int)[order] - data['nunit'].cumsum(dtype=int)
    data['units'] = units[np.arange(len(units)) + np.repeat(delta, data['nunit'])]
    lengths = [g['length'] for g in block]*2
    start, labels, history = 0, [], []
    for length in lengths:
        x = {k:v[start:start+length] for k,v in data.items() if k != 'units'}
        labels.append(trajectory(x))
        history.append(events(x))
        start += length
    data.update({k:np.concatenate([v[k] for v in labels]) for k in labels[0]})
    data.update(history=np.concatenate(history), sizes=np.array(list(map(len,history))), lengths=lengths)
    return data


def collect(args):
    start = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError('Use an empty output directory')
    actors = [policy(p, args.device) for p in args.actors]
    policies = [dict(name=p.stem, sha256=a.manifest['npz_sha256']) for p,a in zip(args.actors, actors)]
    official = [i for i,p in enumerate(policies) if p['sha256'] == PINS[ACTOR]]
    games = schedule(args)
    bank = Reservoir(args.states, args.seed, bool(official))
    shards, hashes = [], {}
    for start_id in range(0, len(games), args.envs):
        block = games[start_id:start_id+args.envs]
        audit = {i:sha256() for i in range(len(block)) if (start_id+i)%101 == 0}
        with vector(len(block), workers=min(len(block), args.workers), seed=args.seed) as env:
            data = play(env, block, actors, bank, official, args.max_steps, audit, hashes)
        name = f'part-{start_id:05d}.npz'
        np.savez_compressed(args.out/name, **data)
        shards.append(dict(name=name, start=start_id, games=len(block), units=len(data['units'])))
        del data
        print(f'collected {start_id+len(block)}/{len(games)} in {perf_counter()-start:.1f}s', flush=True)
    states = bank.save(args.out/'states.npz')
    elapsed = perf_counter()-start
    seats = sum(g['length'] for g in games)*2
    meta = dict(contract=CONTRACT, standard=STANDARD, policies=policies, official=official,
                folds=args.folds, games=games, shards=shards, seed=args.seed, device=args.device,
                cards=np.flatnonzero(vocabulary()).tolist(), states=states, seconds=elapsed,
                seats=seats, seat_s=seats/elapsed, exclude7=False, exclude8=False)
    (args.out/'manifest.json').write_text(json.dumps(meta, allow_nan=False)+'\n')
