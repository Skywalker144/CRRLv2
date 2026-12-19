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
    from .publication import observation_from_manifest
    delays = {observation_from_manifest(a.manifest).command_delay_ticks for a in actors}
    if len(delays) != 1:
        raise ValueError('Mismatched command_delay_ticks')
    for i, j in combinations(range(len(actors)), 2):
        for k, decks in enumerate(openings):
            # Keep both decks, shuffle words and RNG tied to physical seats.
            for blue, red in ((i, j), (j, i)):
                records.append(dict(blue=blue, red=red, seed=seed+k, plays=[0, 0],
                                    decks=[d.card_ids for d in decks]))
    for start in range(0, len(records), 128):
        block = records[start:start+128]
        with vector(len(block), workers=min(len(block), 20), seed=seed,
                    command_delay_ticks=next(iter(delays))) as env:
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


# V2 uses counter-based sampling and a fixed GPU shape. Legacy evaluation above
# retains its CPU multinomial stream for existing training metrics.
SAMPLER = 'splitmix64-physical-cdf-v2'
BLOCK = 16
CACHE_SIZE = 32


def splitmix64(x):
    """Signed storage, wrapping products and logical shifts on CPU or CUDA."""
    def shift(a, k):
        return (a >> k) & ((1 << (64-k))-1)
    z = x - 7046029254386353131
    z = (z ^ shift(z,30)) * -4658895280553007687
    z = (z ^ shift(z,27)) * -7723592293110705685
    return z ^ shift(z,31)


def tempered_logits(act, temp):
    """Preserve WAIT mass. Both Apex implementations mask illegal slots at -1e9."""
    if temp==1:
        return act
    opt = act[:,1:]
    scaled = (opt/temp).masked_fill(opt < -1e8, -1e9)
    shifted = scaled - scaled.logsumexp(1,keepdim=True) + opt.logsumexp(1,keepdim=True)
    return torch.cat((act[:,:1], shifted.masked_fill(opt < -1e8, -1e9)),1)


def sample_gpu(act, tiles, keys, temps):
    """keys stores (uint64 opening seed, physical seat, local decision) per row."""
    seed, seat, step = keys.unbind(1)
    state = splitmix64(seed ^ (seat * -3335678366873096957)) - step*7046029254386353131
    def uniform(x):
        return ((splitmix64(x) >> 11) & ((1<<53)-1)).double() * 2.**-53
    def draw(z, rand):
        cdf = z.double().softmax(1).cumsum(1)
        return (cdf <= rand[:,None]*cdf[:,-1:]).sum(1)
    u = uniform(state)
    greedy = temps[1] == 0
    if greedy:
        slot = torch.where(u < act.softmax(1)[:,0], 0, 1+act[:,1:].argmax(1))
    else:
        slot = draw(tempered_logits(act, temps[1]), u)
    cell = tiles[torch.arange(len(act),device=act.device), (slot-1).clamp(0,3)]
    tile = cell.argmax(1) if greedy else draw(cell/temps[2], uniform(state ^ 0x632BE59BD9B4E019))
    tile = torch.where((slot>0) & (slot<=4),tile,0)
    finite = act.isfinite().all(1) & cell.isfinite().all(1)
    return torch.stack((slot.masked_fill(~finite,-1),tile),1).int()


def load_model(entry, precision, device='cuda'):
    """Use the trainable public forward for both formats, including 18M BF16."""
    from .models import ApexActor
    from .models.apex_deploy import ACTOR_FORMAT
    from .models.primitives import expand
    from .training.checkpoint import digest
    path = Path(entry['path'])
    meta = path.with_suffix('.json')
    if digest(meta) != entry['manifest']:
        raise ValueError('Policy manifest changed')
    doc = json.loads(meta.read_bytes())
    if doc['npz_sha256'] != entry['sha256']:
        raise ValueError('Policy digest changed')
    if doc['format'] == ACTOR_FORMAT:
        model = ApexActor.from_npz(path, mode=precision).eval().requires_grad_(False).to(device)
    else:
        model = policy(path, device, mode=precision).model
    from dataclasses import asdict
    if digest(meta) != entry['manifest'] or asdict(model.observation)!=entry['observation']:
        raise ValueError('Policy or observation contract changed during load')
    model._rollout_weights = {k:expand(k,v) for k,v in model.p.items()}
    return model


class InferencePool:
    """Fixed-BLOCK eager GPU inference with bounded policy cache (no CUDAGraph pool hazards)."""
    def __init__(self, entries, settings):
        self.entries = entries
        self.temps = temperatures(settings['temperature'])
        self.precision = settings['precision']
        self.cache = {}
        self.u = torch.zeros((BLOCK,3712), device='cuda', dtype=torch.int32)
        self.o = self.u.new_zeros((BLOCK,4,576,4))
        self.keys = self.u.new_zeros((BLOCK,3),dtype=torch.long)
        self.result = self.u.new_empty((2*settings['pool_envs'],2))

    def _model(self, name):
        if name in self.cache:
            model = self.cache.pop(name)
            self.cache[name] = model
            return model
        if len(self.cache) >= CACHE_SIZE:
            torch.cuda.synchronize()
            del self.cache[next(iter(self.cache))]
        model = load_model(self.entries[name], self.precision)
        self.cache[name] = model
        return model

    def evict_unused(self, needed):
        stale = [p for p in self.cache if p not in needed]
        if stale:
            torch.cuda.synchronize()
            for p in stale:
                del self.cache[p]

    @torch.inference_mode()
    def act(self, batch, owners, keys):
        # Skip forced WAIT. No mutable RNG state advances on a slot or a batch.
        active = np.flatnonzero((owners >= 0) & ((batch.packed[:,176] & 63) != 0))
        wire = np.zeros((len(owners),2),np.int32)
        if not len(active):
            return wire
        rows = active[owners[active].argsort(kind='stable')]
        ids, counts = np.unique(owners[rows],return_counts=True)
        def upload(x):
            return torch.from_numpy(x[rows]).to('cuda',non_blocking=True)
        u = upload(batch.packed.view(np.int32))
        o = None if batch.oracle is None else upload(batch.oracle.view(np.int32))
        key = upload(keys.view(np.int64))
        start = 0
        for idx, count in zip(ids, counts):
            model = self._model(int(idx))
            oracle_in = self.o if model.observation.use_oracle else self.u[:,:0]
            end = start+int(count)
            while start < end:
                n = min(BLOCK,end-start)
                s = slice(start,start+n)
                if n < BLOCK:
                    self.u[n:].zero_()
                    if o is not None:
                        self.o[n:].zero_()
                    self.keys[n:].zero_()
                self.u[:n].copy_(u[s])
                if o is not None:
                    self.o[:n].copy_(o[s])
                self.keys[:n].copy_(key[s])
                y = model(self.u, oracle_in)
                actions = sample_gpu(y.act, y.tile, self.keys, self.temps)
                self.result[s].copy_(actions[:n])
                start += n
        wire[rows] = self.result[:start].cpu().numpy()
        if (wire[:,0]<0).any():
            raise FloatingPointError('Nonfinite evaluation logits')
        return wire


def _queue(env, jobs, pool, oracle_mode, complete, stopping):
    """Each row owns one current and one staged game. Terminal metadata is old,
    while the returned packet and state hash already belong to the staged game.
    """
    n = env.num_envs
    todo = iter(jobs)
    owners = np.full(2*n,-1,np.int32)
    keys = np.zeros((2*n,3),np.uint64)
    keys[n:,1] = 1
    plays = np.zeros((2,n),np.int32)
    def stage(i):
        job = next(todo,None)
        if job is not None:
            env.set_env_decks(i,*job['decks'])
            env.set_env_next_seed(i,job['seed'],swap_player_words=False)
        return job
    def begin(i,job):
        if job is None:
            owners[i::n] = -1
            return
        job['state_hash'] = env.get_env_state_hash(i)
        owners[i::n] = job['actors']
        keys[i::n,0] = job['seed']
        keys[i::n,2] = 0
        plays[:,i] = 0

    current = [stage(i) for i in range(n)]
    env.reset()
    for i,job in enumerate(current):
        begin(i,job)
    staged = [stage(i) for i in range(n)]
    batch = env.pack_v4(oracle_mode=oracle_mode)
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    left = len(jobs)
    while left and not stopping:
        wire = pool.act(batch,owners,keys).reshape(2,n,2)
        plays += wire[:,:,0] != 0
        keys[:,2] += 1
        live = owners[:n] >= 0
        env.step_v4(*(wire[s,:,k] for s in range(2) for k in range(2)),out=batch,oracle_mode=oracle_mode)
        if batch.fault[live].any() or not batch.accepted[live].all():
            raise RuntimeError('Native evaluation fault or rejected action')
        done = batch.meta['done']
        if (live & (done == 0) & (keys[:n,2]>=1600)).any():
            raise RuntimeError('Incomplete evaluation game')
        for i in np.flatnonzero(live & (done != 0)):
            job = current[i]
            winner = int(batch.meta['winner'][i])
            if winner not in (-1,0,1):
                raise RuntimeError('Invalid verdict')
            complete(job,dict(winner=winner, tick=int(batch.meta['tick'][i]), plays=plays[:,i].tolist(),
                              state_hash=job['state_hash']))
            left -= 1
            current[i] = staged[i]
            begin(i,current[i])
            staged[i] = stage(i)


def play_pooled(entries, jobs, settings, complete, stopping=None):
    """Partition by maximum native capability, then bound the working set of policies."""
    from collections import defaultdict
    from .env.schema import Observation
    views = [Observation(**e['observation']) for e in entries]
    delays = {v.command_delay_ticks for v in views}
    if len(delays)!=1:
        raise ValueError('Mismatched command_delay_ticks')
    if not jobs:
        return
    groups = defaultdict(list)
    for job in jobs:
        a,b = (views[i] for i in job['actors'])
        groups[a.use_oracle or b.use_oracle, a.use_phys_ghost or b.use_phys_ghost].append(job)
    pool = InferencePool(entries,settings)
    for (oracle,ghost),group in groups.items():
        # Keep a cohort resident so a long overtime game cannot thrash the cache.
        cohorts, active = [[]], set()
        for job in group:
            if len(active.union(job['actors'])) > CACHE_SIZE:
                cohorts.append([])
                active.clear()
            cohorts[-1].append(job)
            active.update(job['actors'])
        n = min(settings['pool_envs'],max(map(len,cohorts)))
        with vector(n, workers=min(n,settings['workers']), seed=settings['seed'],
                    command_delay_ticks=next(iter(delays))) as env:
            if not ghost:
                env.set_ghost_options(0,god=False,ability=False,idle_mode=1)
            for chunk in cohorts:
                if stopping:
                    return
                needed = {p for job in chunk for p in job['actors']}
                pool.evict_unused(needed)
                _queue(env,chunk,pool,int(oracle),complete,stopping)
