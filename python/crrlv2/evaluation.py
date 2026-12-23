"""Side-balanced, common-random-number evaluation of public Apex policies."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .cuda_graph import capture
from .env.decks import sample_pair
from .env.engine import vector
from .env.schema import ACTOR, match_protocol
from .env.reaction import Reaction, legal_intents, stale_rejections
from .publication import policy, split_depth
from .models import registry
from .models.recurrent_state import gather_rows, reset_rows, scatter_rows
from .models.apex_deploy import _splitmix64, init_seat_rng, sample_logits, temperatures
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


def _step(env, batch, frame, wire, active, options, delayed):
    n = len(active)
    eligible = None
    if delayed:
        eligible = legal_intents(frame.packed, *wire.reshape(-1, 2).T).reshape(2, n).T
        if ((wire[:, active, 0] != 0) & ~eligible[active].T).any():
            raise RuntimeError('Intent outside the consumed delayed mask')
    env.step_v4(*(wire[s,:,k] for s in range(2) for k in range(2)), out=batch, **options)
    stale = stale_rejections(eligible, batch.accepted, batch.fault)
    rejected = (batch.accepted == 0) & ~stale
    if batch.fault[active].any() or rejected[active].any():
        raise RuntimeError(f'Faults {np.flatnonzero(active & (batch.fault != 0))}, '
                           f'rejected {np.argwhere(active[:,None] & rejected)}')
    return stale


# Keep the GEMM and cuDNN geometry independent of other games ending or
# changing policy. Graph padding is sampled, masked and never scattered.
RECURRENT_BLOCK = 48
RECURRENT_EXECUTOR = 'masked-graph-v1'


class SeatMemory:
    """One object per live bank. Row order is physical blue[0:n], red[0:n]."""
    def __init__(self, n):
        self.reset_before = np.ones(2*n, dtype=bool)
        self.states = {}

    def begin(self, i):
        self.reset_before[i::len(self.reset_before)//2] = True

    def prepare(self):
        # Only the inference thread touches device state. The native worker sets reset flags.
        if self.reset_before.any():
            for name, state in self.states.items():
                mask = torch.as_tensor(self.reset_before,device=state.echo.device)
                self.states[name] = reset_rows(state,mask)
            self.reset_before.fill(False)

    def for_model(self, model):
        name = model.cfg.name
        if name not in self.states:
            self.states[name] = registry.initial_state(model,len(self.reset_before))
        return self.states[name]

    def forward(self, model, u, rows):
        n = len(rows)
        if not 0 < n <= RECURRENT_BLOCK or len(u) != n:
            raise ValueError('Invalid recurrent inference block')
        if n < RECURRENT_BLOCK:
            pad = RECURRENT_BLOCK-n
            rows = torch.cat((rows,rows[-1:].expand(pad)))
            u = torch.cat((u,u[-1:].expand(pad,-1)))
        state = gather_rows(self.for_model(model),rows)
        out, state = registry.step(model,u,u[:,:0],state,auxiliary=False)
        out.act, out.tile = out.act[:n], out.tile[:n]
        return out, gather_rows(state,slice(n))

    def commit(self, model, u, rows, state, actions):
        name = model.cfg.name
        next_state = registry.record_action(state,u,actions)
        self.states[name] = scatter_rows(self.states[name],rows,next_state)


def _live_blocks(actors, owners, done):
    for actor in dict.fromkeys(actors):
        rows = np.flatnonzero([actors[k] is actor and not done[i%len(done)] for i,k in enumerate(owners)])
        if registry.recurrent(getattr(actor,'model',None)):
            for start in range(0,len(rows),RECURRENT_BLOCK):
                yield actor, rows[start:start+RECURRENT_BLOCK]
        elif len(rows):
            yield actor, rows


@torch.inference_mode()
def play(env, records, actors, temps, *, reaction_delay_ticks=0, strict_human_obs=False):
    n = len(records)
    owners = np.array([r[seat] for seat in ('blue', 'red') for r in records])
    states = [init_seat_rng(r['seed'], seat) for seat in (0, 1) for r in records]
    env.reset()
    options = dict(strict_human_obs=True, oracle_mode=0) if strict_human_obs else {}
    delay = Reaction() if reaction_delay_ticks else None
    batch = env.pack_v4(**options)
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    for pair in range(0, n, 2):
        if env.get_env_state_hash(pair) != env.get_env_state_hash(pair+1):
            raise RuntimeError('Paired opening drift')
    memory = SeatMemory(n)
    done = np.zeros(n, bool)
    for _ in range(1600):
        frame = delay.push(batch.packed, batch.oracle) if delay else batch
        slots, tiles = np.zeros((2, 2*n), np.int32)
        memory.prepare()
        for actor,rows in _live_blocks(actors,owners,done):
            model = getattr(actor,'model',None)
            if registry.recurrent(model):
                u = torch.from_numpy(frame.packed[rows].view(np.int32)).to(actor.device)
                ix = torch.as_tensor(rows,device=actor.device)
                out, state = memory.forward(model,u,ix)
                actions,cells = out.act.cpu().numpy(),out.tile.cpu().numpy()
            else:
                actions, cells = actor.forward_batch(frame.packed[rows], None if frame.oracle is None else frame.oracle[rows])
            for j, row in enumerate(rows):
                if registry.recurrent(model) and not (frame.packed[row,176] & 63):
                    states[row],_ = _splitmix64(states[row])
                    continue
                slots[row], tiles[row], states[row] = sample_logits(
                    frame.packed[row], actions[j], cells[j], temps[owners[row]], states[row])
                if slots[row]:
                    records[row%n]['plays'][row//n] += 1
            if registry.recurrent(model):
                intent = torch.as_tensor(np.stack((slots[rows],tiles[rows]),-1),device=actor.device)
                memory.commit(model,u,ix,state,intent)
        active = ~done
        wire = np.stack((slots, tiles), -1).reshape(2, n, 2)
        stale = _step(env, batch, frame, wire, active, options, delay)
        for i, s in np.argwhere(active[:, None] & stale):
            records[i]['plays'][s] -= 1
            records[i]['stale_rejected'] = records[i].get('stale_rejected', 0) + 1
        for i in np.flatnonzero(batch.meta['done'] & ~done):
            winner = int(batch.meta['winner'][i])
            if winner not in (-1, 0, 1):
                raise RuntimeError('Invalid verdict')
            records[i].update(winner=winner, tick=int(batch.meta['tick'][i]))
            done[i] = True
            memory.begin(i)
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
        path,depth = split_depth(path)
        path = Path(path or ACTOR).resolve()
        temps.append(temperatures(name))
        if (path,depth) not in cache:
            cache[path,depth] = policy(path, device, think_loops=depth)
        actors.append(cache[path,depth])
        meta = actors[-1].manifest
        policies.append(dict(name=entry, temps=temps[-1], npz_sha256=meta['npz_sha256'],
                             architecture=meta['profile'], layout_sha256=meta.get('layout_sha256')))
        if hasattr(getattr(actors[-1],'model',None),'think_loops_eval'):
            policies[-1]['think_loops'] = actors[-1].model.think_loops_eval
    records = []
    from .publication import observation_from_manifest
    protocol = match_protocol(observation_from_manifest(a.manifest) for a in actors)
    for i, j in combinations(range(len(actors)), 2):
        for k, decks in enumerate(openings):
            # Keep both decks, shuffle words and RNG tied to physical seats.
            for blue, red in ((i, j), (j, i)):
                records.append(dict(blue=blue, red=red, seed=seed+k, plays=[0, 0],
                                    decks=[d.card_ids for d in decks]))
    for start in range(0, len(records), 128):
        block = records[start:start+128]
        with vector(len(block), workers=min(len(block), 20), seed=seed,
                    command_delay_ticks=protocol['command_delay_ticks']) as env:
            for i, r in enumerate(block):
                env.set_env_decks(i, *openings[r['seed']-seed])
                env.set_env_next_seed(i, r['seed'])
            play(env, block, actors, temps, reaction_delay_ticks=protocol['reaction_delay_ticks'],
                 strict_human_obs=protocol['strict_human_obs'])
    return dict(policies=policies, seed=seed, pairs=pairs, pool=pool, device=device,
                **protocol, stale_rejected=sum(r.get('stale_rejected', 0) for r in records),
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
        if cfg.eval_heuristic:
            return _anchor_matches(cfg, path, expected, update)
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


# V2 uses counter-based sampling. Legacy evaluation above
# retains its CPU multinomial stream for existing training metrics.
SAMPLER = 'splitmix64-physical-cdf-v2'
# Above 64 rows, the 10M BF16 action head changes rounding on the 5090.
BUCKETS = (8,16,32,48,64)
BLOCK = 'bank-graph-v3-10m-bf16-'+'-'.join(map(str,BUCKETS))+'-other-fixed32'
MODEL_CACHE_SIZE = 72
COHORT_MAX_POLICIES = 8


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
    from .training.checkpoint import digest
    path = Path(entry['path'])
    meta = path.with_suffix('.json')
    if digest(meta) != entry['manifest']:
        raise ValueError('Policy manifest changed')
    doc = json.loads(meta.read_bytes())
    if doc['npz_sha256'] != entry['sha256']:
        raise ValueError('Policy digest changed')
    if doc['format'] == ACTOR_FORMAT:
        if 'think_loops' in entry:
            raise ValueError('Unexpected depth on a non-loop policy')
        model = ApexActor.from_npz(path, mode=precision).eval().requires_grad_(False).to(device)
    else:
        model = policy(path, device, mode=precision,think_loops=entry.get('think_loops')).model
    from dataclasses import asdict
    if digest(meta) != entry['manifest'] or asdict(model.observation)!=entry['observation']:
        raise ValueError('Policy or observation contract changed during load')
    model._rollout_weights = registry.expand_frozen_weights(model)
    return model


class _Executor:
    """Permanent graph inputs and weights for one geometry and observation view.

    Weight selection and replay run on the caller stream, ordered with capture.
    No graph references an evictable model or reusable environment buffers.
    """
    def __init__(self, model, flat, temps):
        self.model, self.temps = model, temps
        self.weights = flat.clone()
        self.owner = None
        self.sizes = BUCKETS if model.cfg.name=='apex_10m' and model.mode=='bf16_train' else (32,)
        params = model._rollout_weights
        parts = self.weights.split([w.numel() for w in params.values()])
        model._rollout_weights = {k:x.view_as(w) for (k,w),x in zip(params.items(),parts)}
        # _decode_public also accesses the embedding directly via self.p.
        model.p['0_input/ids'].set_(model._rollout_weights['0_input/ids'])
        self.graphs = {}

    def select(self, owner, flat):
        if self.owner != owner:
            self.weights.copy_(flat)
            self.owner = owner

    def forward(self, u, o, keys):
        y = self.model(u, o if self.model.observation.use_oracle else u[:,:0])
        return sample_gpu(y.act,y.tile,keys,self.temps)

    def replay(self, size, u, o, keys):
        if size not in self.graphs:
            x = u.new_zeros((size,*u.shape[1:]))
            if self.model.observation.strict_human_obs:
                x[:, 178] = 1 << 20  # WAIT padding, including graph warmup
            y = x.new_zeros((size,4,576,4)) if self.model.observation.use_oracle else None
            k = keys.new_zeros((size,3))
            graph, actions = capture(lambda: self.forward(x,y,k), warmup=3)
            self.graphs[size] = graph,x,y,k,actions
        graph,x,y,k,actions = self.graphs[size]
        n = len(u)
        x[:n].copy_(u)
        if y is not None:
            y[:n].copy_(o)
        k[:n].copy_(keys)
        graph.replay()
        return actions[:n]


class _RecurrentExecutor:
    """One static policy slot, never an owner of live episode state.

    Keep the reference forward's 48 rows and expanded weight strides. A
    contiguous re-packing of permuted conv kernels can change cuDNN dispatch.
    """
    @staticmethod
    def _parts(model):
        for key, raw in model.p.items():
            yield key, False, raw
            expanded = model._rollout_weights[key]
            if expanded is not raw:
                yield key, True, expanded

    @staticmethod
    def _size(t):
        return (t.numel()+63)//64*64  # preserve 256-byte alignment for FP32

    @classmethod
    def flatten(cls, model):
        chunks = []
        for _, _, t in cls._parts(model):
            if (t.dtype != torch.float32 or t.storage_offset() or
                    t.untyped_storage().nbytes() != t.numel()*t.element_size()):
                raise ValueError('Expected dense frozen weights')
            raw = t.as_strided((t.numel(),),(1,))
            chunks.append(raw)
            if cls._size(t)>t.numel():
                chunks.append(raw.new_zeros(cls._size(t)-t.numel()))
        return torch.cat(chunks)

    def __init__(self, model, flat, temps):
        self.model, self.temps = model, temps
        self.weights = flat.clone()
        self.owner = None
        offset = 0
        for key, expanded, t in list(self._parts(model)):
            view = self.weights.as_strided(t.shape,t.stride(),offset)
            if expanded:
                model._rollout_weights[key] = view
            else:
                # Unexpanded entries reference this very Parameter, including
                # the direct embedding lookup used by _decode_public.
                t.set_(view)
            offset += self._size(t)
        if offset != flat.numel():
            raise ValueError('Incompatible recurrent policy storage')
        self.graph = None

    def select(self, owner, flat):
        if owner != self.owner:
            self.weights.copy_(flat)
            self.owner = owner

    def forward(self):
        out, state = registry.step(self.model,self.u,None,self.prev,auxiliary=False)
        sampled = sample_gpu(out.act,out.tile,self.keys,self.temps)
        actions = torch.where(self.can_act[:,None],sampled,0)
        # Keep the negative error sentinel for the host, never use it as an
        # embedding or packet index. WAIT rows still commit a real intent.
        return actions, registry.record_action(state,self.u,actions.clamp_min(0))

    def _capture(self, u, keys):
        self.u = u.new_zeros((RECURRENT_BLOCK,u.size(1)))
        self.u[:,178] = 1 << 20
        self.u[:,192:366] = -1
        self.keys = keys.new_zeros((RECURRENT_BLOCK,3))
        self.can_act = torch.zeros(RECURRENT_BLOCK,dtype=torch.bool,device=u.device)
        self.prev = registry.initial_state(self.model,RECURRENT_BLOCK)
        self.used = 0
        self.graph, (self.actions, self.next_state) = capture(self.forward, warmup=3)

    def replay(self, u, keys, can_act, memory, rows):
        if self.graph is None:
            self._capture(u,keys)
        n = len(rows)
        if not 0 < n <= RECURRENT_BLOCK:
            raise ValueError('Invalid graph batch')
        if n < self.used:
            pad = slice(n,self.used)
            self.u[pad].zero_()
            self.u[pad,178] = 1 << 20
            self.u[pad,192:366] = -1
            self.keys[pad].zero_()
            self.can_act[pad].zero_()
        self.u[:n].copy_(u)
        self.keys[:n].copy_(keys)
        self.can_act[:n].copy_(can_act)
        bank = memory.for_model(self.model)
        bank.gather_into(rows,self.prev,self.used)
        self.used = n
        self.graph.replay()
        bank.scatter_from(rows,self.next_state)
        return self.actions[:n]


def recurrent_signature(model, precision, temps):
    sig = model.cfg.name,model.observation,precision,tuple(temps)
    return sig+(model.think_loops_eval,) if hasattr(model,'think_loops_eval') else sig


class InferencePool:
    def __init__(self, entries, settings):
        self.entries = entries
        self.temps = temperatures(settings['temperature'])
        self.precision = settings['precision']
        self.cache, self.executors = {}, {}
        self.stateful = np.array([json.loads(Path(e['path']).with_suffix('.json').read_bytes())['profile']
                                  in registry.PROFILES for e in entries])
        n = 2*settings['pool_envs']
        def host(*shape,dtype=torch.int32):
            return torch.empty(shape,dtype=dtype,pin_memory=True)
        self.u = host(n,3712)
        self.o = host(n,4,576,4)
        self.keys = host(n,3,dtype=torch.long)
        # Low-level callers can use the eager reference with Python hooks.
        # play_pooled explicitly selects the graphed path by default.
        self.graph_recurrent = settings.get('recurrent_cuda_graphs',False) and self.stateful.any()
        if self.graph_recurrent:
            self.row_ids = host(n,dtype=torch.long)
            self.can_act = host(n,dtype=torch.bool)
        self.result = host(n,2)
        self.actions = torch.empty_like(self.result,device='cuda')
        self.seats = self.active = self.forwards = self.loads = 0

    def _model(self, name):
        if name not in self.cache:
            if len(self.cache)>=MODEL_CACHE_SIZE:
                torch.cuda.synchronize()
                del self.cache[next(iter(self.cache))]
            model = load_model(self.entries[name],self.precision)
            self.loads += 1
            if registry.recurrent(model):
                if not self.graph_recurrent:
                    self.cache[name] = model
                    return model
                sig = recurrent_signature(model,self.precision,self.temps)
                flat = _RecurrentExecutor.flatten(model)
                if sig not in self.executors:
                    self.executors[sig] = _RecurrentExecutor(model,flat,self.temps)
            else:
                sig = model.cfg.name,model.observation
                flat = torch.cat([w.reshape(-1) for w in model._rollout_weights.values()])
                if sig not in self.executors:
                    self.executors[sig] = _Executor(model,flat,self.temps)
            self.cache[name] = self.executors[sig],flat
        if registry.recurrent(self.cache[name]):
            return self.cache[name]
        executor, flat = self.cache[name]
        executor.select(name,flat)
        return executor

    def act(self, batch, owners, keys, memory=None, *, cpu_seats=None):
        live = owners >= 0
        can_act = (batch.packed[:,176] & 63) != 0
        active = np.flatnonzero(live & (can_act | self.stateful[owners]))
        if memory is not None:
            memory.prepare()
        elif self.stateful.any():
            raise ValueError('Stateful pooled evaluation needs bank-local SeatMemory')
        self.seats += int(np.count_nonzero(live))
        self.active += int(np.count_nonzero(live & can_act))
        wire = np.zeros((len(owners),2),np.int32)
        if not len(active):
            if cpu_seats is not None:
                cpu_seats(wire)
            return wire
        rows = active[owners[active].argsort(kind='stable')]
        ids, counts = np.unique(owners[rows],return_counts=True)
        n = len(rows)
        def upload(dst,src):
            host = dst[:n]
            np.take(src,rows,axis=0,out=host.numpy(),mode='clip')
            return host.to('cuda',non_blocking=True)
        u = upload(self.u,batch.packed.view(np.int32))
        o = None if batch.oracle is None else upload(self.o,batch.oracle.view(np.int32))
        key = upload(self.keys,keys.view(np.int64))
        if self.graph_recurrent:
            allowed = upload(self.can_act,can_act)
            self.row_ids[:n].numpy()[:] = rows
            row_ids = self.row_ids[:n].to('cuda',non_blocking=True)
        start = 0
        for name,count in zip(ids,counts):
            runner = self._model(int(name))
            end = start+int(count)
            if isinstance(runner,_RecurrentExecutor):
                for first in range(start,end,RECURRENT_BLOCK):
                    self.forwards += 1
                    s = slice(first,min(end,first+RECURRENT_BLOCK))
                    self.actions[s].copy_(runner.replay(u[s],key[s],allowed[s],memory,row_ids[s]))
                start = end
                continue
            if registry.recurrent(runner):
                for first in range(start,end,RECURRENT_BLOCK):
                    self.forwards += 1
                    s = slice(first,min(end,first+RECURRENT_BLOCK))
                    ix = torch.as_tensor(rows[s],device=u.device)
                    out,state = memory.forward(runner,u[s],ix)
                    intent = self.actions[s].zero_()
                    free = np.flatnonzero(can_act[rows[s]])
                    if len(free):
                        selected = torch.as_tensor(free,device=u.device)
                        choice = sample_gpu(out.act[selected],out.tile[selected],key[s][selected],self.temps)
                        intent.index_copy_(0,selected,choice)
                    memory.commit(runner,u[s],ix,state,intent)
                start = end
                continue
            while start<end:
                self.forwards += 1
                size = next((b for b in runner.sizes if b>=end-start),runner.sizes[-1])
                s = slice(start,min(end,start+size))
                args = u[s],None if o is None else o[s],key[s]
                out = runner.replay(size,*args)
                self.actions[s].copy_(out)
                start = s.stop
        # The simulator needs this bank's actions now. One fence also protects
        # the pinned staging areas before they are reused by the other bank.
        self.result[:n].copy_(self.actions[:n],non_blocking=True)
        if cpu_seats is not None:
            cpu_seats(wire)
        torch.cuda.current_stream().synchronize()
        wire[rows] = self.result[:n].numpy()
        if (wire[:,0]<0).any():
            raise FloatingPointError('Nonfinite evaluation logits')
        return wire


def _bank(env, jobs, oracle_mode, complete, view):
    """Each row owns one current and one staged game. Terminal metadata is old,
    while the returned packet and state hash already belong to the staged game.
    """
    n = env.num_envs
    todo = iter(jobs)
    memory = SeatMemory(n)
    owners = np.full(2*n,-1,np.int32)
    keys = np.zeros((2*n,3),np.uint64)
    keys[n:,1] = 1
    plays = np.zeros((2,n),np.int32)
    cards = np.zeros_like(plays)
    stale_counts = np.zeros_like(plays)
    previous = np.zeros_like(plays)
    repeats = np.zeros_like(plays)
    stale_repeats = np.zeros_like(plays)
    delay = Reaction() if view.reaction_delay_ticks else None
    options = dict(oracle_mode=oracle_mode, strict_human_obs=view.strict_human_obs)
    def stage(i):
        job = next(todo,None)
        if job is not None:
            env.set_env_decks(i,*job['decks'])
            env.set_env_next_seed(i,job['seed'],swap_player_words=False)
        return job
    def begin(i,job):
        memory.begin(i)
        if job is None:
            owners[i::n] = -1
            return
        job['state_hash'] = env.get_env_state_hash(i)
        owners[i::n] = job['actors']
        keys[i::n,0] = job['seed']
        keys[i::n,2] = 0
        cards[:,i] = plays[:,i] = 0
        stale_counts[:,i] = previous[:,i] = repeats[:,i] = stale_repeats[:,i] = 0

    current = [stage(i) for i in range(n)]
    env.reset()
    for i,job in enumerate(current):
        begin(i,job)
    staged = [stage(i) for i in range(n)]
    batch = env.pack_v4(**options)
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    left = len(jobs)
    while left:
        frame = delay.push(batch.packed, batch.oracle) if delay else batch
        wire = (yield frame,owners,keys,memory).reshape(2,n,2)
        plays += wire[:,:,0] != 0
        keys[:,2] += 1
        live = owners[:n] >= 0
        stale = _step(env, batch, frame, wire, live, options, delay)
        plays -= stale.T
        stale_counts += stale.T
        slots = wire[:,:,0]
        cards += (slots > 0) & (slots <= 4) & ~stale.T
        same = (slots != 0) & (slots == previous)
        repeats += same
        stale_repeats += same & stale.T
        previous[:] = slots
        done = batch.meta['done']
        if (live & (done == 0) & (keys[:n,2]>=1600)).any():
            raise RuntimeError('Incomplete evaluation game')
        for i in np.flatnonzero(live & (done != 0)):
            job = current[i]
            winner = int(batch.meta['winner'][i])
            if winner not in (-1,0,1):
                raise RuntimeError('Invalid verdict')
            complete(job,dict(winner=winner, tick=int(batch.meta['tick'][i]), plays=plays[:,i].tolist(),
                              accepted_cards=cards[:,i].tolist(),
                              stale_rejected=int(stale_counts[:,i].sum()), stale_by_seat=stale_counts[:,i].tolist(),
                              same_slot=repeats[:,i].tolist(), stale_same_slot=stale_repeats[:,i].tolist(),
                              state_hash=job['state_hash']))
            left -= 1
            current[i] = staged[i]
            begin(i,current[i])
            staged[i] = stage(i)


def _clusters(jobs):
    """Pack undirected policy pairs densely, prioritizing shared endpoints."""
    from collections import defaultdict
    pairs = defaultdict(list)
    for job in jobs:
        pairs[tuple(sorted(job['actors']))].append(job)
    while pairs:
        chunk, active = [], set()
        while pairs:
            valid = (p for p in pairs if len(active.union(p))<=COHORT_MAX_POLICIES)
            pair = max(valid,key=lambda p:(len(active.intersection(p)),len(pairs[p])),default=None)
            if pair is None:
                break
            active.update(pair)
            chunk.extend(pairs.pop(pair))
        yield chunk


def _advance(bank, wire):
    try:
        return bank.send(wire)
    except StopIteration:
        return None


@torch.inference_mode()
def _anchor_matches(cfg, path, expected, update):
    """Common paired openings, one model cache, independent game memory per anchor."""
    from dataclasses import asdict
    from time import perf_counter
    from . import heuristic_bot
    from .publication import depth_options, observation_from_manifest
    from .training.checkpoint import digest
    from .models.primitives import COMPENSATED

    start = perf_counter()
    entries, policies, views = [], [], []
    for p in [Path(path)] + ([Path(cfg.eval_opponent)] if cfg.eval_opponent else []):
        meta = p.with_suffix('.json')
        doc = json.loads(meta.read_bytes())
        view = observation_from_manifest(doc)
        sha = digest(p)
        if sha != doc['npz_sha256'] or entries and sha != expected:
            raise ValueError('Evaluation policy changed during training')
        entries.append(dict(path=str(p), manifest=digest(meta), sha256=sha,
                            observation=asdict(view), **depth_options(doc)))
        views.append(view)
        policies.append(dict(name=f'{cfg.eval_temperature}@{p.name}', npz_sha256=sha,
                             architecture=doc['profile'], layout_sha256=doc.get('layout_sha256')))
    protocol = match_protocol(views)
    filters = {key: cfg.pool not in ('fixed','classic6') if getattr(cfg,key) is None
               else getattr(cfg,key) for key in ('exclude7','exclude8')}
    rng = np.random.default_rng(cfg.eval_seed)
    openings = [sample_pair(cfg.pool, rng, deck=cfg.deck, **filters) for _ in range(cfg.eval_pairs)]
    size = min(96, 2*len(openings))
    pool = InferencePool(entries, dict(precision=COMPENSATED, temperature=cfg.eval_temperature,
                                     pool_envs=size, recurrent_cuda_graphs=True))

    def match(bot):
        begin = perf_counter()
        players = views[:1] if bot else views
        records = []
        jobs = []
        for k, decks in enumerate(openings):
            for actors in ((0,1),(1,0)):
                jobs.append(dict(actors=actors, seed=cfg.eval_seed+k, decks=decks, index=len(records)))
                records.append(dict(blue=actors[0], red=actors[1], seed=cfg.eval_seed+k,
                                    decks=[d.card_ids for d in decks]))
        def complete(job, result):
            records[job['index']].update(result)
        for offset in range(0,len(jobs),size):
            block = jobs[offset:offset+size]
            n = len(block)
            with vector(n, workers=min(16,n), seed=cfg.eval_seed,
                        command_delay_ticks=views[0].command_delay_ticks) as env:
                if not any(v.use_phys_ghost for v in players):
                    env.set_ghost_options(0,god=False,ability=False,idle_mode=1)
                bank = _bank(env, block, int(any(v.use_oracle for v in players)), complete, views[0])
                delay = Reaction() if bot and views[0].reaction_delay_ticks else None
                lane = heuristic_bot.DelayedLane(2*n) if delay else None
                strict = None
                state = next(bank)
                while state is not None:
                    frame,owners,keys,memory = state
                    if bot:
                        rows = np.flatnonzero(owners == 1)
                        if lane is not None:
                            # _bank.begin resets the decision counter. Both the blank
                            # packet and the first real delayed packet have tick zero.
                            fresh = rows[keys[rows, 2] == 0]
                            if fresh.size:
                                lane.reset(fresh)
                        def respond(wire):
                            nonlocal strict
                            if not views[0].strict_human_obs:
                                # Strict observations must be packed natively, even vs an
                                # assisted actor. Preserve the same pre-submit delay.
                                strict = env.pack_v4(oracle_mode=0,strict_human_obs=True,out=strict)
                                if strict.fault.any():
                                    raise RuntimeError('Strict bot observation fault')
                                public = delay.push(strict.packed,None) if delay else strict
                                frame.packed[rows] = public.packed[rows]
                            packets = frame.packed[rows]
                            wire[rows] = lane.step(packets,rows) if lane else heuristic_bot.act(packets)
                        wire = pool.act(frame,np.where(owners==1,-1,owners),keys,memory,cpu_seats=respond)
                    else:
                        wire = pool.act(*state)
                    state = _advance(bank,wire)
        opponent = (dict(name=heuristic_bot.VERSION, strict_human_obs=True,
                         source_sha256=digest(Path(heuristic_bot.__file__))) if bot else policies[1])
        return dict(anchor='heuristic' if bot else 'frozen', update=update, seconds=perf_counter()-begin,
                    policies=[policies[0],opponent], pairs=cfg.eval_pairs, seed=cfg.eval_seed,
                    opponent_sha256=opponent.get('npz_sha256',opponent.get('source_sha256')),
                    actor_sha256=entries[0]['sha256'], temperature=cfg.eval_temperature, sampler=SAMPLER,
                    precision=COMPENSATED, pool=cfg.pool, device='cuda', **protocol, **filters,
                    results=records, stale_rejected=sum(g['stale_rejected'] for g in records),
                    rejections=0, **summary_counts(records))

    with torch.cuda.stream(torch.cuda.Stream()):
        row = match(not cfg.eval_opponent)
        if cfg.eval_opponent:
            row['heuristic'] = match(True)
    row.update(total_seconds=perf_counter()-start,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    return row


def _series(env, queue, mode, complete, view):
    # Only this bank drains at a cohort boundary. Its peer can keep stepping.
    for chunk in queue:
        yield from _bank(env,chunk,mode,complete,view)


@torch.inference_mode()
def play_pooled(entries, jobs, settings, complete, stopping=None):
    """Coalesce small GPU-bound cohorts. Overlap two banks for longer queues."""
    from collections import defaultdict, deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from .env.schema import Observation
    views = [Observation(**e['observation']) for e in entries]
    protocol = match_protocol(views)
    if not jobs:
        return
    groups = defaultdict(list)
    for job in jobs:
        a,b = (views[i] for i in job['actors'])
        groups[a.use_oracle or b.use_oracle, a.use_phys_ghost or b.use_phys_ghost].append(job)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pool = InferencePool(entries,{'recurrent_cuda_graphs':True, **settings})
        try:
            for (oracle,ghost),group in groups.items():
                width = min(settings['pool_envs'],len(group))
                workers = settings['workers']
                chunks = sorted(_clusters(group),key=len,reverse=True)
                # When the entire cohort fits, splitting a policy over two banks
                # almost doubles its padded forwards late in the match. The fixed
                # graph shapes and RNG tied to physical seats remain unchanged.
                compact = (protocol['strict_human_obs'] and pool.stateful.any()
                           and len(chunks)==1 and len(group)<=width)
                nb = 1 if compact else min(2,width,workers)
                queues = [[] for _ in range(nb)]
                if nb==2 and len(chunks)==1:
                    cut = len(group)//2
                    chunks = [chunks[0][:cut],chunks[0][cut:]]
                for chunk in chunks:
                    min(queues,key=lambda q:sum(map(len,q))).append(chunk)
                sizes = [min(max(map(len,q)),(width+i)//nb) for i,q in enumerate(queues)]
                # A short peer may leave spare rows. Give them to the larger
                # bank before staging any jobs behind its first wave.
                for i,q in enumerate(queues):
                    sizes[i] += min(width-sum(sizes),max(map(len,q))-sizes[i])
                with ExitStack() as stack:
                    pending = deque()
                    for i,(q,n) in enumerate(zip(queues,sizes)):
                        env = stack.enter_context(vector(n,workers=min(n,(workers+i)//nb),
                            seed=settings['seed'],command_delay_ticks=protocol['command_delay_ticks']))
                        if not ghost:
                            env.set_ghost_options(0,god=False,ability=False,idle_mode=1)
                        bank = _series(env,q,int(oracle),complete,views[0])
                        pending.append((bank,None))
                    if nb == 1:
                        state = next(bank)
                        while state is not None and not stopping:
                            state = _advance(bank, pool.act(*state))
                        if stopping:
                            return
                        continue
                    # Exit the executor before either VecEnv is released.
                    with ThreadPoolExecutor(max_workers=1) as cpu:
                        while pending and not stopping:
                            bank,future = pending.popleft()
                            state = next(bank) if future is None else future.result()
                            if state is not None:
                                wire = pool.act(*state)
                                pending.append((bank,cpu.submit(_advance,bank,wire)))
                    if stopping:
                        return
        finally:
            stream.synchronize()
        return dict(model_loads=pool.loads,seat_decisions=pool.seats,active_seats=pool.active,
                    gpu_forwards=pool.forwards,mean_active_batch=pool.active/max(1,pool.forwards),
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
