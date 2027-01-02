"""Side-balanced, common-random-number evaluation of public policies."""
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .cuda_graph import capture
from .env.decks import sample_pair
from .env.engine import vector, OpeningReaction
from .env.schema import OPENING_TICKS, match_protocol
from .env.reaction import legal_intents, stale_rejections
from .publication import policy
from .models import registry
from .models.recurrent_state import gather_rows, reset_rows, scatter_rows
from .models.apex_deploy import TILE_STREAM, _splitmix64, init_seat_rng, sample_logits, temperatures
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


SEATWISE_INPUT = 'seatwise-board-v4-public-v1'


def packet_protocol(profiles, *, seatwise_views=False):
    """Allow mixed layouts only for a pool routing public rows by physical seat."""
    if type(seatwise_views) is not bool:
        raise ValueError('seatwise_views must be a boolean')
    kinds = {registry.is_board(name) for name in profiles}
    if len(kinds) > 1:
        if seatwise_views:
            return {'actor_input': SEATWISE_INPUT}
        raise ValueError('Board and V4 policies need separate public observation protocols')
    return {'actor_input': 'board-public-v1'} if True in kinds else {}


def _step(env, batch, frame, wire, active, *, board=False, visible_age=False):
    n = len(active)
    eligible = legal_intents(frame.packed, *wire.reshape(-1, 2).T).reshape(2, n).T
    if ((wire[:, active, 0] != 0) & ~eligible[active].T).any():
        raise RuntimeError('Intent outside the consumed delayed mask')
    env.step_v4(*(wire[s,:,k] for s in range(2) for k in range(2)), out=batch,
                board=board, visible_age=visible_age)
    stale = stale_rejections(eligible, batch.accepted, batch.fault)
    rejected = (batch.accepted == 0) & ~stale
    if batch.fault[active].any() or rejected[active].any():
        raise RuntimeError(f'Faults {np.flatnonzero(active & (batch.fault != 0))}, '
                           f'rejected {np.argwhere(active[:,None] & rejected)}')
    return stale


# Keep the GEMM and cuDNN geometry independent of other games ending or
# changing policy. Graph padding is sampled, masked and never scattered.
RECURRENT_BLOCK = 48
MAX_REPLAY_STREAMS = 6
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
                mask = torch.as_tensor(self.reset_before,device=next(iter(state.values())).device)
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
        out, state = registry.step(model,u,state)
        out.act, out.tile = out.act[:n], out.tile[:n]
        return out, gather_rows(state,slice(n))

    def commit(self, model, u, rows, state, actions):
        name = model.cfg.name
        next_state = registry.record_action(state,u,actions)
        self.states[name] = scatter_rows(self.states[name],rows,next_state)


def _live_blocks(actors, owners, done):
    for actor in dict.fromkeys(actors):
        rows = np.flatnonzero([actors[k] is actor and not done[i%len(done)] for i,k in enumerate(owners)])
        for start in range(0,len(rows),RECURRENT_BLOCK):
            yield actor, rows[start:start+RECURRENT_BLOCK]


@torch.inference_mode()
def play(env, records, actors, temps):
    n = len(records)
    owners = np.array([r[seat] for seat in ('blue', 'red') for r in records])
    states = [init_seat_rng(r['seed'], seat) for seat in (0, 1) for r in records]
    env.reset()
    delay = OpeningReaction()
    board = bool(packet_protocol(a.model.cfg.name for a in actors))
    visible_age = any(registry.uses_visible_age(a.model) for a in actors)
    batch = env.pack_v4(board=board, visible_age=visible_age)
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    for pair in range(0, n, 2):
        if env.get_env_state_hash(pair) != env.get_env_state_hash(pair+1):
            raise RuntimeError('Paired opening drift')
    memory = SeatMemory(n)
    done = np.zeros(n, bool)
    for _ in range(1600):
        frame = delay.push(batch.packed)
        slots, tiles = np.zeros((2, 2*n), np.int32)
        memory.prepare()
        for actor,rows in _live_blocks(actors,owners,done):
            model = actor.model
            u = torch.from_numpy(frame.packed[rows].view(np.int32)).to(actor.device)
            ix = torch.as_tensor(rows,device=actor.device)
            out, state = memory.forward(model,u,ix)
            actions,cells = out.act.cpu().numpy(),out.tile.cpu().numpy()
            for j, row in enumerate(rows):
                if not (frame.packed[row,176] & 63):
                    states[row],_ = _splitmix64(states[row])
                    continue
                slots[row], tiles[row], states[row] = sample_logits(
                    frame.packed[row], actions[j], cells[j], temps[owners[row]], states[row], board=board)
                if slots[row]:
                    records[row%n]['plays'][row//n] += 1
            intent = torch.as_tensor(np.stack((slots[rows],tiles[rows]),-1),device=actor.device)
            memory.commit(model,u,ix,state,intent)
        active = ~done
        wire = np.stack((slots, tiles), -1).reshape(2, n, 2)
        stale = _step(env, batch, frame, wire, active, board=board, visible_age=visible_age)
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
    from .eval_suite import check_seeds
    check_seeds(seed, pairs)
    training = pool not in ('fixed', 'classic6')
    filters = dict(exclude7=training if exclude7 is None else exclude7,
                   exclude8=training if exclude8 is None else exclude8)
    rng = np.random.default_rng(seed)
    openings = [sample_pair(pool, rng, deck=deck, **filters) for _ in range(pairs)]
    cache, actors, temps, policies = {}, [], [], []
    for entry in entrants:
        name, _, path = entry.partition('@')
        if not path:
            raise ValueError('Entrants require an explicit TEMPERATURE@PATH.npz')
        path = Path(path).resolve()
        temps.append(temperatures(name))
        if path not in cache:
            cache[path] = policy(path, device)
        actors.append(cache[path])
        meta = actors[-1].manifest
        policies.append(dict(name=entry, temps=temps[-1], npz_sha256=meta['npz_sha256'],
                             architecture=meta['profile'], layout_sha256=meta.get('layout_sha256')))
    records = []
    from .publication import observation_from_manifest
    protocol = match_protocol(observation_from_manifest(a.manifest) for a in actors)
    protocol.update(packet_protocol(p['architecture'] for p in policies))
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
            play(env, block, actors, temps)
    return dict(policies=policies, seed=seed, pairs=pairs, pool=pool, device=device,
                opening_ticks=OPENING_TICKS, **registry.A1.versions,
                **protocol, stale_rejected=sum(r.get('stale_rejected', 0) for r in records),
                **filters, results=records, rejections=0, **summarize(records, len(actors)))


def save(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    lines = ['# CRRL evaluation', '',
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
    from .training.learner import random_state, restore_random
    before = random_state()
    try:
        return _anchor_matches(cfg, path, expected, update)
    finally:
        restore_random(before)


# Paired Elo uses a counter-based stream keyed to physical seats.
SAMPLER = 'splitmix64-physical-cdf-v2'
BLOCK = f'strict-joint-v1-{RECURRENT_BLOCK}'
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
    """Preserve WAIT mass. Mask illegal slots at -1e9."""
    if temp==1:
        return act
    opt = act[:,1:]
    scaled = (opt/temp).masked_fill(opt < -1e8, -1e9)
    shifted = scaled - scaled.logsumexp(1,keepdim=True) + opt.logsumexp(1,keepdim=True)
    return torch.cat((act[:,:1], shifted.masked_fill(opt < -1e8, -1e9)),1)


def sample_gpu(act, tiles, keys, temps, *, board=False):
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
    if greedy and board:
        maxima = cell == cell.amax(1, keepdim=True)
        rank = (uniform(state ^ TILE_STREAM) * maxima.sum(1)).long()
        tile = (maxima.cumsum(1) <= rank[:, None]).sum(1)
    else:
        tile = cell.argmax(1) if greedy else draw(cell/temps[2], uniform(state ^ TILE_STREAM))
    tile = torch.where((slot>0) & (slot<=4),tile,0)
    finite = act.isfinite().all(1) & cell.isfinite().all(1)
    return torch.stack((slot.masked_fill(~finite,-1),tile),1).int()


def load_model(entry, precision, device='cuda'):
    from .training.checkpoint import digest
    path = Path(entry['path'])
    meta = path.with_suffix('.json')
    if digest(meta) != entry['manifest']:
        raise ValueError('Policy manifest changed')
    doc = json.loads(meta.read_bytes())
    if doc['npz_sha256'] != entry['sha256']:
        raise ValueError('Policy digest changed')
    model = policy(path, device, mode=precision,expected_sha=entry['sha256']).model
    from dataclasses import asdict
    if digest(meta) != entry['manifest'] or asdict(model.observation)!=entry['observation']:
        raise ValueError('Policy or observation contract changed during load')
    if entry.get('architecture', doc['profile']) != doc['profile']:
        raise ValueError('Entry and policy architecture differ')
    if not registry.is_board(model):
        model._rollout_weights = registry.expand_frozen_weights(model)
    return model


class _RecurrentExecutor:
    """One static policy slot, never an owner of live episode state.

    Keep the reference forward's 48 rows and expanded weight strides. A
    contiguous re-packing of permuted conv kernels can change cuDNN dispatch.
    """
    @staticmethod
    def _parts(model):
        for key, raw in registry.parameter_map(model).items():
            yield key, False, raw
            expanded = getattr(model, '_rollout_weights', {}).get(key, raw)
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
        out, state = registry.step(self.model,self.u,self.prev)
        sampled = sample_gpu(out.act,out.tile,self.keys,self.temps,board=registry.is_board(self.model))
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
        for key,x in bank.items():
            dst = self.prev[key]
            if n < self.used:
                dst[n:self.used].zero_()
            torch.index_select(x,0,rows,out=dst[:n])
        self.used = n
        if registry.fits_graph(self.u, self.prev):
            self.graph.replay()
            actions, nxt = self.actions, self.next_state
        else:
            actions, nxt = self.forward()
        for key,x in bank.items():
            x.index_copy_(0,rows,nxt[key][:n])
        return actions[:n]


def recurrent_signature(model, precision, temps):
    return (model.cfg.name, model.observation, precision, tuple(temps),
            getattr(model.cfg, 'click_feedback', False), getattr(model.cfg, 'version', None))


class InferencePool:
    def __init__(self, entries, settings):
        self.entries = entries
        self.temps = temperatures(settings['temperature'])
        self.precision = settings['precision']
        self.cache, self.executors = {}, {}
        n = 2*settings['pool_envs']
        def host(*shape,dtype=torch.int32):
            return torch.empty(shape,dtype=dtype,pin_memory=True)
        self.u = host(n,3712)
        self.keys = host(n,3,dtype=torch.long)
        # Low-level callers can use the eager reference with Python hooks.
        # play_pooled explicitly selects the graphed path by default.
        self.graph_recurrent = settings.get('recurrent_cuda_graphs',False)
        self.streams, self.replicas = [], {}
        if self.graph_recurrent:
            count = settings.get('recurrent_streams', 1)
            if count > 1:
                self.streams = [torch.cuda.Stream() for _ in range(count)]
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
            if not self.graph_recurrent:
                self.cache[name] = model
            else:
                sig = recurrent_signature(model,self.precision,self.temps)
                flat = _RecurrentExecutor.flatten(model)
                if sig not in self.executors:
                    self.executors[sig] = _RecurrentExecutor(model,flat,self.temps)
                self.cache[name] = self.executors[sig],flat
        return self.cache[name]

    def _blocks(self, ids, counts):
        start = 0
        for name, count in zip(ids, counts):
            model = self._model(int(name))
            end = start + int(count)
            for first in range(start, end, RECURRENT_BLOCK):
                self.forwards += 1
                yield int(name), model, slice(first, min(end, first + RECURRENT_BLOCK))
            start = end

    def _replay(self, blocks, u, keys, allowed, memory, rows):
        def run(name, runner, flat, s):
            runner.select(name, flat)
            self.actions[s].copy_(runner.replay(u[s], keys[s], allowed[s], memory, rows[s]))
        if not self.streams:
            for name, (runner, flat), s in blocks:
                run(name, runner, flat, s)
            return

        # Each live seat occurs in exactly one block. Allocate state and capture
        # graphs on the parent before any worker can read the shared bank.
        lanes = [[] for _ in self.streams]
        for i, (name, (base, flat), s) in enumerate(blocks):
            lane = i % len(lanes)
            runner = base
            if lane:
                key = base, lane
                if key not in self.replicas:
                    self.replicas[key] = _RecurrentExecutor(deepcopy(base.model), flat, self.temps)
                runner = self.replicas[key]
            memory.for_model(runner.model)
            if runner.graph is None:
                runner._capture(u, keys)
            lanes[lane].append((name, runner, flat, s))
        parent = torch.cuda.current_stream()
        used = [(stream, tasks) for stream, tasks in zip(self.streams, lanes) if tasks]
        try:
            for stream, tasks in used:
                stream.wait_stream(parent)
                with torch.cuda.stream(stream):
                    for task in tasks:
                        run(*task)
        finally:
            for stream, _ in used:
                parent.wait_stream(stream)

    def act(self, batch, owners, keys, memory=None, *, cpu_seats=None):
        live = owners >= 0
        can_act = (batch.packed[:,176] & 63) != 0
        active = np.flatnonzero(live)
        if memory is None:
            raise ValueError('Stateful pooled evaluation needs bank-local SeatMemory')
        memory.prepare()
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
        key = upload(self.keys,keys.view(np.int64))
        if self.graph_recurrent:
            allowed = upload(self.can_act,can_act)
            self.row_ids[:n].numpy()[:] = rows
            row_ids = self.row_ids[:n].to('cuda',non_blocking=True)
            self._replay(self._blocks(ids, counts), u, key, allowed, memory, row_ids)
        else:
            for _, runner, s in self._blocks(ids, counts):
                ix = torch.as_tensor(rows[s],device=u.device)
                out,state = memory.forward(runner,u[s],ix)
                intent = self.actions[s].zero_()
                free = np.flatnonzero(can_act[rows[s]])
                if len(free):
                    selected = torch.as_tensor(free,device=u.device)
                    choice = sample_gpu(out.act[selected],out.tile[selected],key[s][selected],self.temps,
                                        board=registry.is_board(runner))
                    intent.index_copy_(0,selected,choice)
                memory.commit(runner,u[s],ix,state,intent.clamp_min(0))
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


def _bank(env, jobs, complete, board=False, *, visible_age=False, board_owners=None):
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
    delay = OpeningReaction()
    alternate = None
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
    batch = env.pack_v4(board=board, visible_age=visible_age)
    if batch.fault.any():
        raise RuntimeError('Initial observation fault')
    left = len(jobs)
    while left:
        public = batch.packed
        if board_owners is not None:
            # Both encodings describe the same pre-submit state. Route rows
            # before the shared delay so a staged game starts with blank memory.
            alternate = env.pack_v4(board=True, out=alternate)
            packed = alternate.packed
            if (alternate.fault.any() or not np.array_equal(public[:, 104:179], packed[:, 104:179])
                    or not np.array_equal(public[:, 1:5], packed[:, 1:5])):
                raise RuntimeError('Board and V4 disagree on public tick, hand or action mask')
            entity = (owners >= 0) & ~board_owners[owners]
            packed[entity] = public[entity]
            public = packed
        frame = delay.push(public)
        wire = (yield frame,owners,keys,memory).reshape(2,n,2)
        plays += wire[:,:,0] != 0
        keys[:,2] += 1
        live = owners[:n] >= 0
        stale = _step(env, batch, frame, wire, live, board=board, visible_age=visible_age)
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
    from .publication import observation_from_manifest
    from .training.checkpoint import digest
    from .models.primitives import COMPENSATED

    from .eval_suite import check_seeds
    check_seeds(cfg.eval_seed,cfg.eval_pairs)
    start = perf_counter()
    entries, policies, views = [], [], []
    for p in [Path(path)] + ([Path(cfg.eval_opponent)] if cfg.eval_opponent else []):
        meta = p.with_suffix('.json')
        doc = json.loads(meta.read_bytes())
        view = observation_from_manifest(doc)
        sha = digest(p)
        if sha != doc['npz_sha256'] or entries and sha != expected:
            raise ValueError('Evaluation policy changed during training')
        entries.append(dict(path=str(p), manifest=digest(meta), sha256=sha, architecture=doc['profile'],
                            observation=asdict(view)))
        views.append(view)
        policies.append(dict(name=f'{cfg.eval_temperature}@{p.name}', npz_sha256=sha,
                             architecture=doc['profile'], layout_sha256=doc.get('layout_sha256')))
    protocol = match_protocol(views)
    protocol.update(packet_protocol([cfg.profile, *(p['architecture'] for p in policies)]))
    board = 'actor_input' in protocol
    visible_age = any(registry.uses_visible_age(p['architecture']) for p in policies)
    filters = {key: cfg.pool not in ('fixed','classic6') if getattr(cfg,key) is None
               else getattr(cfg,key) for key in ('exclude7','exclude8')}
    rng = np.random.default_rng(cfg.eval_seed)
    openings = [sample_pair(cfg.pool, rng, deck=cfg.deck, **filters) for _ in range(cfg.eval_pairs)]
    size = min(96, 2*len(openings))
    pool = InferencePool(entries, dict(precision=COMPENSATED, temperature=cfg.eval_temperature,
                                     pool_envs=size, recurrent_cuda_graphs=True))

    def match(bot):
        begin = perf_counter()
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
                bank = _bank(env, block, complete, board, visible_age=visible_age)
                lane = heuristic_bot.DelayedLane(2*n) if bot else None
                lane_delay = OpeningReaction() if bot and (board or visible_age) else None
                public = None
                state = next(bank)
                while state is not None:
                    frame,owners,keys,memory = state
                    if bot:
                        bot_words = frame.packed
                        if lane_delay is not None:
                            # The heuristic reads V4 entities. Query the same
                            # pre-submit state and give it the same 5-tick delay.
                            public = env.pack_v4(out=public)
                            if public.fault.any():
                                raise RuntimeError('Heuristic observation fault')
                            bot_words = lane_delay.push(public.packed).packed
                        rows = np.flatnonzero(owners == 1)
                        # Reset the bot on the blank decision, before the first real observation.
                        fresh = rows[keys[rows, 2] == 0]
                        if fresh.size:
                            lane.reset(fresh)
                        def respond(wire):
                            wire[rows] = lane.step(bot_words[rows],rows)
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
                    opening_ticks=OPENING_TICKS, **registry.A1.versions,
                    results=records, stale_rejected=sum(g['stale_rejected'] for g in records),
                    rejections=0, **summary_counts(records))

    with torch.cuda.stream(torch.cuda.Stream()):
        row = match(not cfg.eval_opponent)
        if cfg.eval_opponent and cfg.eval_heuristic:
            row['heuristic'] = match(True)
    row.update(total_seconds=perf_counter()-start,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    return row


def _series(env, queue, complete, board, visible_age=False, board_owners=None):
    # Only this bank drains at a cohort boundary. Its peer can keep stepping.
    for chunk in queue:
        yield from _bank(env,chunk,complete,board,visible_age=visible_age,board_owners=board_owners)


@torch.inference_mode()
def play_pooled(entries, jobs, settings, complete, stopping=None):
    """Coalesce small GPU-bound cohorts. Overlap two banks for longer queues."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from .env.schema import Observation
    views = [Observation(**e['observation']) for e in entries]
    protocol = match_protocol(views)
    if not jobs:
        return
    def architecture(entry):
        if 'architecture' in entry:
            return entry['architecture']
        return json.loads(Path(entry['path']).with_suffix('.json').read_bytes())['profile']
    profiles = [architecture(e) for e in entries]
    layout = packet_protocol(profiles, seatwise_views=settings.get('seatwise_views', False))
    mixed = layout.get('actor_input') == SEATWISE_INPUT
    board = bool(layout) and not mixed
    board_owners = np.array([registry.is_board(p) for p in profiles]) if mixed else None
    visible_age = any(map(registry.uses_visible_age, profiles))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        try:
            width = min(settings['pool_envs'],len(jobs))
            workers = settings['workers']
            chunks = sorted(_clusters(jobs),key=len,reverse=True)
            # When the entire cohort fits, splitting a policy over two banks
            # almost doubles its padded forwards late in the match. The fixed
            # graph shapes and RNG tied to physical seats remain unchanged.
            compact = len(chunks)==1 and len(jobs)<=width
            nb = 1 if compact else min(2,width,workers)
            queues = [[] for _ in range(nb)]
            if nb==2 and len(chunks)==1:
                cut = len(jobs)//2
                chunks = [chunks[0][:cut],chunks[0][cut:]]
            for chunk in chunks:
                min(queues,key=lambda q:sum(map(len,q))).append(chunk)
            sizes = [min(max(map(len,q)),(width+i)//nb) for i,q in enumerate(queues)]
            # A short peer may leave spare rows. Give them to the larger
            # bank before staging any jobs behind its first wave.
            for i,q in enumerate(queues):
                sizes[i] += min(width-sum(sizes),max(map(len,q))-sizes[i])
            # Bound graph replicas for ladders with many different networks.
            layouts = {(p, e.get('layout_sha256')) for p, e in zip(profiles, entries)}
            budget = settings.get('recurrent_streams', MAX_REPLAY_STREAMS)
            streams = max(1, min(budget, 2*max(sizes)//RECURRENT_BLOCK,
                                 2*MAX_REPLAY_STREAMS//len(layouts)))
            pool = InferencePool(entries, {'recurrent_cuda_graphs':True, **settings, 'recurrent_streams':streams})
            with ExitStack() as stack:
                pending = deque()
                for i,(q,n) in enumerate(zip(queues,sizes)):
                    env = stack.enter_context(vector(n,workers=min(n,(workers+i)//nb),
                        seed=settings['seed'],command_delay_ticks=protocol['command_delay_ticks']))
                    bank = _series(env,q,complete,board,visible_age,board_owners)
                    pending.append((bank,None))
                if nb == 1:
                    state = next(bank)
                    while state is not None and not stopping:
                        state = _advance(bank, pool.act(*state))
                    if stopping:
                        return
                else:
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
        return dict(model_loads=pool.loads,recurrent_streams=len(pool.streams) or 1,
                    seat_decisions=pool.seats,active_seats=pool.active,
                    gpu_forwards=pool.forwards,mean_active_batch=pool.active/max(1,pool.forwards),
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
