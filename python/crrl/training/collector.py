"""Synchronous policy snapshots with two interleaved asynchronous native banks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from ..env.decks import sample_pair
from ..env.engine import CrSimVecEnvV2, Engine, OpeningReaction
from ..env.schema import Observation
from ..env.reaction import legal_intents, stale_rejections
from ..models.critic import DualLaneCritic
from ..models import registry
from ..models.registry import gather_rows, reset_rows
from .rng import action_keys, first_sides, sample
from .rollout import RolloutBatch, RolloutBuffer, RolloutConfig
from .auxiliary import BELIEFS, BeliefDelay
from .graphs import frozen_groups
from . import live


@dataclass(frozen=True)
class Opening:
    pair: int
    leg: int
    seed: int
    swap: bool
    decks: tuple
    oid: int


class _Bank:
    def __init__(self, collector, index, env, saved=None):
        self.owner, self.index, self.env = collector, index, env
        self.clock = collector.clocks[index]
        if collector.league is None:
            self.fifo = [deque() for _ in range(env.num_envs)]
            self.active = [self._install(i) for i in range(env.num_envs)]
            env.reset()
            self.staged = [self._install(i) for i in range(env.num_envs)]
        else:
            if saved is None:
                collector.league.start(index, env)
            self.active = collector.league.active[index]
            self.staged = collector.league.next[index]
        self.reaction = OpeningReaction()
        tasks = collector.cfg.enabled_aux & BELIEFS
        self.belief = BeliefDelay(collector.l, tasks) if tasks else None
        self.eligible = self.public = self.prepared = None
        self.public_ready = False
        self.pending = self.spare = None
        self.commands = deque()
        self.decision = np.zeros((4, collector.e), np.int32)
        self.sides = None
        self._columns()
        self.learner_state = registry.initial_state(collector.actor, 4*collector.l, collector.device)
        self.frozen_state = ({} if collector.cfg.pfsp_adaptive else
                             registry.initial_state(collector.actor, 4*(collector.e-collector.sp), collector.device))
        self.reset_before = torch.ones(4*collector.l, device=collector.device, dtype=torch.bool)
        if saved is None:
            self.current = env.pack_v4(**self.options())
        else:
            self.current = live.rebuild(self, saved)
            self._reset_states(self.decision.ravel() == 0)

    def _reset_states(self, done):
        c = self.owner
        mask = torch.from_numpy(done).to(c.device).view(4, c.e)
        self.reset_before = torch.cat((mask, mask[:, :c.sp]), 1).flatten()
        if done.any():
            self.learner_state = reset_rows(self.learner_state, self.reset_before)
            self.frozen_state = reset_rows(self.frozen_state, mask[:, c.sp:].flatten())

    def _install(self, i):
        c = self.owner
        if not self.fifo[i]:
            chip, j = divmod(i, c.e)
            sp = j < c.sp
            pair = c.next_pair
            c.next_pair += 1
            oid = -1 if sp else c.pick_opponent(self.index, chip, j//2, pair)
            decks = sample_pair(c.cfg.pool, c.rng, deck=c.cfg.deck,
                                exclude7=c.cfg.exclude7, exclude8=c.cfg.exclude8)
            seq = np.random.SeedSequence([c.cfg.seed, self.index, chip, j//2, pair, 0x53454544])
            seed = int(seq.generate_state(1, dtype=np.uint64)[0]) or 1
            for leg in (0, 1):
                swap = bool(leg and sp)
                self.fifo[(i & ~1)+leg].append(
                    Opening(pair, leg, seed, swap, decks[::-1] if swap else decks, oid))
        s = self.fifo[i].popleft()
        self.env.set_env_decks(i, *s.decks)
        self.env.set_env_next_seed(i, s.seed, swap_player_words=s.swap)
        return s

    def _columns(self):
        e = self.owner.e
        if self.owner.league is None:
            sides = first_sides(e, self.owner.sp)
        else:
            sides = np.fromiter((x.p for x in self.active), dtype=np.uint8)
        if not np.array_equal(sides, self.sides):
            self.sides = sides
            indices = np.arange(8*e).reshape(4, 2, e).transpose(0, 2, 1).reshape(-1, 2)
            self.physical = np.where(sides[:, None], indices[:, ::-1], indices).ravel()
            self.flip = torch.from_numpy(sides.reshape(4, 1, e, 1).astype(bool)).to(self.owner.device)
        self.episodes = np.array([x.episode_id if self.owner.league else 2*x.pair+x.leg for x in self.active], np.int64).reshape(4, -1)
        self.ids = np.array([x.oid for x in self.active], np.int64).reshape(4, -1)
        self.groups = {}
        if self.owner.cfg.pfsp_adaptive:
            ids = np.concatenate((np.full_like(self.ids, -1), self.ids), axis=1).ravel()
            self.learner_rows = torch.from_numpy(np.flatnonzero(ids == -1)).to(self.owner.device)
        else:
            ids = self.ids[:, self.owner.sp:].ravel()
        # The same frozen snapshot is evaluated once for all its physical rows.
        for oid in np.unique(ids[ids >= 0]):
            self.groups[int(oid)] = torch.from_numpy(np.flatnonzero(ids == oid)).to(self.owner.device)

    def options(self):
        return dict(layout=2, n_chip=4, first_side=self.sides, include_privileged=True)

    def pack_public(self):
        return self.env.pack_v4(layout=2, n_chip=4, first_side=self.sides,
                                board=self.owner.board, visible_age=self.owner.visible_age, out=self.public)

    def _prepare(self):
        # Do not touch Reaction, terminal metadata or league state here.
        # The submitting thread has already fenced its current packet.
        current = self.env.wait_step_v4()
        return current, self.pack_public()

    def drain(self, buffer):
        if self.pending is None:
            return
        if self.prepared is None:
            new = self.env.wait_step_v4()
        else:
            new, self.public = self.prepared.result()
            self.public_ready, self.prepared = True, None
        t, self.pending = self.pending, None
        m, host = new.meta, buffer.host
        p = self.sides.astype(bool)
        acc = new.accepted
        host['accepted'][:, t] = np.where(p[:, None], acc[:, ::-1], acc).reshape(4, -1, 2)
        missing = (self.current.packed[:, 0] == 0).reshape(4, 2, -1).any(1).ravel()
        root = self.current.fault | (missing.astype(np.uint8) << 2)
        host['faults'][:, t] = (new.fault | (root & 6)).reshape(4, -1)
        stale = stale_rejections(self.eligible, acc, host['faults'][:, t].ravel())
        host['stale_rejected'][:, t] = np.where(p[:, None], stale[:, ::-1], stale).reshape(4, -1, 2)
        # League and health track valid transitions. Preserve the raw native
        # accepted bits separately for audit, PPO always keeps the sampled act.
        acc = acc | stale
        done = m['done'].astype(bool)
        self._reset_states(done)
        sign = np.where(p, -1., 1.)
        host['dones'][:, t] = done.reshape(4, -1)
        if self.belief is not None:
            self.belief.reset(host['dones'][:,t] | (host['faults'][:,t]!=0))
        host['rewards'][:, t] = (sign*np.where(done, m['winner'], 0)).reshape(4, -1)
        clean = (host['faults'][:, t].ravel() == 0) & (acc == 1).all(1)
        blue, red = m['blue_wasted_elixir'], m['red_wasted_elixir']
        # Self-play contributes both seats, PFSP only the learner's physical seat.
        sp = self.ids.ravel() == -1
        # Native metadata is already in elixir units, not raw 1/10000 units.
        for wasted, learner in ((blue, sp | ~p), (red, sp | p)):
            mask = clean & learner
            self.owner.leaks += np.count_nonzero(mask & (wasted > 0))
            self.owner.wasted_elixir += wasted.sum(where=mask, dtype=np.float64)
        if np.any((new.packed[:, 177].reshape(4, 2, -1) != m['next_tick'].reshape(4, 1, -1))
                  & (new.fault.reshape(4, 1, -1) == 0)):
            raise RuntimeError('Native step clock mismatch')
        self.spare, self.current = self.current, new
        self.clock += 1
        self.decision += 1
        if self.owner.league is not None:
            league = self.owner.league
            league.advance(self.index, self.env, done, m['winner'], host['faults'][:, t].ravel(), acc)
            self.active = league.active[self.index]
            if done.any():
                self.decision.ravel()[done] = 0
                self._columns()
                # Auto-reset packed the next opening using the outgoing game's seats.
                changed = np.flatnonzero(self.sides != p)
                if changed.size:
                    first, second = self.physical.reshape(-1, 2)[changed].T
                    for packet in (new, self.public if self.public_ready else None):
                        if packet is not None:
                            x = packet.packed
                            x[first], x[second] = x[second], x[first]
        elif done.any():
            for i in np.flatnonzero(done):
                self.active[i] = self.staged[i]
                self.staged[i] = self._install(int(i))
            self.decision.ravel()[done] = 0
            self._columns()


def _cache_expanded(model):
    """Only private, immutable snapshots may reuse expanded Z2 weights."""
    if not registry.is_board(model):
        model._rollout_weights = registry.expand_frozen_weights(model)


class Collector:
    def __init__(self, actor, critic, cfg=RolloutConfig(), *, opponents=None, selector=None,
                 league=None, clocks=(0, 0), banks=None):
        if banks is not None and (league is None or len(banks) != 2):
            raise ValueError('Expected both live training banks')
        self.league, self.clocks = league, clocks
        self.actor, self.critic, self.cfg = actor, critic, cfg
        self.board = registry.is_board(actor)
        self.indexed_graph = not self.board or registry.profile_name(actor) in ('board_memento', 'entity_memento')
        self.visible_age = registry.uses_visible_age(actor)
        self.device = next(actor.parameters()).device
        if self.device.type != 'cuda' or next(critic.parameters()).device != self.device:
            raise ValueError('Actor and Critic must reside on the same CUDA device')
        if actor.observation != Observation():
            raise ValueError('Actor and rollout observation contract differ')
        for opponent in (opponents or {}).values():
            if opponent.observation != actor.observation or registry.layout_digest(opponent) != registry.layout_digest(actor):
                raise ValueError('Frozen policies need the same layout and protocol as the learner')
        self.e, self.l = cfg.envs_per_chip, cfg.learners
        self.sp = self.l-self.e
        if cfg.pfsp_adaptive != bool(league is not None and league.adaptive):
            raise ValueError('League and rollout disagree on adaptive history')
        if league is not None and league.self_play != cfg.self_play:
            raise ValueError('League and rollout disagree on self-play rows')
        self.rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 0x4352]))
        self.next_pair = 1
        # Frozen IDs are immutable. Snapshot on registration, cache only active weights on GPU.
        self.sources = {} if league is not None else {k: deepcopy(v).eval().requires_grad_(False).cpu()
                        for k, v in (opponents if opponents is not None else {0: actor}).items()}
        if league is None and (not self.sources or min(self.sources) < 0):
            raise ValueError('Expected nonnegative frozen model IDs')
        self.selector = selector
        self.cache = {}
        self._stack, self.banks = ExitStack(), []
        self._poisoned = False
        try:
            tables = self._stack.enter_context(Engine())
            for i in range(2):
                env = self._stack.enter_context(CrSimVecEnvV2(
                    4*self.e, tables_handle=tables, seed=cfg.seed+i, num_threads=cfg.workers,
                    decision_ticks=5, command_delay_ticks=cfg.command_delay_ticks, auto_reset=False,
                    include_privileged=True))
                self.banks.append(_Bank(self, i, env, None if banks is None else banks[i]))
            # Registered last, so the executor drains before the banks close.
            self.packer = self._stack.enter_context(ThreadPoolExecutor(1)) if cfg.prepack else None
            self.frozen_graph = self.learner_graph = None
            graph_policy = cfg.cuda_graphs and (self.board or registry.profile_name(actor) == 'memento_v2')
            if cfg.frozen_graph_rows or graph_policy:
                from .graphs import FrozenGraph
                if cfg.frozen_graph_rows:
                    parallel = league is not None and league.sampler is not None and cfg.frozen_graph_budget_rows
                    self.frozen_graph = FrozenGraph(cfg.frozen_graph_rows, cfg.frozen_graph_budget_rows,
                                                    workers=8 if parallel else 1)
                if graph_policy:
                    rows = 4 * self.l
                    self.learner_graph = FrozenGraph(rows, rows if cfg.pfsp_adaptive and self.indexed_graph else 0)
        except BaseException:
            self.close()
            raise

    def pick_opponent(self, bank, chip, j, pair):
        ids = tuple(self.sources)
        oid = (self.selector(bank, chip, j, pair) if self.selector else ids[(bank+chip+j) % len(ids)])
        if oid not in self.sources:
            raise ValueError(f'Unknown frozen opponent {oid}')
        return oid

    def _policy(self, policy, bank, u):
        active = {oid for b in self.banks for oid in b.groups}
        for oid in self.cache.keys()-active:
            del self.cache[oid]
        adaptive = self.l == u.size(1)
        if adaptive:
            # One state per seat. BPTT retains the input across all replays.
            frozen_u, frozen_prev = u.flatten(0, 1), bank.learner_state
            frozen_next = {k: torch.empty_like(x) for k, x in frozen_prev.items()}
        else:
            frozen_prev = frozen_next = bank.frozen_state
            frozen_u = u[:, self.l:].flatten(0, 1)
        act = u.new_empty((len(frozen_u), 7), dtype=torch.float32)
        tile = u.new_empty((len(frozen_u), 4, 576), dtype=torch.float32)
        for oid, rows in bank.groups.items():
            self.frozen_inference_rows += rows.numel()
            self.frozen_inference_calls += 1
            if oid not in self.cache:
                if self.league is None:
                    frozen = deepcopy(self.sources[oid]).to(self.device)
                else:
                    # League snapshots contain only published parameters.
                    options = (dict(click_feedback=policy.cfg.click_feedback, version=policy.cfg.version)
                               if registry.is_board(policy) else {})
                    frozen = registry.build(registry.profile_name(policy), mode=policy.mode, enabled_aux=(),
                                            **options)
                    weights = self.league.weights(oid)
                    registry.load_parameters(frozen, weights)
                    frozen = frozen.to(self.device).eval().requires_grad_(False)
                _cache_expanded(frozen)
                self.cache[oid] = frozen

        fits = registry.fits_graph(frozen_u, frozen_prev) if adaptive else None

        def infer(oid, rows):
            model = self.cache[oid]
            if self.frozen_graph is not None:
                out, sub = self.frozen_graph.step(model, frozen_u, frozen_prev, rows, fits=fits)
            else:
                out, sub = registry.step(model, frozen_u[rows], gather_rows(frozen_prev, rows))
            # Frozen rows are disjoint and exclusively owned by this bank.
            for key, state in frozen_next.items():
                state.index_copy_(0, rows, sub[key])
            act.index_copy_(0, rows, out.act)
            tile.index_copy_(0, rows, out.tile)

        with frozen_groups(self.frozen_graph, bank.groups, infer, self.device):
            learner_u = u[:, :self.l].flatten(0, 1)
            prev = bank.learner_state
            if adaptive and (not self.indexed_graph or self.learner_graph is None):
                learner_u = learner_u[bank.learner_rows]
                prev = gather_rows(prev, bank.learner_rows)
            if self.learner_graph is None:
                alive, nxt = registry.step(policy, learner_u, prev)
            else:
                indices = bank.learner_rows if adaptive and self.indexed_graph else None
                alive, nxt = self.learner_graph.step(policy, learner_u, prev, indices, fits=fits)

        if adaptive:
            for key, state in frozen_next.items():
                state.index_copy_(0, bank.learner_rows, nxt[key])
            bank.learner_state = frozen_next
            act.index_copy_(0, bank.learner_rows, alive.act)
            tile.index_copy_(0, bank.learner_rows, alive.tile)
            return act, tile
        bank.learner_state = nxt if self.learner_graph is None else {k: v.clone() for k, v in nxt.items()}

        def merge(live, other):
            return torch.cat((live.unflatten(0, (4, -1)), other.unflatten(0, (4, -1))), 1).flatten(0, 1)
        return merge(alive.act, act), merge(alive.tile, tile)

    def _upload(self, words):
        return torch.from_numpy(words.view(np.int32)).to(self.device, non_blocking=True)

    def _act(self, policy, bank, buffer, t):
        batch, e, l = bank.current, self.e, self.l
        host = buffer.host
        host['episode_id'][:, t] = bank.episodes
        host['decision_index'][:, t] = bank.decision
        host['pair_id'][:, t] = bank.episodes//2
        host['opponent_slots'][:, t] = bank.ids
        host['first_side'][:, t] = bank.sides.reshape(4, e)
        if bank.belief is not None:
            bank.belief.push(batch.packed,buffer.obs_belief[:,t].numpy())
        keys = action_keys(self.cfg.seed, bank.index, bank.episodes, bank.decision, sides=bank.sides)
        buffer.critic_packed[:, t].copy_(self._upload(batch.packed).view(4, 2*e, -1))
        # Strict selection must run in the engine before entity truncation.
        if not bank.public_ready:
            bank.public = bank.pack_public()
        bank.public_ready = False
        if bank.public.fault.any():
            raise RuntimeError('Strict observation fault')
        words = bank.reaction.push(bank.public.packed).packed
        u = self._upload(words).view(4, 2*e, -1)
        buffer.packed[:, t].copy_(u)
        buffer.sequences.save(t, bank.learner_state, bank.reset_before)
        act, tile = self._policy(policy, bank, u)
        actions, lp = sample(act, tile, self._upload(keys).reshape(-1, 3, 2))
        self._check_finite(act, tile, lp)
        logical = actions.view(4, 2, e, 2)
        # Memory receives sampled intents only, never their acceptance bits.
        bank.learner_state = registry.record_action(bank.learner_state, u[:, :l].flatten(0, 1),
                                                    logical.flatten(1, 2)[:, :l].flatten(0, 1))
        if bank.frozen_state:
            bank.frozen_state = registry.record_action(bank.frozen_state, u[:, l:].flatten(0, 1),
                                                       logical.flatten(1, 2)[:, l:].flatten(0, 1))
        buffer.both_actions[:, t].copy_(logical.flatten(1, 2))
        buffer.old_logp[:, t].copy_(lp.view(4, 2*e, 2)[:, :l])
        # This is the only per-step device-to-host transfer. It fences input reuse.
        wire = torch.where(bank.flip, logical.flip(1), logical).reshape(-1, 2).cpu().numpy()
        wire = wire.reshape(4, 2, e, 2).transpose(1, 3, 0, 2).copy().reshape(4, -1)
        # Reorder only the eligibility bits, with exactly the wire permutation.
        bank.eligible = legal_intents(words, wire[::2].T.ravel(), wire[1::2].T.ravel(),
                                      rows=bank.physical).reshape(-1, 2)
        bank.env.step_async_v4(*wire, **bank.options(), out=bank.spare)
        if self.league is not None:
            bank.commands.append(wire)
        bank.pending = t
        if self.packer is not None:
            bank.prepared = self.packer.submit(bank._prepare)

    def _check_finite(self, *arrays):
        for x in arrays:
            self.bad += (~torch.isfinite(x)).sum()

    def _values(self, critic, words, v):
        for t in range(words.size(1)):
            pairs = words[:, t].reshape(4, 2, self.e, -1).transpose(1, 2).reshape(-1, 2, 3712)
            values = []
            for part in pairs.split(self.cfg.value_micro or len(pairs)):
                out = critic(part)
                self._check_finite(out.value_main_51, out.win_loss)
                values.append(out.value)
            v[:, t].copy_(torch.cat(values).view(4, -1))
        self._check_finite(v)

    @torch.no_grad()
    def collect(self) -> RolloutBatch:
        if self._poisoned:
            raise RuntimeError('Closed or interrupted collector')
        self._poisoned = True
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        policy, critic = (deepcopy(m).eval().requires_grad_(False) for m in (self.actor, self.critic))
        _cache_expanded(policy)
        buf = RolloutBuffer(self.cfg, self.device)
        if self.frozen_graph is not None:
            self.frozen_graph.begin_rollout()
        if self.learner_graph is not None:
            self.learner_graph.begin_rollout()
        self.leaks = 0
        self.wasted_elixir = 0.
        self.frozen_inference_rows = self.frozen_inference_calls = 0
        self.bad = torch.zeros((), dtype=torch.long, device=self.device)
        for t in range(self.cfg.ticks):
            bank = self.banks[t % 2]
            bank.drain(buf)
            self._act(policy, bank, buf, t)
        for bank in self.banks:
            bank.drain(buf)
            keep = int(bank.decision.max())
            while len(bank.commands) > keep:
                bank.commands.popleft()
            buf.tail_packed[:, bank.index].copy_(self._upload(bank.current.packed).reshape(4, 2*self.e, -1))
        batch = buf.finish(click_feedback=getattr(policy.cfg, 'click_feedback', False))
        torch.cuda.synchronize(self.device)
        actor_end = perf_counter()
        self._values(critic, batch.critic_packed, batch.v)
        self._values(critic, batch.tail_packed, batch.tail_v)
        self._check_finite(batch.rewards, batch.old_logp)
        batch.check_links()
        nonfinite = self.bad.item()
        if nonfinite:
            raise FloatingPointError(f'{nonfinite} nonfinite logits, logps, rewards or values')
        counts = dict(faults=int(batch.faults.count_nonzero()), refused=int((~batch.accepted & ~batch.stale_rejected).sum()),
                      stale_rejected=int(batch.stale_rejected.sum()),
                      done=int(batch.dones.sum()), nonfinite=nonfinite, free=int(batch.free.sum()))
        elapsed, inference = perf_counter()-start, actor_end-start
        n = batch.both_actions.numel()//2
        learner = n - self.frozen_inference_rows
        self.metrics = dict(pool=self.cfg.pool, gpu=torch.cuda.get_device_name(self.device),
                            envs=8*self.e, rollout_steps_per_env=self.cfg.ticks//2,
                            learners=learner, frozen=n-learner,
                            seconds=elapsed, collection_seconds=inference,
                            all_player_decisions_per_second=n/elapsed,
                            learner_decisions_per_second=learner/elapsed,
                            collection_player_decisions_per_second=n/inference,
                            collection_learner_decisions_per_second=learner/inference,
                            action_d2h_bytes=n*8,
                            peak_gib=torch.cuda.max_memory_allocated(self.device)/2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved(self.device)/2**30,
                            frozen_inference_rows=self.frozen_inference_rows,
                            frozen_inference_calls=self.frozen_inference_calls,
                            wasted_elixir=float(self.wasted_elixir), leak_seats=self.leaks,
                            leak_rate=self.leaks/max(1, int(batch.learner_valid.sum())), **counts)
        if self.frozen_graph is not None:
            g = self.frozen_graph
            self.metrics.update(frozen_graph_calls=g.hits, frozen_eager_calls=g.misses,
                                frozen_graph_shapes=len(g.graphs), frozen_graph_cached_rows=sum(g.graphs))
        if self.cfg.pfsp_adaptive:
            self.metrics['history_fraction'] = 2*self.frozen_inference_rows/n
            self.metrics['history_learner_fraction'] = self.frozen_inference_rows/learner
        self.metrics['state_reset_rows'] = int(batch.sequences.reset_before[:, :2].sum())
        self._poisoned = False
        return batch

    def clock_state(self):
        from .rng import RNG_VERSION
        if self._poisoned or any(b.pending is not None for b in self.banks):
            raise RuntimeError("Collector is not drained")
        return dict(seed=self.cfg.seed, clocks=[b.clock for b in self.banks], rng_version=RNG_VERSION)

    def state_dict(self):
        state = self.clock_state()
        if self.league is not None:
            state['banks'] = [live.snapshot(b) for b in self.banks]
        return state

    def close(self):
        self._poisoned = True
        self._stack.close()
        self.cache.clear()
        self.frozen_graph = self.learner_graph = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def benchmark(**kwargs):
    cfg = RolloutConfig(**kwargs)
    actor = registry.build('rs_3m_gru', seed=cfg.seed).cuda()
    critic = DualLaneCritic(seed=cfg.seed).cuda()
    with Collector(actor, critic, cfg) as c:
        c.collect()
        if any(c.metrics[k] for k in ('faults', 'refused', 'nonfinite')):
            raise RuntimeError(c.metrics)
        return c.metrics
