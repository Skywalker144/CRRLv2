"""Synchronous policy snapshots with two interleaved asynchronous native banks."""
from collections import Counter, deque
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from sim.crsim_vecenv_v2 import CrSimVecEnvV2
from ..env.decks import sample_pair
from ..env.engine import Engine
from ..env.schema import check_oracles, match_protocol
from ..env.reaction import Reaction, legal_intents, stale_rejections
from ..models.apex import ApexActor
from ..models.critic import DualLaneCritic
from ..models.primitives import expand
from .rng import action_keys, drop_bits, first_sides, sample, sharpen
from .rollout import RolloutBatch, RolloutBuffer, RolloutConfig


def expand_h2(packed, cards):
    """Stable chip-local prefix ranks, one extra zero card for absent hands."""
    chips, rows = packed.shape[:2]
    hands = (packed[..., 176, None] >> torch.arange(4, device=packed.device)) & 1
    hands = hands.reshape(chips, -1)
    ranks = hands.cumsum(1)-1
    padded = torch.cat((cards, torch.zeros_like(cards[:, :1])), 1)
    indices = torch.where(hands.bool(), ranks, cards.size(1))
    indices += torch.arange(chips, device=packed.device)[:, None]*padded.size(1)
    return padded.flatten(0, 1).index_select(0, indices.flatten()).view(chips, rows, 4, 576, 4)


@dataclass(frozen=True)
class Opening:
    pair: int
    leg: int
    seed: int
    swap: bool
    decks: tuple
    oid: int


class _Bank:
    def __init__(self, collector, index, env):
        self.owner, self.index, self.env = collector, index, env
        self.clock = collector.clocks[index]
        if collector.league is None:
            self.fifo = [deque() for _ in range(env.num_envs)]
            self.active = [self._install(i) for i in range(env.num_envs)]
            env.reset()
            self.staged = [self._install(i) for i in range(env.num_envs)]
        else:
            collector.league.start(index, env)
            self.active = collector.league.active[index]
            self.staged = collector.league.next[index]
        self.reaction = Reaction() if collector.cfg.reaction_delay_ticks else None
        self.eligible = self.public = None
        self.current = env.pack_v4(**self.options())
        self.pending = self.spare = None
        self.decision = np.zeros((4, collector.e), np.int32)
        self._columns()

    def _install(self, i):
        c = self.owner
        if not self.fifo[i]:
            chip, j = divmod(i, c.e)
            sp = j < c.e//2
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
        self.episodes = np.array([x.episode_id if self.owner.league else 2*x.pair+x.leg for x in self.active], np.int64).reshape(4, -1)
        self.ids = np.array([x.oid for x in self.active], np.int64).reshape(4, -1)
        self.groups = {}
        ids = self.ids[:, self.owner.e//2:].ravel()
        sharp = np.array([getattr(x, 'sharp', False) for x in self.active]).reshape(4, -1)
        sharp = sharp[:, self.owner.e//2:].ravel()
        for oid in np.unique(ids):
            for flag in np.unique(sharp[ids == oid]):
                rows = np.flatnonzero((ids == oid) & (sharp == flag))
                self.groups[int(oid), bool(flag)] = torch.from_numpy(rows).to(self.owner.device)

    def options(self, offset=0, mode=None):
        c = self.owner
        drop = drop_bits(c.cfg.seed, self.index, c.e, self.clock+offset,
                         0. if c.cfg.evaluation else c.cfg.drop_rate)
        return dict(layout=2, n_chip=4, oracle_mode=c.cfg.oracle_mode if mode is None else mode,
                    first_side=c.sides, drop=drop, include_privileged=True)

    def drain(self, buffer):
        if self.pending is None:
            return
        new = self.env.wait_step_v4()
        t, self.pending = self.pending, None
        m, host = new.meta, buffer.host
        p = self.owner.sides.astype(bool)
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
        sign = np.where(p, -1., 1.)
        host['dones'][:, t] = done.reshape(4, -1)
        host['rewards'][:, t] = (sign*np.where(done, m['winner'], 0)).reshape(4, -1)
        hp = m['curr_towers_hp'].astype(float)-m['prev_towers_hp']
        crowns = m['curr_crowns'].astype(float)-m['prev_crowns']
        delta = hp[:, :3].sum(1)-hp[:, 3:].sum(1)
        wasted = m['red_wasted_elixir'].astype(float)-m['blue_wasted_elixir']
        clean = (host['faults'][:, t].ravel() == 0) & (acc == 1).all(1)
        blue, red = m['blue_wasted_elixir'], m['red_wasted_elixir']
        # Self-play contributes both seats, PFSP only the learner's physical seat.
        sp = np.arange(len(p)) % self.owner.e < self.owner.e//2
        self.owner.leaks += (np.count_nonzero(clean & ~p & (blue > 0)) +
                             np.count_nonzero(clean & (sp | p) & (red > 0)))
        short = .65*np.clip(delta/1500., -1., 1.)+.25*(crowns[:, 0]-crowns[:, 1])+.008*wasted
        host['short_rewards'][:, t] = (sign*short).reshape(4, -1)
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
        elif done.any():
            for i in np.flatnonzero(done):
                self.active[i] = self.staged[i]
                self.staged[i] = self._install(int(i))
            self.decision.ravel()[done] = 0
            self._columns()


def _cache_expanded(model):
    """Only private, immutable snapshots may reuse expanded Z2 weights."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Expected a frozen policy snapshot')
    model._rollout_weights = {k: expand(k, v) for k, v in model.p.items()}


class Collector:
    def __init__(self, actor, critic, cfg=RolloutConfig(), *, opponents=None, selector=None, temperatures=None,
                 league=None, clocks=(0, 0)):
        self.league, self.clocks = league, clocks
        self.actor, self.critic, self.cfg = actor, critic, cfg
        self.device = next(actor.parameters()).device
        if self.device.type != 'cuda' or next(critic.parameters()).device != self.device:
            raise ValueError('Actor and Critic must reside on the same CUDA device')
        if (actor.observation.use_oracle != bool(cfg.oracle_mode) or
                actor.observation.command_delay_ticks != cfg.command_delay_ticks or
                actor.observation.reaction_delay_ticks != cfg.reaction_delay_ticks or
                actor.observation.strict_human_obs != cfg.strict_human_obs):
            raise ValueError('Actor and rollout observation contract differ')
        if opponents:
            match_protocol([actor.observation, *(m.observation for m in opponents.values())])
        self.e, self.l = cfg.envs_per_chip, cfg.learners
        self.sides = first_sides(self.e)
        indices = np.arange(8*self.e).reshape(4, 2, self.e).transpose(0, 2, 1).reshape(-1, 2)
        self.physical = np.where(self.sides[:, None], indices[:, ::-1], indices).ravel()
        self.flip = torch.from_numpy(self.sides.reshape(4, 1, self.e, 1).astype(bool)).to(self.device)
        self.rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 0x4352]))
        self.next_pair = 1
        # Frozen IDs are immutable. Snapshot on registration, cache only active weights on GPU.
        self.sources = {} if league is not None else {k: deepcopy(v).eval().requires_grad_(False).cpu()
                        for k, v in (opponents if opponents is not None else {0: actor}).items()}
        if league is None and (not self.sources or min(self.sources) < 0):
            raise ValueError('Expected nonnegative frozen model IDs')
        self.selector, self.temperatures = selector, temperatures or {}
        self.cache = {}
        self.verified_caps = set()
        self._stack, self.banks = ExitStack(), []
        self._poisoned = False
        try:
            tables = self._stack.enter_context(Engine())
            for i in range(2):
                env = self._stack.enter_context(CrSimVecEnvV2(
                    4*self.e, tables_handle=tables, seed=cfg.seed+i, num_threads=cfg.workers,
                    decision_ticks=5, command_delay_ticks=cfg.command_delay_ticks, auto_reset=False,
                    ghost_horizon=60, ghost_idle_mode=1,
                    enable_god_ghost=False, include_privileged=True))
                self.banks.append(_Bank(self, i, env))
        except BaseException:
            self.close()
            raise

    def pick_opponent(self, bank, chip, j, pair):
        ids = tuple(self.sources)
        oid = (self.selector(bank, chip, j, pair) if self.selector else ids[(bank+chip+j) % len(ids)])
        if oid not in self.sources:
            raise ValueError(f'Unknown frozen opponent {oid}')
        return oid

    def _policy(self, policy, bank, u, oracle):
        active = {oid for b in self.banks for oid, _ in b.groups}
        for oid in self.cache.keys()-active:
            del self.cache[oid]
        alive = policy(u[:, :self.l].flatten(0, 1), oracle[:, :self.l].flatten(0, 1))
        frozen_u = u[:, self.l:].flatten(0, 1)
        frozen_o = oracle[:, self.l:].flatten(0, 1)
        act = alive.act.new_empty(len(frozen_u), 7)
        tile = alive.tile.new_empty(len(frozen_u), 4, 576)
        for (oid, sharp), rows in bank.groups.items():
            if oid not in self.cache:
                if self.league is None:
                    self.cache[oid] = deepcopy(self.sources[oid]).to(self.device)
                else:
                    frozen = deepcopy(self.actor).eval().requires_grad_(False)
                    weights = self.league.weights(oid)
                    frozen.p.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()})
                    self.cache[oid] = frozen
                _cache_expanded(self.cache[oid])
            out = self.cache[oid](frozen_u[rows], frozen_o[rows])
            a, h = sharpen(out.act, out.tile, .5 if sharp else self.temperatures.get(oid, 1.))
            act.index_copy_(0, rows, a)
            tile.index_copy_(0, rows, h)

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
        host['first_side'][:, t] = self.sides.reshape(4, e)
        keys = action_keys(self.cfg.seed, bank.index, bank.episodes, bank.decision)
        u = self._upload(batch.packed).view(4, 2*e, -1)
        if not self.cfg.oracle_mode:
            dense = u.new_empty((4, 2*e, 0))
        elif self.cfg.oracle_mode == 3:
            h = self._upload(batch.oracle)
            self.caps[batch.cap] += 1
            dense = expand_h2(u, h)
            if batch.cap not in self.verified_caps and batch.counts.any():
                h1 = bank.env.pack_v4(**bank.options(mode=1))
                check_oracles(h1, batch)
                wire = dense.cpu().numpy().view(np.uint32).reshape(h1.oracle.shape)
                if not np.array_equal(wire, h1.oracle):
                    raise RuntimeError("CUDA H2-Card expansion differs from H1")
                self.verified_caps.add(batch.cap)
        else:
            dense = self._upload(batch.oracle).view(4, 2*e, 4, 576, 4)
        if buffer.critic_packed is not buffer.packed:
            buffer.critic_packed[:, t].copy_(u)
            words = batch.packed
            if self.cfg.strict_human_obs:
                # Separate read at the same tick. Never replace the Critic's
                # privileged selection with a filtered or delayed Actor view.
                bank.public = bank.env.pack_v4(layout=2, n_chip=4, first_side=self.sides,
                    oracle_mode=0, include_privileged=False, strict_human_obs=True, out=bank.public)
                if bank.public.fault.any():
                    raise RuntimeError('Strict observation fault')
                words = bank.public.packed
            if bank.reaction:
                frame = bank.reaction.push(words, dense.flatten(0, 1))
                words, dense = frame.packed, frame.oracle.unflatten(0, (4, 2*e))
                # Do not retain private labels in a delayed Actor packet.
                words[:, 88:104] = words[:, 366:384] = words[:, 3200:] = 0
            u = self._upload(words).view(4, 2*e, -1)
        buffer.packed[:, t].copy_(u)
        if self.cfg.oracle_mode:
            buffer.oracle[:, t].copy_(dense[:, :l])
        act, tile = self._policy(policy, bank, u, dense)
        actions, lp = sample(act, tile, self._upload(keys).reshape(-1, 3, 2))
        self._check_finite(act, tile, lp)
        logical = actions.view(4, 2, e, 2)
        buffer.both_actions[:, t].copy_(logical.flatten(1, 2))
        buffer.old_logp[:, t].copy_(lp.view(4, 2*e, 2)[:, :l])
        # After bucket checks this is the only per-step device-to-host transfer. It fences input reuse.
        wire = torch.where(self.flip, logical.flip(1), logical).reshape(-1, 2).cpu().numpy()
        wire = wire.reshape(4, 2, e, 2).transpose(1, 3, 0, 2).copy().reshape(4, -1)
        if bank.reaction:
            # Reorder only the eligibility bits, with exactly the wire permutation.
            bank.eligible = legal_intents(words, wire[::2].T.ravel(), wire[1::2].T.ravel(),
                                          rows=self.physical).reshape(-1, 2)
        bank.env.step_async_v4(*wire, **bank.options(offset=1), out=bank.spare)
        bank.pending = t

    def _check_finite(self, *arrays):
        for x in arrays:
            self.bad += (~torch.isfinite(x)).sum()

    def _values(self, critic, words, v, vs):
        for t in range(words.size(1)):
            pairs = words[:, t].reshape(4, 2, self.e, -1).transpose(1, 2).reshape(-1, 2, 3712)
            out = critic(pairs)
            v[:, t].copy_(out.value.reshape(4, -1))
            vs[:, t].copy_(out.short_value.reshape(4, -1))
            self._check_finite(out.long_51, out.short_51, out.wdl)
        self._check_finite(v, vs)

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
        self.caps = Counter()
        self.leaks = 0
        self.bad = torch.zeros((), dtype=torch.long, device=self.device)
        for t in range(self.cfg.ticks):
            bank = self.banks[t % 2]
            bank.drain(buf)
            self._act(policy, bank, buf, t)
        for bank in self.banks:
            bank.drain(buf)
            buf.tail_packed[:, bank.index].copy_(self._upload(bank.current.packed).reshape(4, 2*self.e, -1))
        batch = buf.finish()
        torch.cuda.synchronize(self.device)
        actor_end = perf_counter()
        self._values(critic, batch.critic_packed, batch.v, batch.vs)
        self._values(critic, batch.tail_packed, batch.tail_v, batch.tail_vs)
        self._check_finite(batch.rewards, batch.short_rewards, batch.old_logp)
        batch.check_links()
        nonfinite = self.bad.item()
        if nonfinite:
            raise FloatingPointError(f'{nonfinite} nonfinite logits, logps, rewards or values')
        drop = (batch.packed[..., 176] >> 18) & 1
        counts = dict(faults=int(batch.faults.count_nonzero()), refused=int((~batch.accepted & ~batch.stale_rejected).sum()),
                      stale_rejected=int(batch.stale_rejected.sum()),
                      done=int(batch.dones.sum()), nonfinite=nonfinite, free=int(batch.free.sum()),
                      learner_drop=int(drop[:, :, :self.l].sum()), frozen_drop=int(drop[:, :, self.l:].sum()))
        elapsed, inference = perf_counter()-start, actor_end-start
        n = batch.both_actions.numel()//2
        learner = batch.actions.numel()//2
        self.metrics = dict(pool=self.cfg.pool, gpu=torch.cuda.get_device_name(self.device),
                            envs=8*self.e, ticks=self.cfg.ticks, learners=learner, frozen=n-learner,
                            seconds=elapsed, collection_seconds=inference, total_sps=n/elapsed,
                            learner_sps=learner/elapsed, collection_total_sps=n/inference,
                            collection_learner_sps=learner/inference, action_d2h_bytes=n*8,
                            peak_gib=torch.cuda.max_memory_allocated(self.device)/2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved(self.device)/2**30,
                            buckets=dict(self.caps), verified_caps=sorted(self.verified_caps),
                            leak_seats=self.leaks,
                            leak_rate=self.leaks/max(1, int(batch.learner_valid.sum())), **counts)
        self._poisoned = False
        return batch

    def state_dict(self):
        from .rng import RNG_VERSION
        if self._poisoned or any(b.pending is not None for b in self.banks):
            raise RuntimeError("Collector is not drained")
        return dict(seed=self.cfg.seed, clocks=[b.clock for b in self.banks], rng_version=RNG_VERSION)

    def close(self):
        self._poisoned = True
        self._stack.close()
        self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def benchmark(**kwargs):
    cfg = RolloutConfig(**kwargs)
    actor = ApexActor.from_npz(command_delay_ticks=cfg.command_delay_ticks, use_oracle=bool(cfg.oracle_mode),
                               reaction_delay_ticks=cfg.reaction_delay_ticks, strict_human_obs=cfg.strict_human_obs,
                               use_phys_ghost=not cfg.strict_human_obs, use_observer_ledger=not cfg.strict_human_obs).cuda()
    critic = DualLaneCritic(seed=cfg.seed).cuda()
    with Collector(actor, critic, cfg) as c:
        c.collect()
        if any(c.metrics[k] for k in ('faults', 'refused', 'nonfinite', 'frozen_drop')):
            raise RuntimeError(c.metrics)
        return c.metrics
