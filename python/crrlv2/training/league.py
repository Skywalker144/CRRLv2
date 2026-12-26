"""Paired swapped-side openings, balanced PFSP and independent deck sampling."""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from dataclasses import astuple, dataclass
from hashlib import sha256
from threading import RLock
from typing import NamedTuple

import numpy as np

from .rollout import self_play_rows
from ..env._spec import DeckSpecV2
from ..env.decks import CLASSIC6, fixed, STANDARD, classic_core_80, load_decks, draw_mixed

N_CHIPS = 4
# Two modes (self-play / history), each with a queue per physical leg.
QUEUES_PER_CHIP = 4
HISTORY_LIMIT = 40
MILESTONE_LIMIT = 8
MILESTONE_EVERY = 600


class MatchSpec(NamedTuple):
    pair_id: int
    episode_id: int
    leg: int
    seed: int
    sp: bool
    p: int
    swap_player_words: bool
    blue: DeckSpecV2
    red: DeckSpecV2
    oid: int
    decision_index: int = 0
    arch_a: int = 0
    arch_b: int = 0


@dataclass
class _PendingPair:
    created: int
    even: int | None = None
    odd: int | None = None
    invalid: bool = False
    version: int | None = None


def _snapshot(actor: dict[str, np.ndarray]):
    result = {}
    h = sha256()
    for k in sorted(actor):
        w = np.asarray(actor[k])
        if w.dtype != np.dtype("<f4") or not w.size or not np.isfinite(w).all():
            raise ValueError(f"invalid frozen parameter {k}")
        a = np.frombuffer(w.tobytes(order="C"), dtype="<f4").reshape(w.shape)
        h.update(f"{k}\0{a.shape}\0".encode())
        h.update(memoryview(a).cast("B"))
        result[k] = a
    return result, h.hexdigest()


class League:
    """Each local pair shares an opening and frozen opponent across both legs."""

    def __init__(self, seed: int, envs_per_chip: int = 128, *,
                 deck_pool: str = "core80", history_every: int = 50,
                 max_pending_pairs_per_queue: int = 64, max_pair_age_updates: int = 64,
                 pair_by_slot: bool = False,
                 self_play_frac=.5, pfsp_prior_pairs=8., pfsp_score_decay=.99, pfsp_matchup_decay=.995,
                 pfsp_reuse_pairs=32, history_limit=HISTORY_LIMIT, milestone_limit=MILESTONE_LIMIT,
                 milestone_every_updates=MILESTONE_EVERY,
                 deck="xbow", exclude7=None, exclude8=None):
        if envs_per_chip < 4 or envs_per_chip % 4 or history_every < 1 or seed < 0:
            raise ValueError("paired play requires E%4=0, positive history_every")
        if self_play_frac != .5:
            raise ValueError("Balanced PFSP requires equal self-play and history slots")
        if not (0 <= milestone_limit <= history_limit and history_limit >= 3
                and min(milestone_every_updates, pfsp_reuse_pairs, pfsp_prior_pairs) > 0
                and 0 <= pfsp_score_decay <= 1 and 0 <= pfsp_matchup_decay <= 1):
            raise ValueError("Invalid PFSP settings")
        if min(max_pending_pairs_per_queue, max_pair_age_updates) < 1:
            raise ValueError("Invalid pending pair limits")
        self.max_pending_pairs_per_queue = max_pending_pairs_per_queue
        self.max_pair_age_updates = max_pair_age_updates
        self.envs_per_chip = int(envs_per_chip)
        self.pair_by_slot = pair_by_slot
        self.queues_per_chip = self.envs_per_chip if pair_by_slot else QUEUES_PER_CHIP
        self.n = N_CHIPS * self.envs_per_chip
        self.seed = int(seed)
        self.deck_pool = str(deck_pool)
        self.history_every = int(history_every)
        self.self_play = self_play_rows(envs_per_chip, self_play_frac)
        self.prior_pairs, self.score_decay = pfsp_prior_pairs,pfsp_score_decay
        self.matchup_decay, self.reuse_pairs = pfsp_matchup_decay,pfsp_reuse_pairs
        self.history_limit, self.milestone_limit = history_limit,milestone_limit
        self.milestone_every = milestone_every_updates
        self.lock = RLock()
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x4352]))
        self.opp_rng = np.random.default_rng([self.seed, 0x4F505053])
        self._quota = 0
        self._history_cache = {}
        self._traffic = {}
        self._last_traffic = {}
        self._core = classic_core_80() if deck_pool in ("core80", "mixed900") else None
        self._full = load_decks() if deck_pool in ("full900", "mixed900") else None
        classic = deck_pool in ("fixed", "classic6")
        self.filters = dict(exclude7=not classic if exclude7 is None else exclude7,
                            exclude8=not classic if exclude8 is None else exclude8)
        if classic:
            from dataclasses import replace
            choices = []
            for i, name in enumerate(CLASSIC6 if deck_pool == "classic6" else [deck]):
                try:
                    choices.append(replace(fixed(name, **self.filters), archetype_id=i))
                except ValueError:
                    if deck_pool == "fixed":
                        raise
            if not choices:
                raise ValueError("Exclusions leave too few decks")
            self.decks = tuple(choices)
        elif deck_pool == "core80":
            self.decks = self._core
        elif deck_pool in ("full900", "mixed900"):
            self.decks = self._full
        else:
            raise ValueError(f"unknown deck_pool {deck_pool!r}")
        self.update = self.frames = 0
        self.next_pair_id = 1
        self.next_oid = 0
        self.pool: list[int] = []
        self.snapshots: dict[int, dict] = {}
        self._stat: dict[int, np.ndarray] = {}        # normal T=1 [n_pairs, score_sum]
        self._arch_stat = np.zeros((8, 8, 2), np.float64)  # [my_arch, opp_arch, (n, pts)]
        self._counts = Counter()
        self._clear_transient()

    def _clear_transient(self):
        self.active: list[list[MatchSpec]] = [[], []]
        self.next: list[list[MatchSpec]] = [[], []]
        self.fifo = [[deque() for _ in range(N_CHIPS * self.queues_per_chip)] for _ in range(2)]
        self._pairs: dict[int, _PendingPair] = {}
        self._in_use = [[Counter() for _ in range(N_CHIPS)] for _ in range(2)]

    def _pins(self):
        return {oid for bank in self._in_use for chip in bank for oid, n in chip.items() if n}

    def weights(self, oid: int):
        return self.snapshots[oid]["actor"].copy()

    def _wr(self, oid: int) -> tuple[float, float]:
        n, pts = self._stat.get(oid, (0.0, 0.0))
        return (pts + .5*self.prior_pairs) / (n + self.prior_pairs), n

    def _evict_log_spaced(self, candidates: list[int], update: int) -> int:
        if len(candidates) <= 2:
            return candidates[0]
        ver = {i: self.snapshots[i]["version"] for i in candidates}
        ordered = sorted(candidates, key=ver.get)
        idx = min(range(1, len(ordered) - 1), key=lambda j:
            (ver[ordered[j + 1]] - ver[ordered[j - 1]]) / max(update - ver[ordered[j]], 1))
        return ordered[idx]

    def register(self, actor: dict[str, np.ndarray], update: int = 0) -> int:
        milestone = update > 0 and update % self.milestone_every == 0
        weights, digest = _snapshot(actor)
        with self.lock:
            for oid in self.pool:
                snap = self.snapshots[oid]
                if snap["sha256"] == digest:
                    snap["milestone"] |= milestone
                    return oid
            if len(self.pool) >= self.history_limit:
                pins = self._pins()
                free = [i for i in self.pool if i not in pins]
                if not free:
                    return -1
                milestones = [i for i in free if self.snapshots[i]["milestone"]]
                regular = [i for i in free if not self.snapshots[i]["milestone"]]
                candidates = milestones if len(milestones) > self.milestone_limit else regular or free
                old = self._evict_log_spaced(candidates, update)
                self.pool.remove(old)
                del self.snapshots[old], self._stat[old]
            oid = self.next_oid
            self.next_oid += 1
            self.snapshots[oid] = dict(actor=weights, sha256=digest, version=int(update), milestone=milestone)
            self._stat[oid] = np.zeros(2, np.float64)
            self.pool.append(oid)
            return oid

    def _recent_two(self):
        return sorted(self.pool, key=lambda i: (self.snapshots[i]["version"], i), reverse=True)[:2]

    def _balanced_draw(self):
        """One draw per new frozen pair, shared across all banks and chips."""
        if not self.pool:
            raise RuntimeError("register initial policy before starting")
        role = self._quota
        self._quota = (role+1)%4
        recent = self._recent_two()
        if len(self.pool)<3 or len(recent)<2:
            return int(self.opp_rng.choice(self.pool))
        if role<2:
            return recent[role]
        oid,left = self._history_cache.get(role,(None,0))
        if not left or oid not in self.snapshots or oid in recent:
            ids = [i for i in self.pool if i not in recent]
            weights = None
            if role==2:
                # Hard + variance: (1-p)^2 + p(1-p) = 1-p.
                weights = np.array([1.-self._wr(i)[0] for i in ids])
                weights /= weights.sum()
            oid = int(self.opp_rng.choice(ids,p=weights))
            left = self.reuse_pairs
        self._history_cache[role] = oid,left-1
        return oid

    def _record_version(self, event, oid, version):
        # Compare to the frontier at the time of each event. Invalid or
        # expired pairs never enter the completed denominator.
        recent = oid in self._recent_two()
        versions = self._traffic.setdefault(event,Counter())
        versions[str(version)] += 1
        self._counts[event+'_recent2'] += int(recent)
        self._counts[event+'_total'] += 1
        self._traffic[event+'_recent2'] = self._traffic.get(event+'_recent2',0)+int(recent)

    def _freshness(self):
        result = {}
        for event in ('new','completed'):
            versions = self._traffic.get(event,{})
            n = sum(versions.values())
            recent = self._traffic.get(event+'_recent2',0)
            result[event+'_versions'] = dict(versions)
            result[event+'_frozen_pairs'] = n
            result['recent2_'+event+'_share'] = recent/n if n else None
            result['old_'+event+'_share'] = (n-recent)/n if n else None
            result['cum_'+event+'_pairs'] = self._counts[event+'_total']
            result['cum_recent2_'+event+'_pairs'] = self._counts[event+'_recent2']
        return result

    def _sample_decks(self):
        if self.deck_pool == "fixed":
            return (self.decks[0],)*2
        if self.deck_pool == "mixed900":
            return draw_mixed(self.rng, **self.filters), draw_mixed(self.rng, **self.filters)
        i, j = self.rng.integers(len(self.decks), size=2)
        return self.decks[i], self.decks[j]

    def matchmaker(self, bank: int, row: int) -> MatchSpec:
        chip, j = divmod(row, self.envs_per_chip)
        sp = j < self.self_play
        # first_sides fixes the history learner's seat by row parity. Pool
        # eligible rows, keeping pins local and the two ownership modes separate.
        # The Dec 24 recipe pairs each row only with the adjacent opposite seat.
        queue = row if self.pair_by_slot else chip * QUEUES_PER_CHIP + (0 if sp else 2) + (j & 1)
        ready = self.fifo[bank][queue]
        if ready:
            return ready.popleft()
        if len(self.fifo[bank][queue ^ 1]) >= self.max_pending_pairs_per_queue:
            self._discard_queued(bank, queue ^ 1, 'overflow')
        oid = -1 if sp else self._balanced_draw()
        a, b = self._sample_decks()
        pair_id = self.next_pair_id
        self.next_pair_id += 1
        seed = int(np.random.SeedSequence(
            [self.seed, bank, chip, j // 2, pair_id, 0x53454544]
        ).generate_state(1, dtype=np.uint64)[0]) or 1
        self._pairs[pair_id] = _PendingPair(self.update)
        if not sp:
            version = self.snapshots[oid]["version"]
            self._pairs[pair_id].version = version
            self._record_version("new",oid,version)
            self._in_use[bank][chip][oid] += 2
        spec_a, spec_b = (a, b) if isinstance(a, DeckSpecV2) else (a.spec(STANDARD), b.spec(STANDARD))
        for leg in range(2):
            swap = bool(leg and sp)
            p = 0 if sp else leg
            blue, red = (spec_b, spec_a) if swap else (spec_a, spec_b)
            s = MatchSpec(
                pair_id, 2 * pair_id + leg, leg, seed, sp, p, swap, blue, red, oid,
                decision_index=0, arch_a=int(a.archetype_id), arch_b=int(b.archetype_id),
            )
            self.fifo[bank][(queue & ~1) + leg].append(s)
        return ready.popleft()

    @staticmethod
    def _install(env, i: int, s: MatchSpec):
        env.set_env_decks(i, s.blue, s.red)
        env.set_env_next_seed(i, s.seed, swap_player_words=s.swap_player_words)

    def start(self, bank: int, env):
        with self.lock:
            if bank not in (0, 1) or self.active[bank] or env.num_envs != self.n:
                raise ValueError("invalid bank or duplicate start")
            active = [self.matchmaker(bank, i) for i in range(self.n)]
            for i, s in enumerate(active):
                self._install(env, i, s)
            first = env.reset()
            self.active[bank] = active
            self.next[bank] = [self.matchmaker(bank, i) for i in range(self.n)]
            for i, s in enumerate(self.next[bank]):
                self._install(env, i, s)
            return first

    def _release(self, bank, chip, s):
        if not s.sp:
            live = self._in_use[bank][chip]
            live[s.oid] -= 1
            if live[s.oid] == 0:
                del live[s.oid]

    def _invalidate(self, pair_id, reason):
        pair = self._pairs.pop(pair_id, None)
        if pair is not None:
            mode = 'sp' if pair.version is None else 'pfsp'
            self._counts["expired_pairs"] += 1
            self._counts[f'expired_{mode}_pairs'] += 1
            self._counts[f'expired_{reason}_pairs'] += 1

    def _discard_queued(self, bank, queue, reason):
        # A queued leg has not yet been installed. Active and staged legs
        # keep their own pins until _close, even if the score is discarded.
        s = self.fifo[bank][queue].popleft()
        self._invalidate(s.pair_id, reason)
        self._release(bank, queue // self.queues_per_chip, s)

    def _close(self, bank: int, row: int, s: MatchSpec, result: int):
        self._release(bank, row // self.envs_per_chip, s)
        p = self._pairs.get(s.pair_id)
        if p is None:
            return
        if s.leg == 0:
            p.even = result
        else:
            p.odd = result * (1 - 2 * s.p)
        if p.even is None or p.odd is None:
            return
        del self._pairs[s.pair_id]
        if p.invalid:
            self._counts["fault_pairs"] += 1
            return
        self._counts["clean_pairs"] += 1
        if s.sp:
            self._counts["sp_pairs"] += 1
            return
        self._record_version("completed",s.oid,p.version)
        score = 0.5 + 0.25 * (p.even + p.odd)
        self._stat[s.oid] = self.score_decay * self._stat[s.oid] + (1.0, score)
        # Exact per-leg archetype attribution: leg0 learner=arch_a vs arch_b, leg1 learner=arch_b vs arch_a
        s0 = 0.5 + 0.5 * p.even
        s1 = 0.5 + 0.5 * p.odd
        self._arch_stat[s.arch_a, s.arch_b] = self.matchup_decay * self._arch_stat[s.arch_a, s.arch_b] + (1.0, s0)
        self._arch_stat[s.arch_b, s.arch_a] = self.matchup_decay * self._arch_stat[s.arch_b, s.arch_a] + (1.0, s1)
        self._counts["pfsp_pairs"] += 1

    def advance(self, bank: int, env, done, winner, fault, accepted):
        done, winner, fault, accepted = map(np.asarray, (done, winner, fault, accepted))
        with self.lock:
            old = self.active[bank]
            bad = (fault != 0) | (accepted != 1).any(axis=1)
            for i in np.flatnonzero(bad):
                pair = self._pairs.get(old[i].pair_id)
                if pair is not None:
                    pair.invalid = True
            new = [s._replace(decision_index=s.decision_index + 1) for s in old]
            for i in np.flatnonzero(done):
                i = int(i)
                self._close(bank, i, old[i], 0 if bad[i] else int(winner[i]))
                new[i] = self.next[bank][i]
                self.next[bank][i] = self.matchmaker(bank, i)
                self._install(env, i, self.next[bank][i])
            self.active[bank] = new

    def commit(self, actor, update: int, frames: int):
        with self.lock:
            self._last_traffic = self._freshness()
            self._traffic.clear()
            self.update, self.frames = int(update), int(frames)
            cutoff = self.update - self.max_pair_age_updates
            for key, pair in list(self._pairs.items()):
                if pair.created <= cutoff:
                    self._invalidate(key, 'age')
            for bank, queues in enumerate(self.fifo):
                for index, queue in enumerate(queues):
                    while queue and queue[0].pair_id not in self._pairs:
                        self._discard_queued(bank, index, 'age')
            if actor is not None and update % self.history_every == 0:
                self.register(actor, update)

    def summary(self):
        return self.metrics()

    def _sampling_metrics(self):
        return self._freshness() if self._traffic or not self._last_traffic else self._last_traffic

    def metrics(self) -> dict:
        with self.lock:
            tot = sum((v for v in self._stat.values()), np.zeros(2, np.float64))
            an = self._arch_stat[:, :, 0].sum(axis=1)
            ap = self._arch_stat[:, :, 1].sum(axis=1)
            valid_a = an >= 10.0
            if np.count_nonzero(valid_a) >= 2:
                wrs = ap[valid_a] / an[valid_a]
                arch_gap = float(wrs.max() - wrs.min())
            else:
                arch_gap = None
            ms_cnt = sum(1 for i in self.pool if self.snapshots[i].get("milestone"))
            return dict(
                max_fifo_len=max(len(q) for queues in self.fifo for q in queues),
                pending_pairs=len(self._pairs),
                oldest_pair_age=max((self.update-p.created for p in self._pairs.values()), default=0),
                expired_pairs=self._counts["expired_pairs"],
                expired_sp_pairs=self._counts["expired_sp_pairs"],
                expired_pfsp_pairs=self._counts["expired_pfsp_pairs"],
                expired_age_pairs=self._counts["expired_age_pairs"],
                expired_overflow_pairs=self._counts["expired_overflow_pairs"],
                pool_size=len(self.pool),
                milestone_count=ms_cnt,
                clean_pairs=int(self._counts["clean_pairs"]),
                sp_pairs=int(self._counts["sp_pairs"]),
                pfsp_pairs=int(self._counts["pfsp_pairs"]),
                fault_pairs=int(self._counts["fault_pairs"]),
                normal_pairs=int(tot[0]),
                normal_score=float(tot[1] / max(1.0, tot[0])),
                arch_gap=arch_gap,
                # Effective pair mass after the same .995 decay as arch_gap.
                deck_wr={name:float(ap[i]/an[i]) if an[i] else None for i,name in enumerate(CLASSIC6)}
                        if self.deck_pool=="classic6" else None,
                deck_pairs={name:float(an[i]) for i,name in enumerate(CLASSIC6)}
                           if self.deck_pool=="classic6" else None,
                **self._sampling_metrics(),
            )

    def state_dict(self) -> dict:
        with self.lock:
            # An installed leg owns a snapshot pin even after its pair expires.
            # Store actual draws, never rerun matchmaking to rebuild the banks.
            decks = {}

            def encode(s):
                blue = decks.setdefault(s.blue, len(decks))
                red = decks.setdefault(s.red, len(decks))
                return tuple(s._replace(blue=blue, red=red))

            live = dict(active=[[encode(s) for s in bank] for bank in self.active],
                        next=[[encode(s) for s in bank] for bank in self.next],
                        fifo=[[[encode(s) for s in q] for q in bank] for bank in self.fifo],
                        pairs={k: astuple(v) for k, v in self._pairs.items()},
                        pins=[[dict(c) for c in bank] for bank in self._in_use])
            live['decks'] = [astuple(d) for d in decks]
            return dict(
                schema=5, live=live, deck_pool=self.deck_pool, seed=self.seed,
                envs_per_chip=self.envs_per_chip, history_every=self.history_every,
                update=self.update, frames=self.frames, next_pair_id=self.next_pair_id,
                next_oid=self.next_oid, rng=deepcopy(self.rng.bit_generator.state),
                balanced=dict(rng=deepcopy(self.opp_rng.bit_generator.state), cursor=self._quota,
                              cache=dict(self._history_cache), last=deepcopy(self._last_traffic),
                              traffic=deepcopy(self._traffic)),
                pool=list(self.pool),
                snapshots={k: dict(v, actor=dict(v["actor"])) for k, v in self.snapshots.items()},
                stats={k: v.copy() for k, v in self._stat.items()},
                arch_stat=self._arch_stat.copy(), counts=dict(self._counts),
            )

    def load_state_dict(self, state: dict):
        if (state.get("schema") != 5 or state["deck_pool"] != self.deck_pool or state["seed"] != self.seed
                or state["envs_per_chip"] != self.envs_per_chip or state["history_every"] != self.history_every):
            raise ValueError("Incompatible league checkpoint")
        with self.lock:
            self._clear_transient()
            self.update, self.frames = int(state["update"]), int(state["frames"])
            self.next_pair_id, self.next_oid = int(state["next_pair_id"]), int(state["next_oid"])
            self.pool = list(state["pool"])
            self.snapshots = {int(k): dict(v, actor=dict(v["actor"])) for k, v in state["snapshots"].items()}
            self._stat = {int(k): np.asarray(v, np.float64).copy() for k, v in state["stats"].items()}
            self._arch_stat = np.asarray(state["arch_stat"], np.float64).copy()
            if (self._arch_stat.shape != (8,8,2) or set(self.pool) != self._stat.keys()
                    or set(self.pool) != self.snapshots.keys()):
                raise ValueError("Corrupt league state")
            self._counts = Counter(state["counts"])
            self.rng.bit_generator.state = state["rng"]
            saved = state['balanced']
            self.opp_rng.bit_generator.state = saved['rng']
            self._quota = saved['cursor']
            self._history_cache = dict(saved['cache'])
            self._traffic = {k: Counter(v) if isinstance(v, dict) else v for k, v in saved['traffic'].items()}
            self._last_traffic = deepcopy(saved['last'])
            live = state['live']
            if len(live['fifo']) != 2 or any(len(bank) != N_CHIPS * self.queues_per_chip for bank in live['fifo']):
                raise ValueError("Corrupt league queue layout")
            decks = [DeckSpecV2(*d) for d in live['decks']]

            def decode(values):
                s = MatchSpec(*values)
                return s._replace(blue=decks[s.blue], red=decks[s.red])

            self.active = [[decode(s) for s in bank] for bank in live['active']]
            self.next = [[decode(s) for s in bank] for bank in live['next']]
            self.fifo = [[deque(map(decode, q)) for q in bank] for bank in live['fifo']]
            self._pairs = {k: _PendingPair(*v) for k, v in live['pairs'].items()}
            self._in_use = [[Counter(c) for c in bank] for bank in live['pins']]
            if not self._pins() <= self.snapshots.keys():
                raise ValueError("Missing live PFSP snapshot")
