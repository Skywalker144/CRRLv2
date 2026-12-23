"""Paired swapped-side openings, 40+8 tiered PFSP, rolling BR and matchup curricula."""
from __future__ import annotations

from collections import Counter, deque
from copy import copy, deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
from threading import RLock
from typing import NamedTuple

import numpy as np

from .rollout import self_play_rows
from ..env._spec import DeckSpecV2
from ..env.decks import CLASSIC6, fixed, STANDARD, classic_core_80, deck_manifest, load_decks, mutate_one

N_CHIPS = 4
HISTORY_LIMIT = 40
POOL_LIMIT = HISTORY_LIMIT
EXPLOITER_LIMIT = 8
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
    sharp: bool = False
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


def _group_by_arch(decks) -> tuple[tuple, ...]:
    groups = [[] for _ in range(8)]
    for d in decks:
        groups[int(d.archetype_id)].append(d)
    return tuple(tuple(g) for g in groups)


def matchup_probabilities(stats, pairs, uniform, cap):
    """Use the worse of the two learner seats. Every draw trains both sides."""
    n = len(pairs)
    if cap*n < 1.-1e-12:
        raise ValueError("Infeasible matchup cap for this deck pool")
    i,j = np.asarray(pairs).T
    wr = (stats[...,1]+2.)/(stats[...,0]+4.)
    # A 15-point deficit saturates priority. The small floor keeps learning
    # from other matchups even if every measured seat scores above 50%.
    priority = .015 + np.clip(.5 - np.minimum(wr[i,j],wr[j,i]),0.,.15)
    floor = uniform/n
    p = np.full(n, floor)
    active = np.ones(n, bool)
    while active.any():
        mass = 1. - p[~active].sum() - active.sum()*floor
        p[active] = floor + mass*priority[active]/priority[active].sum()
        over = active & (p > cap)
        if not over.any():
            break
        p[over] = cap
        active[over] = False
    return p


class League:
    """Paired self-play and frozen opponents. BR uses the latest admission
    as primary and draws history only from other admitted targets."""

    def __init__(self, seed: int, envs_per_chip: int = 128, *,
                 deck_pool: str = "core80", history_every: int = 50,
                 sharp_frac: float = 0.0, adaptive_decks: bool = False, adaptive_min_pairs: int = 200,
                 max_pending_pairs_per_slot: int = 8, max_pair_age_updates: int = 64,
                 matchup_curriculum="legacy", matchup_uniform_frac=.40, matchup_max_share=.15,
                 br_mode=False, br_target_frac=.70, br_history_frac=.20, br_self_frac=.10,
                 opponent_manifest="", exploiter_frac=.15, opponent_sampling="legacy",
                 exploiter_mode: bool = False, deck="xbow", exclude7=None, exclude8=None):
        if envs_per_chip < 4 or envs_per_chip % 4 or history_every < 1 or seed < 0:
            raise ValueError("paired play requires E%4=0, positive history_every")
        if not 0.0 <= float(sharp_frac) <= 1.0:
            raise ValueError("sharp_frac must lie in [0, 1]")
        if adaptive_min_pairs < 0:
            raise ValueError("Invalid adaptive_min_pairs")
        if min(max_pending_pairs_per_slot, max_pair_age_updates) < 1:
            raise ValueError("Invalid pending pair limits")
        self.max_pending_pairs_per_slot = max_pending_pairs_per_slot
        self.max_pair_age_updates = max_pair_age_updates
        self.envs_per_chip = int(envs_per_chip)
        self.n = N_CHIPS * self.envs_per_chip
        self.seed = int(seed)
        self.deck_pool = str(deck_pool)
        self.history_every = int(history_every)
        self.sharp_frac = float(sharp_frac)
        self.adaptive_decks = bool(adaptive_decks)
        self.adaptive_min_pairs = adaptive_min_pairs
        self.br_mode = br_mode
        self.self_play = self_play_rows(envs_per_chip,br_self_frac if br_mode else .5)
        if br_mode and (not math.isclose(br_target_frac+br_history_frac+br_self_frac,1.,abs_tol=1e-9)
                        or min(br_history_frac,br_self_frac)<0 or br_target_frac<=0 or self.self_play>=envs_per_chip):
            raise ValueError("Invalid BR allocation")
        self.primary_probability = br_target_frac/(br_target_frac+br_history_frac) if br_mode else None
        self.opponent_manifest = opponent_manifest
        self.admissions = []
        self.exploiter_frac = exploiter_frac
        self.exploiter_mode = bool(exploiter_mode or br_mode)
        self.matchup_curriculum = matchup_curriculum
        self.matchup_uniform_frac = matchup_uniform_frac
        self.matchup_max_share = matchup_max_share
        self.lock = RLock()
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x4352]))
        if opponent_sampling not in ("legacy","balanced") or (br_mode and opponent_sampling=="balanced"):
            raise ValueError("Invalid opponent sampling mode for this league")
        self.balanced = opponent_sampling=="balanced"
        if self.balanced:
            self.opp_rng = np.random.default_rng([self.seed, 0x4F505053])
            self._quota = 0
            self._history_cache = {}
            self._traffic = {}
            self._last_traffic = {}
        self._core = classic_core_80()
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
            if len(choices) < (2 if deck_pool == "classic6" else 1):
                raise ValueError("Exclusions leave too few decks")
            self.decks = tuple(choices)
        elif deck_pool == "core80":
            self.decks = self._core
        elif deck_pool in ("full900", "mixed900"):
            self.decks = self._full
        else:
            raise ValueError(f"unknown deck_pool {deck_pool!r}")
        self.matchups = ()
        if matchup_curriculum == "direct" and deck_pool == "classic6":
            self.matchups = tuple(combinations([int(d.archetype_id) for d in self.decks],2))
            if matchup_max_share * len(self.matchups) < 1.-1.e-12:
                raise ValueError("Matchup cap infeasible after deck exclusions")
        self._core_by_arch = _group_by_arch(self.decks if classic else self._core)
        self._full_by_arch = _group_by_arch(self._full) if self._full is not None else self._core_by_arch
        self.update = self.frames = 0
        self.next_pair_id = 1
        self.next_oid = 0
        self.pool: list[int] = []
        self.snapshots: dict[int, dict] = {}
        self._stat: dict[int, np.ndarray] = {}        # normal T=1 [n_pairs, score_sum]
        self._sharp_stat: dict[int, np.ndarray] = {}  # sharp T=0.5 [n_pairs, score_sum]
        self._arch_stat = np.zeros((8, 8, 2), np.float64)  # [my_arch, opp_arch, (n, pts)]
        self._counts = Counter()
        self._clear_transient()

    def _clear_transient(self):
        self._retired = {}  # active/staged legs only, never part of a new-games checkpoint
        self._distribution = None
        self.active: list[list[MatchSpec]] = [[], []]
        self.next: list[list[MatchSpec]] = [[], []]
        self.fifo = [[deque() for _ in range(self.n)] for _ in range(2)]
        self._pairs: dict[int, _PendingPair] = {}
        self._shards: dict[tuple[int, int], tuple[int, bool, int]] = {}
        self._in_use = [[Counter() for _ in range(N_CHIPS)] for _ in range(2)]

    def _pins(self):
        return {oid for bank in self._in_use for chip in bank for oid, n in chip.items() if n}

    def weights(self, oid: int):
        return (self.snapshots[oid] if oid in self.snapshots else self._retired[oid])["actor"].copy()

    def _wr(self, oid: int) -> tuple[float, float]:
        n1, p1 = self._stat.get(oid, (0.0, 0.0))
        n2, p2 = self._sharp_stat.get(oid, (0.0, 0.0))
        n, pts = float(n1 + n2), float(p1 + p2)
        return (pts + 4.0) / (n + 8.0), n

    def _evict_log_spaced(self, candidates: list[int], update: int) -> int:
        if len(candidates) <= 2:
            return candidates[0]
        ver = {i: self.snapshots[i]["version"] for i in candidates}
        ordered = sorted(candidates, key=ver.get)
        idx = min(range(1, len(ordered) - 1), key=lambda j:
            (ver[ordered[j + 1]] - ver[ordered[j - 1]]) / max(update - ver[ordered[j]], 1))
        return ordered[idx]

    def ingest_manifest(self, template):
        """Publish the entire validated suffix as one change at an update boundary."""
        if not self.opponent_manifest:
            return []
        path = Path(self.opponent_manifest)
        if not path.exists():
            return []
        entries = json.loads(path.read_bytes())
        with self.lock:
            start = len(self.admissions)
            if not isinstance(entries,list) or entries[:start] != self.admissions:
                raise ValueError('Opponent manifest is append-only')
            if len(entries)==start:
                return []
            from ..models import registry
            from ..publication import exploiter_weights
            seen = {r['id'] for r in self.admissions}
            # Frozen arrays are immutable. Stage metadata and eviction decisions
            # in isolation, including when all eight opponents are pinned.
            stage = copy(self)
            stage.pool = self.pool.copy()
            stage.snapshots = {k:v.copy() for k,v in self.snapshots.items()}
            stage._stat, stage._sharp_stat = self._stat.copy(), self._sharp_stat.copy()
            stage._retired = self._retired.copy()
            for r in entries[start:]:
                keys = ('id','path','sha256','profile','layout_sha256','parent_sha256','admitted_note')
                if (not isinstance(r,dict) or any(not isinstance(r.get(k),str) for k in keys)
                        or not r['id'].strip() or r['id'] in seen or not r['path']
                        or any(not re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('sha256','parent_sha256'))
                        or r['profile'] != registry.profile_name(template)
                        or r['layout_sha256'] != registry.layout_digest(template)):
                    raise ValueError('Invalid opponent ID, digest, profile or layout')
                seen.add(r['id'])
                weights,version = exploiter_weights(path.parent/r['path'],template,expected_sha=r['sha256'])
                oid = stage.register(weights,version,kind='exploiter',parent=r['parent_sha256'])
                stage.snapshots[oid].update(admission=r['id'],parent_sha256=r['parent_sha256'])
            self.snapshots, self.pool, self.next_oid = stage.snapshots, stage.pool, stage.next_oid
            self._stat, self._sharp_stat, self._retired = stage._stat, stage._sharp_stat, stage._retired
            self.admissions = entries
            # Staged MatchSpecs still pin their own policies. Only new draws
            # are eligible to see the replacement stratum.
            self._shards.clear()
            return [r['id'] for r in entries[start:]]

    def register_exploiter(self, path, template):
        from ..publication import exploiter_weights
        weights,version = exploiter_weights(path,template)
        oid = self.register(weights,version,kind='exploiter')
        if oid < 0:
            raise RuntimeError('All exploiter slots are in use')
        return oid

    def register(self, actor: dict[str, np.ndarray], update: int = 0, *,
                 kind: str = "history", milestone: bool | None = None, parent=None) -> int:
        if kind not in ("history", "exploiter"):
            raise ValueError(f"unknown snapshot kind {kind!r}")
        if milestone is None:
            milestone = bool(kind == "history" and update > 0 and update % MILESTONE_EVERY == 0)
        weights, digest = _snapshot(actor)
        with self.lock:
            for oid in self.pool:
                snap = self.snapshots[oid]
                if snap["sha256"] == digest:
                    if self.opponent_manifest or self.br_mode:
                        if kind != snap["kind"]:
                            continue
                        if kind == "exploiter":
                            self.pool.remove(oid)
                            self.pool.append(oid)
                    if kind == "exploiter":
                        snap["kind"] = "exploiter"
                    if milestone:
                        snap["milestone"] = True
                    return oid
            pins = self._pins()
            if kind == "exploiter":
                ex_ids = [i for i in self.pool if self.snapshots[i].get("kind") == "exploiter"]
                if len(ex_ids) >= EXPLOITER_LIMIT:
                    free_ex = [i for i in ex_ids if i not in pins]
                    if self.opponent_manifest or self.br_mode:
                        # Prefer replacing a sibling of the incoming policy,
                        # otherwise replace the most consistently beaten one.
                        free_ex = [i for i in ex_ids if parent and self.snapshots[i].get("parent_sha256")==parent] or ex_ids
                    if not free_ex:
                        return -1
                    # Evict the already-conquered exploiter (highest learner win rate)
                    old = max(free_ex, key=lambda i: (self._wr(i)[0], -self.snapshots[i]["version"]))
                    if old in pins:
                        self._retired[old] = self.snapshots[old]
                    self.pool.remove(old)
                    del self.snapshots[old]
                    self._stat.pop(old, None)
                    self._sharp_stat.pop(old, None)
            else:
                hist_ids = [i for i in self.pool if self.snapshots[i].get("kind", "history") != "exploiter"]
                if len(hist_ids) >= HISTORY_LIMIT:
                    free = [i for i in hist_ids if i not in pins]
                    if not free:
                        return -1
                    milestones = [i for i in free if self.snapshots[i].get("milestone")]
                    regular = [i for i in free if not self.snapshots[i].get("milestone")]
                    if len(milestones) > MILESTONE_LIMIT:
                        old = self._evict_log_spaced(milestones, update)
                    elif regular:
                        old = self._evict_log_spaced(regular, update)
                    else:
                        old = self._evict_log_spaced(free, update)
                    self.pool.remove(old)
                    del self.snapshots[old]
                    self._stat.pop(old, None)
                    self._sharp_stat.pop(old, None)
            oid = self.next_oid
            self.next_oid += 1
            self.snapshots[oid] = dict(
                actor=weights, sha256=digest, version=int(update),
                kind=kind, milestone=bool(milestone),
            )
            self._stat[oid] = np.zeros(2, np.float64)
            self._sharp_stat[oid] = np.zeros(2, np.float64)
            self.pool.append(oid)
            return oid

    def probabilities(self, ids):
        masses = []
        for oid in ids:
            wr, n = self._wr(oid)
            masses.append((1.0 - wr) ** 2.5 + 0.08 / math.sqrt(n + 1.0))
        m = np.asarray(masses, np.float64)
        probs = 0.90 * m / m.sum() + 0.10 / len(ids)
        return probs

    def _pick_from(self, ids):
        return int(self.rng.choice(ids, p=self.probabilities(ids)))

    def _recent_two(self):
        # An imported BR can enter history, but its version is on another clock.
        history = (i for i in self.pool if self.snapshots[i]["kind"]=="history")
        return sorted(history,key=lambda i:(self.snapshots[i]["version"],i),reverse=True)[:2]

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
            left = 32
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

    def _pick_opponent(self, bank: int, chip: int) -> tuple[int, bool]:
        if self.balanced:
            return self._balanced_draw(),bool(self.opp_rng.random() < self.sharp_frac)
        if self.br_mode:
            if not self.pool:
                raise ValueError("BR requires an injected target")
            if len(self.pool)==1 or self.rng.random() < self.primary_probability:
                return self.pool[-1],False
            return int(self.rng.choice(self.pool[:-1])),False
        external = bool(self.opponent_manifest) and any(self.snapshots[i]["kind"]=="exploiter" for i in self.pool)
        key = (bank, chip)
        if external:
            # Draw the stratum per opening. Batch the identity within each
            # stratum to avoid dozens of tiny frozen forwards per tick.
            use_ex = self.rng.random() < 2*self.exploiter_frac
            key = (bank,chip,use_ex)
        old, old_sharp, rem = self._shards.get(key, (None, False, 0))
        live = self._in_use[bank][chip]
        if old is not None and old in self.snapshots and (rem > 0 or (not external and len(live) > 1)):
            self._shards[key] = (old, old_sharp, max(rem - 1, 0))
            return old, old_sharp
        if not self.pool:
            raise RuntimeError("register initial policy before starting")
        hard_ex = [i for i in self.pool if self.snapshots[i].get("kind") == "exploiter" and self._wr(i)[0] < 0.65]
        if external:
            ids = [i for i in self.pool if (self.snapshots[i]["kind"]=="exploiter")==use_ex]
            oid = self._pick_from(ids or self.pool)
        elif hard_ex and not self.exploiter_mode and float(self.rng.random()) < 0.25:
            oid = self._pick_from(hard_ex)
        else:
            oid = self._pick_from(self.pool)
        sharp = False
        if self.exploiter_mode:
            sharp = bool(self.rng.random() < max(0.5, self.sharp_frac))
        elif self.sharp_frac > 0.0:
            snap = self.snapshots[oid]
            max_ver = max(self.snapshots[i]["version"] for i in self.pool)
            wr, _ = self._wr(oid)
            eligible = (snap.get("kind") == "exploiter"
                        or snap["version"] >= max_ver - 1200
                        or wr < 0.72)
            if eligible and float(self.rng.random()) < self.sharp_frac:
                sharp = True
        self._shards[key] = (oid, sharp, self.envs_per_chip // 2 - 1)
        return oid, sharp

    def _pick_deck_from_arch(self, groups, arch: int, *, mutate: bool = False):
        cand = groups[arch]
        if not cand:
            raise ValueError("Empty archetype")
        d = cand[int(self.rng.integers(len(cand)))]
        if mutate:
            try:
                return mutate_one(d, self.rng)
            except ValueError:
                return d
        return d

    def _sample_decks(self):
        if self.deck_pool == "fixed":
            return (self.decks[0],)*2
        # Choose source tier
        mutate = False
        if self.deck_pool == "mixed900":
            r = float(self.rng.random())
            if r < 0.30:
                groups = self._core_by_arch
                pool = self._core
            elif r < 0.90:
                groups = self._full_by_arch
                pool = self._full
            else:
                groups = self._full_by_arch
                pool = self._full
                mutate = True
        else:
            groups = self._core_by_arch if self.deck_pool == "core80" else self._full_by_arch
            pool = self.decks

        if self.matchups and self.adaptive_decks and self._counts["pfsp_pairs"] >= self.adaptive_min_pairs:
            if self._distribution is None:
                self._distribution = matchup_probabilities(self._arch_stat,self.matchups,
                                                           self.matchup_uniform_frac,self.matchup_max_share)
            i,j = self.matchups[self.rng.choice(len(self.matchups),p=self._distribution)]
            if self.rng.integers(2):
                i,j = j,i
            return groups[i][0],groups[j][0]

        # Adaptive 50% weak-archetype + SFL learnability matchup sampling once enough PFSP pairs exist
        if self.adaptive_decks and self._counts["pfsp_pairs"] >= self.adaptive_min_pairs and float(self.rng.random()) < 0.50:
            arch_n = self._arch_stat[:, :, 0].sum(axis=1)
            arch_p = self._arch_stat[:, :, 1].sum(axis=1)
            wr_a = (arch_p + 4.0) / (arch_n + 8.0)
            w_a = (1.0 - wr_a) ** 1.5 + 0.10
            w_a *= [bool(g) for g in groups]
            w_a /= w_a.sum()
            aa = int(self.rng.choice(8, p=w_a))
            a = self._pick_deck_from_arch(groups, aa, mutate=mutate)
            available = tuple(tuple(d for d in g if d.card_ids != a.card_ids) for g in groups)
            pair_n = self._arch_stat[aa, :, 0]
            pair_p = self._arch_stat[aa, :, 1]
            wr_ab = (pair_p + 2.0) / (pair_n + 4.0)
            w_b = (1.0 - wr_ab) ** 1.5 + 0.5 * wr_ab * (1.0 - wr_ab) + 0.10
            w_b *= [bool(g) for g in available]
            w_b /= w_b.sum()
            ab = int(self.rng.choice(8, p=w_b))
            b = self._pick_deck_from_arch(available, ab, mutate=mutate)
            if b.card_ids == a.card_ids:  # mutation collided
                b = self._pick_deck_from_arch(available, ab)
            return a, b

        n = len(pool)
        i = int(self.rng.integers(n))
        j = int(self.rng.integers(n - 1))
        if j >= i:
            j += 1
        a, b = pool[i], pool[j]
        if mutate:
            try:
                a = mutate_one(a, self.rng)
            except ValueError:
                pass
            try:
                b = mutate_one(b, self.rng)
            except ValueError:
                pass
            if a.card_ids == b.card_ids:
                a, b = pool[i], pool[j]
        return a, b

    def matchmaker(self, bank: int, row: int) -> MatchSpec:
        if self.fifo[bank][row]:
            return self.fifo[bank][row].popleft()
        opposite = self.fifo[bank][row ^ 1]
        if len(opposite) >= self.max_pending_pairs_per_slot:
            self._discard_queued(bank, row ^ 1)
        chip, j = divmod(row, self.envs_per_chip)
        sp = j < self.self_play
        if sp:
            oid, sharp = -1, False
        else:
            oid, sharp = self._pick_opponent(bank, chip)
        a, b = self._sample_decks()
        pair_id = self.next_pair_id
        self.next_pair_id += 1
        seed = int(np.random.SeedSequence(
            [self.seed, bank, chip, j // 2, pair_id, 0x53454544]
        ).generate_state(1, dtype=np.uint64)[0]) or 1
        self._pairs[pair_id] = _PendingPair(self.update)
        if not sp:
            if self.balanced:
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
                decision_index=0, sharp=sharp, arch_a=int(a.archetype_id), arch_b=int(b.archetype_id),
            )
            self.fifo[bank][(row & ~1) + leg].append(s)
        return self.fifo[bank][row].popleft()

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

    def _release(self, bank, row, s):
        if not s.sp:
            live = self._in_use[bank][row // self.envs_per_chip]
            live[s.oid] -= 1
            if live[s.oid] == 0:
                del live[s.oid]
                if s.oid in self._retired and s.oid not in self._pins():
                    del self._retired[s.oid]

    def _invalidate(self, pair_id):
        if self._pairs.pop(pair_id, None) is not None:
            self._counts["expired_pairs"] += 1

    def _discard_queued(self, bank, row):
        # A queued leg has not yet been installed. Active and staged legs
        # keep their own pins until _close, even if the score is discarded.
        s = self.fifo[bank][row].popleft()
        self._invalidate(s.pair_id)
        self._release(bank, row, s)

    def _close(self, bank: int, row: int, s: MatchSpec, result: int):
        self._release(bank, row, s)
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
        if self.balanced:
            self._record_version("completed",s.oid,p.version)
        score = 0.5 + 0.25 * (p.even + p.odd)
        if s.sharp:
            if s.oid in self._sharp_stat:
                self._sharp_stat[s.oid] = 0.99 * self._sharp_stat[s.oid] + (1.0, score)
            self._counts["sharp_pairs"] += 1
        else:
            if s.oid in self._stat:
                self._stat[s.oid] = 0.99 * self._stat[s.oid] + (1.0, score)
            self._counts["normal_pairs"] += 1
        # Exact per-leg archetype attribution: leg0 learner=arch_a vs arch_b, leg1 learner=arch_b vs arch_a
        s0 = 0.5 + 0.5 * p.even
        s1 = 0.5 + 0.5 * p.odd
        self._arch_stat[s.arch_a, s.arch_b] = 0.995 * self._arch_stat[s.arch_a, s.arch_b] + (1.0, s0)
        self._arch_stat[s.arch_b, s.arch_a] = 0.995 * self._arch_stat[s.arch_b, s.arch_a] + (1.0, s1)
        self._counts["pfsp_pairs"] += 1
        self._distribution = None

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
            if self.balanced:
                self._last_traffic = self._freshness()
                self._traffic.clear()
            self.update, self.frames = int(update), int(frames)
            cutoff = self.update - self.max_pair_age_updates
            for key, pair in list(self._pairs.items()):
                if pair.created <= cutoff:
                    self._invalidate(key)
            for bank, queues in enumerate(self.fifo):
                for row, queue in enumerate(queues):
                    while queue and queue[0].pair_id not in self._pairs:
                        self._discard_queued(bank, row)
            if not self.exploiter_mode and actor is not None and update % self.history_every == 0:
                self.register(actor, update, kind="history")

    def summary(self):
        return self.metrics()

    def _sampling_metrics(self):
        if not self.balanced:
            return {}
        return self._freshness() if self._traffic or not self._last_traffic else self._last_traffic

    def metrics(self) -> dict:
        with self.lock:
            tot = sum((v for v in self._stat.values()), np.zeros(2, np.float64))
            stot = sum((v for v in self._sharp_stat.values()), np.zeros(2, np.float64))
            an = self._arch_stat[:, :, 0].sum(axis=1)
            ap = self._arch_stat[:, :, 1].sum(axis=1)
            valid_a = an >= 10.0
            if np.count_nonzero(valid_a) >= 2:
                wrs = ap[valid_a] / an[valid_a]
                arch_gap = float(wrs.max() - wrs.min())
            else:
                arch_gap = None
            ex_cnt = sum(1 for i in self.pool if self.snapshots[i].get("kind") == "exploiter")
            ms_cnt = sum(1 for i in self.pool if self.snapshots[i].get("milestone"))
            return dict(
                max_fifo_len=max(len(q) for queues in self.fifo for q in queues),
                pending_pairs=len(self._pairs),
                oldest_pair_age=max((self.update-p.created for p in self._pairs.values()), default=0),
                expired_pairs=self._counts["expired_pairs"],
                pool_size=len(self.pool),
                exploiter_count=ex_cnt,
                milestone_count=ms_cnt,
                clean_pairs=int(self._counts["clean_pairs"]),
                sp_pairs=int(self._counts["sp_pairs"]),
                pfsp_pairs=int(self._counts["pfsp_pairs"]),
                fault_pairs=int(self._counts["fault_pairs"]),
                normal_pairs=int(tot[0]),
                normal_score=float(tot[1] / max(1.0, tot[0])),
                sharp_pairs=int(stot[0]),
                sharp_score=None if stot[0] < 1.0 else float(stot[1] / stot[0]),
                arch_gap=arch_gap,
                # Effective pair mass after the same .995 decay as arch_gap.
                deck_wr={name:float(ap[i]/an[i]) if an[i] else None for i,name in enumerate(CLASSIC6)}
                        if self.deck_pool=="classic6" else None,
                deck_pairs={name:float(an[i]) for i,name in enumerate(CLASSIC6)}
                           if self.deck_pool=="classic6" else None,
                **(dict(admitted_ids=[r['id'] for r in self.admissions]) if self.opponent_manifest else {}),
                **self._sampling_metrics(),
            )

    def state_dict(self) -> dict:
        with self.lock:
            return dict(
                **(dict(admissions=deepcopy(self.admissions)) if self.opponent_manifest else {}),
                schema=2, deck_pool=self.deck_pool, seed=self.seed,
                envs_per_chip=self.envs_per_chip, history_every=self.history_every,
                sharp_frac=self.sharp_frac, adaptive_decks=self.adaptive_decks,
                exploiter_mode=self.exploiter_mode,
                update=self.update, frames=self.frames,
                next_pair_id=self.next_pair_id, next_oid=self.next_oid,
                rng=deepcopy(self.rng.bit_generator.state),
                **(dict(balanced=dict(rng=deepcopy(self.opp_rng.bit_generator.state),cursor=self._quota,
                                      cache=dict(self._history_cache),last=deepcopy(self._sampling_metrics())))
                   if self.balanced else {}),
                pool=list(self.pool),
                snapshots={k: dict(v, actor=dict(v["actor"])) for k, v in self.snapshots.items()},
                stats={k: v.copy() for k, v in self._stat.items()},
                sharp_stats={k: v.copy() for k, v in self._sharp_stat.items()},
                arch_stat=self._arch_stat.copy(),
                counts=dict(self._counts),
                deck_sha=deck_manifest()["core_sha256"],
            )

    def load_state_dict(self, state: dict):
        if state.get("schema") not in (1, 2):
            raise ValueError("incompatible league checkpoint schema")
        if self.balanced != ('balanced' in state):
            raise ValueError("opponent sampling mode differs from checkpoint")
        rng = np.random.default_rng(0)
        rng.bit_generator.state = state["rng"]
        with self.lock:
            self._clear_transient()
            self.update, self.frames = int(state["update"]), int(state["frames"])
            self.next_pair_id, self.next_oid = int(state["next_pair_id"]), int(state["next_oid"])
            self.pool = list(state["pool"])
            self.admissions = deepcopy(state.get('admissions',[]))
            snaps = {}
            for k, v in state["snapshots"].items():
                ik = int(k)
                ver = int(v["version"])
                s = dict(v, actor=dict(v["actor"]))
                s.setdefault("kind", "history")
                s.setdefault("milestone", bool(s["kind"] == "history" and ver > 0 and ver % MILESTONE_EVERY == 0))
                snaps[ik] = s
            self.snapshots = snaps
            self._stat = {int(k): np.asarray(v, np.float64).copy() for k, v in state["stats"].items()}
            raw_ss = state.get("sharp_stats") or {}
            self._sharp_stat = {
                ik: np.asarray(raw_ss[k], np.float64).copy() if k in raw_ss else np.zeros(2, np.float64)
                for k, ik in ((k, int(k)) for k in state["snapshots"])
            }
            if "arch_stat" in state and np.asarray(state["arch_stat"]).shape == (8, 8, 2):
                self._arch_stat = np.asarray(state["arch_stat"], np.float64).copy()
            else:
                self._arch_stat = np.zeros((8, 8, 2), np.float64)
            self._counts = Counter(state["counts"])
            self.rng = rng
            if self.balanced:
                saved = state['balanced']
                self.opp_rng.bit_generator.state = saved['rng']
                self._quota = saved['cursor']
                self._history_cache = dict(saved['cache'])
                self._traffic.clear()
                self._last_traffic = deepcopy(saved['last'])
