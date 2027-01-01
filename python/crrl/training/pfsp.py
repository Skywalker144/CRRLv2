from copy import deepcopy
from itertools import combinations_with_replacement
from math import ceil, floor, gcd

import numpy as np

from ..env.decks import CLASSIC6


MATCHUPS = tuple(combinations_with_replacement(range(len(CLASSIC6)), 2))
MODES = ('uniform', 'hard', 'balanced')


class AdaptiveHistory:
    """Adjust new openings using complete, clean pair scores on the learner's clock."""
    window = 100
    interval = 50
    min_pairs = 100
    max_step = .05

    def __init__(self, initial, low, high):
        if not 0 < low <= initial <= high < 1:
            raise ValueError('Invalid adaptive PFSP bounds')
        self.low, self.high = low, high
        self.fraction = initial
        self.recent = []
        self.current = np.zeros((len(MODES), 2), np.float64)

    def record(self, mode, score):
        self.current[MODES.index(mode)] += (1, score)

    def slots(self, total):
        return min(floor(total*self.high), max(ceil(total*self.low), round(total*self.fraction)))

    def totals(self):
        return sum((values for _, values in self.recent), np.zeros_like(self.current))

    def target(self, totals):
        n, points = totals.sum(axis=0)
        if n < self.min_pairs:
            return None
        return float(min(self.high, max(self.low, .90 - points / n)))

    def commit(self, update):
        self.recent.append((update, self.current))
        self.current = np.zeros_like(self.current)
        self.recent = [(u, x) for u, x in self.recent if u > update - self.window]
        if update >= self.window and update % self.interval == 0:
            target = self.target(self.totals())
            if target is not None:
                self.fraction = float(min(self.fraction + self.max_step,
                                          max(self.fraction - self.max_step, target)))

    def metrics(self):
        def stats(row):
            n, points = row
            return dict(pairs=int(n), score=float(points/n) if n else None)

        totals = self.totals()
        return dict(fraction=self.fraction, target=self.target(totals), **stats(totals.sum(axis=0)),
                    modes={m: stats(x) for m, x in zip(MODES, totals)})

    def state_dict(self):
        return dict(fraction=self.fraction, low=self.low, high=self.high,
                    recent=deepcopy(self.recent), current=self.current.copy())

    def load_state_dict(self, state):
        if ((state['low'], state['high']) != (self.low, self.high)
                or not self.low <= state['fraction'] <= self.high):
            raise ValueError('Incompatible adaptive PFSP bounds')
        self.fraction = state['fraction']
        self.recent = deepcopy(state['recent'])
        self.current = state['current'].copy()


class Classic6Sampler:
    def __init__(self, weights, half_life):
        if len(weights) != 3 or min(weights) < 0 or not sum(weights) or half_life <= 0:
            raise ValueError('Invalid PFSP mix or half-life')
        self.mix = tuple(w // gcd(*weights) for w in weights)
        self.half_life = half_life
        self.remaining = [0, 0, 0]
        self.uniform = []
        self.decks = {}
        self.matchups = {}
        self.last_score = {}

    def add(self, oid):
        self.matchups[oid] = np.zeros((6, 6, 2), np.float64)
        self.last_score[oid] = None

    def retire(self, oid):
        self.matchups.pop(oid)
        self.last_score.pop(oid)
        self.decks.pop(oid, None)
        if oid in self.uniform:
            self.uniform.remove(oid)

    @staticmethod
    def hard_weights(scores):
        return (1-scores)**2

    def opponent(self, rng, pool, win_rate):
        if not sum(self.remaining):
            self.remaining = list(self.mix)
        ticket = rng.integers(sum(self.remaining))
        mode = 0
        while ticket >= self.remaining[mode]:
            ticket -= self.remaining[mode]
            mode += 1
        self.remaining[mode] -= 1
        if mode == 0:
            if not self.uniform:
                self.uniform = rng.permutation(pool).tolist()
            oid = self.uniform.pop()
        else:
            p = np.array([win_rate(i)[0] for i in pool])
            weights = self.hard_weights(p) if mode == 1 else p*(1-p)
            total = weights.sum()
            oid = int(rng.choice(pool, p=weights / total if total else None))
        return oid, MODES[mode]

    def matchup(self, rng, oid):
        if not self.decks.get(oid):
            self.decks[oid] = rng.permutation(len(MATCHUPS)).tolist()
        a, b = MATCHUPS[self.decks[oid].pop()]
        return (a, b) if rng.integers(2) else (b, a)

    def state_dict(self):
        return dict(mix=self.mix, half_life=self.half_life, remaining=list(self.remaining),
                    uniform=list(self.uniform), decks=deepcopy(self.decks),
                    matchups={i: x.copy() for i, x in self.matchups.items()}, last_score=dict(self.last_score))

    def load_state_dict(self, state, pool):
        if (tuple(state['mix']) != self.mix or state['half_life'] != self.half_life
                or state['matchups'].keys() != set(pool) or state['last_score'].keys() != set(pool)
                or not set(state['uniform']) <= set(pool) or not set(state['decks']) <= {-1, *pool}
                or any(x.shape != (6, 6, 2) for x in state['matchups'].values())):
            raise ValueError('Incompatible Classic6 PFSP state')
        self.remaining = list(state['remaining'])
        self.uniform = list(state['uniform'])
        self.decks = deepcopy(state['decks'])
        self.matchups = {i: x.copy() for i, x in state['matchups'].items()}
        self.last_score = dict(state['last_score'])
