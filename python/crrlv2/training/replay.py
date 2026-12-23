"""Upstream per-episode reservoirs, persisted only after clean terminals."""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .rng import _derive, _unit
from ..env.schema import STRIDE_U32

GAMMA = .9998

@dataclass
class _Episode:
    episode_id: int
    next_decision: int
    seen: int = 0
    blocked: bool = False
    saved: list = field(default_factory=list)


_REP_FIELDS = dict(
    u=np.uint32, decision_index=np.uint32, winner=np.int8, steps_to_terminal=np.int16,
)


class TerminalReplay:
    """Bounded FIFO ring of finished mid-game states (2 samples/game, 5% Critic mix)."""

    def __init__(self, capacity=32768, per_episode=2, seed=0):
        if capacity < 1 or not 1 <= per_episode <= 2:
            raise ValueError("invalid terminal reservoir")
        self.capacity = int(capacity)
        self.per_episode = int(min(per_episode, capacity))
        self._seed = int(seed)
        self._pending: dict[tuple[int, int, int], _Episode] = {}
        self._count = self._head = 0
        self._data: dict[str, np.ndarray] = {}

    def __len__(self):
        return self._count

    def _allocate(self):
        if not self._data:
            for k, dt in _REP_FIELDS.items():
                tail = (2, STRIDE_U32) if k == "u" else ()
                self._data[k] = np.empty((self.capacity, *tail), dt)

    def observe(self, r, returns, paired):
        valid = returns.valid
        c, t, e = valid.shape
        span = t // 2
        pos = np.arange(c * t * e).reshape(c, span, 2, e).transpose(0, 2, 3, 1).ravel()

        def ordered(x):
            return np.asarray(x).ravel()[pos]

        episode = ordered(r["episode_id"])
        decision = ordered(r["decision_index"]).astype(np.int64, copy=False)
        done = ordered(r["done"]).astype(bool, copy=False)
        ok_step = ordered(valid)
        boundary = np.ones(pos.size, bool)
        boundary[1:] = (episode[1:] != episode[:-1]) | done[:-1]
        boundary[::span] = True
        start = np.flatnonzero(boundary)
        stop = np.r_[start[1:], pos.size]
        lengths = stop - start
        slots = list(zip(*np.unravel_index(start // span, (c, 2, e))))
        broken = ~ok_step
        broken[1:] |= (decision[1:] != decision[:-1] + 1) & ~boundary[1:]
        blocked = np.logical_or.reduceat(broken, start)
        games, seen = [], np.empty(start.size, np.int64)
        for i, (s, slot) in enumerate(zip(start, slots)):
            game = self._pending.get(slot) if s % span == 0 else None
            if game is None or game.episode_id != episode[s]:
                game = _Episode(int(episode[s]), int(decision[s]))
            if blocked[i] or game.next_decision != decision[s]:
                game.blocked = True
                game.saved.clear()
            blocked[i] = game.blocked
            games.append(game)
            seen[i] = game.seen
        draws = _unit(_derive(self._seed, 0x525356, np.arange(t)[None, :, None] % 2,
                              np.arange(c)[:, None, None], np.arange(e)[None, None, :],
                              r["first_side"], r["episode_id"], r["decision_index"]))
        ix = np.arange(pos.size)
        seg = np.repeat(np.arange(len(start)), lengths)
        age = ix + (seen - start)[seg]
        k = self.per_episode
        take = np.where(age < k, age, (ordered(draws) * (age + 1)).astype(np.int64))
        rep = take < k
        last = np.full((len(start), min(k, int(age.max()) + 1)), -1, np.int64)
        np.maximum.at(last, (seg[rep], take[rep]), ix[rep])
        ends = stop - 1
        # Device-backed rollouts materialize only the final reservoir choices.
        # Preserve the CPU sampling order, including open games spanning updates.
        if callable(paired):
            chosen = last[last >= 0]
            src = np.unravel_index(pos[chosen], valid.shape)
            sampled = paired(src)
            lookup = np.full(len(pos), -1, np.int64)
            lookup[chosen] = np.arange(len(chosen))
            def packet(q):
                return sampled[lookup[q]]
        else:
            def packet(q):
                return paired[np.unravel_index(pos[q], valid.shape)]
        chip, time_i, row = np.unravel_index(pos[ends], valid.shape)
        order = np.lexsort((row, chip, time_i))
        finished = order[done[ends[order]]]
        closed = finished[~blocked[finished]]
        committed = 0
        if len(closed):
            lens = age[ends[closed]] + 1
            grp, cols = np.nonzero(np.arange(last.shape[1]) < lens[:, None])
            n = len(grp)
            self._allocate()
            grp, cols = closed[grp[-self.capacity:]], cols[-self.capacity:]
            dest = (self._head + np.arange(n - len(grp), n)) % self.capacity
            chosen = last[grp, cols]
            fresh = chosen >= 0
            q = chosen[fresh]
            rows = dest[fresh]
            src = np.unravel_index(pos[q], returns.winner.shape)
            self._data["decision_index"][rows] = r["decision_index"][src]
            packets = self._data["u"]
            for dst, take_i in zip(rows, q):
                packets[dst] = packet(take_i)
            for i in np.flatnonzero(~fresh):
                sample = games[grp[i]].saved[cols[i]]
                self._data["decision_index"][dest[i]] = sample["decision_index"]
                packets[dest[i]] = sample["u"]
            term = pos[ends[grp]]
            dt = r["decision_index"].ravel()[term].astype(np.int64) - self._data["decision_index"][dest]
            self._data["winner"][dest] = returns.winner.ravel()[term]
            self._data["steps_to_terminal"][dest] = np.clip(dt, 0, 32767)
            self._head = (self._head + n) % self.capacity
            self._count = min(self.capacity, self._count + n)
            committed = n
        for i in finished:
            self._pending.pop(slots[i], None)
        for i in np.flatnonzero(~done[ends] & (stop % span == 0)):
            end, game = ends[i], games[i]
            game.next_decision = int(decision[end]) + 1
            game.seen += int(lengths[i])
            if not game.blocked:
                for j, q in enumerate(last[i]):
                    if q < 0:
                        continue
                    idx = np.unravel_index(pos[q], valid.shape)
                    di = r["decision_index"][idx]
                    if j == len(game.saved):
                        game.saved.append(dict(decision_index=di, u=packet(q).copy()))
                    else:
                        game.saved[j]["decision_index"] = di
                        game.saved[j]["u"][:] = packet(q)
            self._pending[slots[i]] = game
        return committed

    def _draw(self, count, rng):
        return (self._head - self._count + rng.integers(self._count, size=count)) % self.capacity

    def state_dict(self):
        order = (np.arange(self._count) + self._head - self._count) % max(self.capacity, 1)
        return dict(capacity=self.capacity, per_episode=self.per_episode, seed=self._seed,
                    data={k: a[order] for k, a in self._data.items()})

    def load_state_dict(self, state):
        if (state["capacity"], state["per_episode"]) != (self.capacity, self.per_episode):
            raise ValueError("terminal replay geometry mismatch")
        data = state["data"]
        n = len(data["u"]) if data else 0
        if data:
            self._allocate()
            for k, rows in data.items():
                self._data[k][:n] = rows
        self._pending.clear()
        self._count, self._head, self._seed = n, n % self.capacity, int(state["seed"])


def mix_replay(online, replay: TerminalReplay, seed, critic_k, *, write_u=True, max_frac=0.05, gamma=GAMMA):
    """Mix terminal replay into Critic batches (ramped over first 4096 samples)."""
    c, t, e = online["valid"].shape
    if not 0 <= max_frac <= .5:
        raise ValueError('Replay fraction must be in [0, 0.5]')
    if not len(replay) or not max_frac:
        return None
    rng = np.random.default_rng(seed)
    chosen = []
    # Preserve the exact 1/20 carry and RNG draws at the default, including
    # the reservoir ramp. Reciprocal rounding would map e.g. .4 to .5.
    frac = Fraction(str(max_frac))
    numerator = frac.numerator * min(len(replay), 4096)
    denominator = frac.denominator * 4096
    carry = denominator // 2
    for i in range(t):
        ix = np.flatnonzero(online["valid"][:, i])
        n, carry = divmod(carry + len(ix) * numerator, denominator)
        if n:
            flat = rng.choice(ix, n, replace=False)
            chosen.append((flat // e, np.full(n, i, np.int32), flat % e))
    if not chosen:
        return None
    idx = tuple(np.concatenate(parts) for parts in zip(*chosen))
    src = replay._draw(len(idx[0]), rng)
    rec = replay._data
    dest, packets = online["u"], rec["u"]
    if write_u:
        for slot, draw in zip(zip(*idx), src):
            dest[slot] = packets[draw]
    winner = rec["winner"][src]
    g = winner * (gamma ** rec["steps_to_terminal"][src].astype(np.float64))
    online["y"][idx] = np.clip(g, -1.5, 1.5).astype(np.float32)
    online["gs"][idx] = 0.0
    online["short_valid"][idx] = False
    online["wdl"][idx] = 1 + winner.astype(np.int32)
    online["wdl_valid"][idx] = True
    online["is_replay"][idx] = True
    return idx, src, packets
