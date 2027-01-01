"""Random-phase sampling of both seats. Only clean, completed games enter replay."""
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
    is_self_play: bool
    blocked: bool = False
    saved: list = field(default_factory=list)


_REP_FIELDS = dict(
    u=np.uint32, decision_index=np.uint32, winner=np.int8, steps_to_terminal=np.int32,
    is_self_play=np.bool_,
)


class TerminalReplay:
    """Bounded FIFO of sampled positions with exact final scores for the Critic."""

    def __init__(self, capacity=12288, stride=48, seed=0):
        if capacity < 1 or stride < 1:
            raise ValueError("invalid terminal replay geometry")
        self.capacity = int(capacity)
        self.stride = int(stride)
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
        self_play = ordered(r["is_self_play"])
        ok_step = ordered(valid)
        boundary = np.ones(pos.size, bool)
        boundary[1:] = (episode[1:] != episode[:-1]) | done[:-1]
        boundary[::span] = True
        start = np.flatnonzero(boundary)
        stop = np.r_[start[1:], pos.size]
        slots = list(zip(*np.unravel_index(start // span, (c, 2, e))))
        broken = ~ok_step
        broken[1:] |= (decision[1:] != decision[:-1] + 1) & ~boundary[1:]
        broken[1:] |= (self_play[1:] != self_play[:-1]) & ~boundary[1:]
        blocked = np.logical_or.reduceat(broken, start)
        # The episode ID includes the paired leg. Deriving the same phase on
        # every chunk keeps the grid continuous across bank and update cuts.
        phase = (_unit(_derive(self._seed, 0x525356, episode[start])) * self.stride).astype(np.int64)
        ends = stop - 1
        games = []
        for i, (s, slot) in enumerate(zip(start, slots)):
            game = self._pending.pop(slot, None)
            if game is None or game.episode_id != episode[s]:
                game = _Episode(int(episode[s]), int(decision[s]), bool(self_play[s]))
            if blocked[i] or game.next_decision != decision[s] or game.is_self_play != self_play[s]:
                game.blocked = True
                game.saved.clear()
            blocked[i] = game.blocked
            game.next_decision = int(decision[ends[i]]) + 1
            games.append(game)
            if not done[ends[i]] and stop[i] % span == 0:
                self._pending[slot] = game

        # Fetch just the selected packets in one device transfer. Copy rows
        # individually so a single unfinished game cannot retain a whole batch.
        segment = np.repeat(np.arange(len(start)), stop - start)
        chosen = np.flatnonzero(~blocked[segment] & (decision % self.stride == phase[segment]))
        if len(chosen):
            index = np.unravel_index(pos[chosen], valid.shape)
            packets = paired(index) if callable(paired) else paired[index]
            for i, q, packet in zip(segment[chosen], chosen, packets, strict=True):
                games[i].saved.append(dict(decision_index=decision[q], u=packet.copy()))

        # Commit in completion order (time, chip, row), then decision order.
        closed = np.flatnonzero(done[ends] & ~blocked)
        if not len(closed):
            return 0
        chip, tick, row = np.unravel_index(pos[ends[closed]], valid.shape)
        winners = returns.winner.ravel()
        committed = 0
        for i in closed[np.lexsort((row, chip, tick))]:
            game = games[i]
            if not game.saved:
                continue
            self._allocate()
            end = ends[i]
            winner = winners[pos[end]]
            for sample in game.saved:
                j = self._head
                self._data["u"][j] = sample["u"]
                self._data["decision_index"][j] = sample["decision_index"]
                self._data["steps_to_terminal"][j] = decision[end] - sample["decision_index"]
                self._data["winner"][j] = winner
                self._data["is_self_play"][j] = game.is_self_play
                self._head = (j + 1) % self.capacity
            committed += len(game.saved)
        self._count = min(self.capacity, self._count + committed)
        return committed

    def _draw(self, count, rng):
        offsets = rng.choice(self._count, size=count, replace=False)
        return (self._head - self._count + offsets) % self.capacity

    def state_dict(self):
        order = (np.arange(self._count) + self._head - self._count) % max(self.capacity, 1)
        # Keep in-flight packets separate from the drawable FIFO. Flatten them
        # into a single numeric block rather than thousands of checkpoint leaves.
        games, packets, decisions = [], [], []
        for slot, game in self._pending.items():
            games.append((slot, game.episode_id, game.next_decision, game.is_self_play,
                          game.blocked, len(game.saved)))
            for sample in game.saved:
                packets.append(sample['u'])
                decisions.append(sample['decision_index'])
        pending = dict(games=games, decisions=np.asarray(decisions, np.int64),
                       packets=np.stack(packets) if packets else None)
        return dict(capacity=self.capacity, stride=self.stride, seed=self._seed,
                    data={k: a[order] for k, a in self._data.items()}, pending=pending)

    def load_state_dict(self, state):
        if (state["capacity"], state.get("stride")) != (self.capacity, self.stride):
            raise ValueError("terminal replay geometry mismatch")
        data = state["data"]
        n = len(data["u"]) if data else 0
        if data:
            self._allocate()
            for k, rows in data.items():
                self._data[k][:n] = rows
        pending = state['pending']
        decisions, packets = pending['decisions'], pending['packets']
        if len(decisions) != (0 if packets is None else len(packets)):
            raise ValueError("Incomplete in-flight replay packets")
        self._pending.clear()
        i = 0
        for slot, episode, next_decision, sp, blocked, count in pending['games']:
            if slot in self._pending or count < 0 or i + count > len(decisions) or (blocked and count):
                raise ValueError("Invalid in-flight replay game")
            saved = [dict(decision_index=decisions[j], u=packets[j].copy()) for j in range(i, i+count)]
            self._pending[slot] = _Episode(episode, next_decision, sp, blocked, saved)
            i += count
        if i != len(decisions):
            raise ValueError("Unassigned in-flight replay packets")
        self._count, self._head, self._seed = n, n % self.capacity, int(state["seed"])


def mix_replay(online, replay: TerminalReplay, seed, *, write_u=True, max_frac=0.05,
               gamma=GAMMA, ramp_samples=4096, self_play_only=True):
    """Mix terminal replay into Critic batches (ramped over the initial samples)."""
    c, t, e = online["valid"].shape
    if not 0 <= max_frac <= .5:
        raise ValueError('Replay fraction must be in [0, 0.5]')
    if ramp_samples < 1:
        raise ValueError("Replay ramp must contain at least one sample")
    if not len(replay) or not max_frac:
        return None
    rng = np.random.default_rng(seed)
    chosen = []
    # Spread the quota over time slices, even when a small pool limits it.
    valid_count = int(online["valid"].sum())
    if not valid_count:
        return None
    rate = min(Fraction(str(max_frac)) * min(len(replay), ramp_samples) / ramp_samples,
               Fraction(len(replay), valid_count))
    numerator, denominator = rate.numerator, rate.denominator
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
    online["y"][idx] = g.astype(np.float32)
    online["win_loss"][idx] = (1 + winner.astype(np.float32)) * .5
    online["win_loss_valid"][idx] = rec["is_self_play"][src] if self_play_only else True
    online["is_replay"][idx] = True
    return idx, src, packets
