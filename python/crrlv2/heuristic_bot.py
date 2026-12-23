"""Fixed, deterministic lane opponent. All inputs are from one consumed public frame."""
from functools import lru_cache
from hashlib import sha256

import numpy as np

from .env.schema import WEIGHTS, PINS

VERSION = 'reactive-lane-v1'
_X = np.arange(576, dtype=np.float32) % 18
_Y = np.arange(576, dtype=np.float32) // 18


class DelayedLane:
    """Remember one decision computed from the previous public packet only."""
    def __init__(self, seats):
        self.last = np.zeros(seats, np.int32)

    def step(self, packed, rows):
        moves = act(packed)
        # The delayed board cannot reflect the most recent submission yet.
        # A blank opening naturally clears the history. Never consume acceptance.
        moves[moves[:, 0] == self.last[rows]] = 0
        self.last[rows] = moves[:, 0]
        return moves


@lru_cache(1)
def _cards():
    path = WEIGHTS / 'card_desc_v4.npy'
    if sha256(path.read_bytes()).hexdigest() != PINS[path]:
        raise ValueError('Public card table mismatch')
    return np.load(path, allow_pickle=False)


def _feature(w, start, end, col):
    bits = w[:, 384+32*start+col//2:384+32*end:32]
    return ((bits >> (16*(col % 2))) << 16).view(np.float32)


def act(packed):
    """Return (slot, tile) in each seat's own coordinates. Ties use wire order."""
    result = np.zeros((len(packed), 2), np.int32)
    rows = np.flatnonzero(packed[:, 176] & 15)
    if not len(rows):
        return result
    w = packed[rows].view(np.uint32)
    i = np.arange(len(w))
    def entity(col):
        return _feature(w, 40, 88, col)
    def hand(col):
        return _feature(w, 1, 5, col)

    pos = w[:, 192:240]
    x = (pos & 65535).astype(np.float32)*.001
    y = (pos >> 16).astype(np.float32)*.001
    visible = ((w[:, 40:88] & 65536) != 0) & (entity(9) > 0)
    own, tower = entity(0) > 0, entity(12) > 0
    hp = np.expm1(10*entity(6))
    damage = np.expm1(10*entity(29))
    friendly = visible & ~tower & own
    enemy = visible & ~own
    threat = enemy & ~tower & (y < 19)
    # Unanswered pressure near the princess towers takes priority over pushing.
    strength = np.sqrt(hp/1000) + np.minimum(1.5, damage/400)
    lane = np.stack((x < 9, x >= 9), axis=1)
    pressure = threat*strength*np.clip((21-y)/10, .25, 1.5)
    net = pressure - .6*friendly*strength*(y < 16)
    danger = (lane*net[:, None]).sum(2)
    support = (lane*(friendly*strength)[:, None]).sum(2)
    defend = danger.max(1) > .45
    side = np.where(defend, danger.argmax(1), support.argmax(1))
    selected = lane[i, side]
    lane_x = np.where(side == 0, 3.5, 14.5)
    attacker = (pressure*selected).argmax(1)
    air = (entity(14)[i, attacker] > 0) & defend
    near = np.clip(y[i, attacker]-2, 6, 13)
    lead = (friendly*selected*y).max(1)
    push = np.where(lead > 0, np.clip(lead-2, 4, 13), 5)

    ids = (w[:, 1:5] & 65535).astype(np.int32)
    ids = np.where(ids == 124, 256+(hand(16) > 0), ids) + 258*(hand(13) > 0)
    desc = _cards()[ids]
    spell, building = desc[:, :, 0] > 0, desc[:, :, 1] > 0
    cost = np.rint(hand(0)*10)
    mana = w[:, 186:187]/10000
    ready = ((w[:, 176:177] >> np.arange(4)) & 1) != 0
    reserve = (mana-cost >= 3) | (mana >= 9.6) | defend[:, None]
    troop = 1 + .1*cost + .6*desc[:, :, 4]
    defense = 2 + .8*building - desc[:, :, 4] - .1*cost - 2*air[:, None]*(desc[:, :, 3] == 0)
    score = np.where(defend[:, None], defense, troop - 1.5*building)
    tx = np.where(building, (8+2*side)[:, None], lane_x[:, None])
    ty = np.where(building, 11, np.where(defend, near, push)[:, None])

    # Only score legal spells and visible target centres. No board-sized
    # spell-by-entity tensor and no simulator, Oracle or enemy hand information.
    a, b = np.nonzero(ready & spell)
    if len(a):
        d = desc[a, b]
        dist2 = (x[a, :, None]-x[a, None, :])**2 + (y[a, :, None]-y[a, None, :])**2
        hit = dist2 <= np.maximum(d[:, 5], 1.5)[:, None, None]**2
        value = np.where(tower[a], .7 + 10*(hp[a] <= 1000*d[:, 7:8]),
                         .85+np.minimum(strength[a], 2))
        targets = enemy[a] & ((entity(14)[a] == 0) | (d[:, 3:4] > 0))
        utility = (hit*(value*targets)[:, None]).sum(2)
        utility = np.where(targets, utility, -100)
        centre = utility.argmax(1)
        best = utility.max(1)-.5*cost[a, b]
        score[a, b] = np.where(d[:, 17] > 0, -1, best)
        tx[a, b], ty[a, b] = x[a, centre], y[a, centre]

    score = np.where(ready & reserve, score, -np.inf)
    slot = score.argmax(1)
    play = (score[i, slot] > 0) | ((mana[:, 0] >= 9.6) & ready.any(1))
    # Nearest legal tile to the requested point, with even-footprint centres.
    words = w[:, 104:176].reshape(-1, 4, 18)[i, slot]
    legal = np.unpackbits(words.view(np.uint8), axis=1, bitorder='little')
    offset = .5*(1-hand(5)[i, slot, None])
    error = (_X+offset-tx[i, slot, None])**2 + (_Y+offset-ty[i, slot, None])**2
    tile = np.where(legal, error, np.inf).argmin(1)
    result[rows[play]] = np.stack((slot[play]+1, tile[play]), axis=1)
    return result
