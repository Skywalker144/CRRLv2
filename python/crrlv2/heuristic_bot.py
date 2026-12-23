"""Reactive lane opponent for delayed Strict-S0 packets. All coordinates are seat-relative."""
from functools import lru_cache
from hashlib import sha256

import numpy as np

from .env._tables import load_schema_v2
from .env.schema import PINS, TABLES, WEIGHTS

VERSION = 'reactive-lane-v2'
_X = np.arange(576, dtype=np.float32) % 18
_Y = np.arange(576, dtype=np.float32) // 18
# Strict projectile token = 1021 + public projectile row (barrel and its two variants).
_BARRELS = (1168, 1201, 1202)


@lru_cache(1)
def _cards():
    path = WEIGHTS / 'card_desc_v4.npy'
    if sha256(path.read_bytes()).hexdigest() != PINS[path]:
        raise ValueError('Public card table mismatch')
    schema = load_schema_v2()
    if schema.bin_sha256 != PINS[TABLES]:
        raise ValueError('Public card vocabulary mismatch')
    names = np.asarray(schema.card_names)[schema.v2_card_to_base]

    # Roles that range, damage and movement class alone do not distinguish.
    def role(group):
        return np.isin(names, group.split())

    roles = np.stack((
        role('Xbow Mortar'), role('GoblinBarrel Miner GoblinDrill Graveyard'),
        role('Golem LavaHound Pekka Giant ElectroGiant GoblinGiant'),
        role('HogRider BattleRam Balloon RamRider RoyalHogs Wallbreakers RoyalGiant SkeletonBalloon'),
        role('Princess'), role('Log BarbLog Arrows Fireball'), role('Snowball Zap'),
    ))
    return np.load(path, allow_pickle=False), roles


def _feature(w, start, end, col):
    bits = w[:, 384+32*start+col//2:384+32*end:32]
    return ((bits >> (16*(col % 2))) << 16).view(np.float32)


class DelayedLane:
    """One submission and one public motion sample per physical seat, owned by this match."""
    def __init__(self, seats):
        self.played = np.zeros(seats, bool)
        self.kind = np.zeros((seats, 42), np.uint32)
        self.pos = np.zeros_like(self.kind)

    def reset(self, rows):
        self.played[rows] = False
        self.kind[rows] = self.pos[rows] = 0

    def step(self, packed, rows):
        w = packed.view(np.uint32)
        if not (w[:, 178] & (1 << 20)).all():
            raise ValueError('Heuristic requires native Strict Human-S0')
        # Slot order changes with position. Exclude invisible/untargetable units
        # from both snapshots, even when a coordinate remains in the wire format.
        valid = (w[:, 46:88] & 65536) != 0
        unit = valid & (_feature(w, 46, 88, 9) > 0) & (_feature(w, 46, 88, 22) == 0)
        own = _feature(w, 46, 88, 0) > 0
        enemy = unit & ~own
        # The next packet still predates our submission. Then w185 reports the
        # public command queue and w186 already discounts committed elixir.
        moves = np.zeros((len(w), 2), np.int32)
        active = np.flatnonzero(((w[:, 176] & 15) != 0) & ~self.played[rows] & (w[:, 185] == 0))
        if len(active):
            idx = rows[active]
            moves[active] = _decide(w[active], enemy[active], (unit & own)[active],
                                    self.kind[idx], self.pos[idx])
        self.played[rows] = moves[:, 0] != 0
        self.kind[rows] = np.where(enemy, w[:, 46:88] & 65535, 0)
        self.pos[rows] = np.where(enemy, w[:, 198:240], 0)
        return moves


def act(packed):
    """Stateless entry point for a single public observation."""
    return DelayedLane(len(packed)).step(packed, np.arange(len(packed)))


def _motion(kind, enemy, xy, old_kind, old_xy):
    """Estimate displacement per decision by proximity within the same visible type."""
    dx = np.zeros(xy.shape, np.float32)
    dy = np.zeros_like(dx)
    i, j = np.nonzero(enemy)
    if len(i):
        here, prev = xy[i, j, None], old_xy[i]
        vx = (here & 65535).astype(np.int32) - (prev & 65535).astype(np.int32)
        vy = (here >> 16).astype(np.int32) - (prev >> 16).astype(np.int32)
        # Squared distances in milli-tiles. A distant namesake (or a new
        # spawn without a plausible predecessor) receives no extrapolation.
        dist = np.where(old_kind[i] == kind[i, j, None], vx*vx + vy*vy, 2_000_000)
        k = np.arange(len(i)), dist.argmin(1)
        scale = (dist[k] < 1_500_000) * .001
        dx[i, j], dy[i, j] = vx[k]*scale, vy[k]*scale
    return dx, dy


class _Board:
    """Transient, visible non-tower units in tile coordinates, shape [seats, 42]."""
    def __init__(self, w, enemy, ally, old_kind, old_xy):
        def unit(c):
            return _feature(w, 46, 88, c)

        def amount(c):
            return np.expm1(10*np.where(enemy | ally, unit(c), 0))

        valid = (w[:, 46:88] & 65536) != 0
        projectile = valid & (unit(10) > 0) & (unit(0) == 0) & (unit(22) == 0)
        kind = w[:, 46:88] & 65535
        self.barrel = projectile & np.isin(kind, _BARRELS)
        xy = np.where(enemy | ally | self.barrel, w[:, 198:240], 0)
        self.x, self.y = (xy & 65535)*.001, (xy >> 16)*.001
        self.vx, self.vy = _motion(kind, enemy, xy, old_kind, old_xy)
        self.lanes = np.stack((self.x < 9, self.x >= 9), 1)
        self.enemy, self.ally = enemy, ally
        self.hp = amount(6) + amount(8)
        self.power = np.sqrt(self.hp/1000) + np.minimum(1.5, amount(29)/400)
        self.structure, self.air, self.hunter = unit(13) > 0, unit(14) > 0, unit(35) > 0
        self.siege = enemy & self.structure & (unit(30) > .8) & (self.y <= 19.5)

    def by_lane(self, weight):
        return (self.lanes * weight[:, None]).sum(2)


def _clusters(board, cast, desc, cost, goal, goal_y, score, tx, ty):
    """Score sparse enemy-centred casts at predicted impact, including tower overlap."""
    i, j = np.nonzero(cast & (board.enemy.sum(1, keepdims=True) >= 2))
    if not len(i):
        return
    d = desc[i, j]
    targets = board.enemy[i] & (~board.air[i] | (d[:, 3:4] > 0))
    # Five decision intervals from sight to execution, then windup and flight.
    flight = np.hypot(board.x[i]-9, board.y[i]-3) / (5*np.maximum(.01, d[:, 9:10]))
    lead = 5 + d[:, 10:11]/5 + np.where(d[:, 9:10] > 0, flight, 0)
    px = board.x[i] + np.clip(lead*board.vx[i], -3, 3)
    py = board.y[i] + np.clip(lead*board.vy[i], -5, 3)
    a, b = np.nonzero(targets)
    cx, cy = px[a, b], py[a, b]
    hit = (px[a]-cx[:, None])**2 + (py[a]-cy[:, None])**2 <= (d[a, 5:6]+.35)**2
    hit &= targets[a]
    value = np.minimum(1, d[:, 6:7]*1000/np.maximum(1, board.hp[i])) * (board.power[i]+.55)
    overlap = np.hypot(cx-goal[i[a], 0], cy-goal_y[i[a], 0]) <= d[a, 5]+1
    gain = (value[a]*hit).sum(1) + overlap*d[a, 7]*4 - .55*cost[i[a], j[a]]
    reachable = (d[a, 23] > 0) | (cy <= 14.5 + d[a, 12])
    # Require three targets including a possible tower. The extra margin
    # avoids trading a whole spell for a few cheap, already dying bodies.
    worth = hit.sum(1) + overlap >= 3
    utility = np.zeros_like(px)
    utility[a, b] = np.where(reachable & worth & (gain > 4), gain, 0)
    best = np.arange(len(i)), utility.argmax(1)
    use = utility[best] > 0
    index = i[use], j[use]
    score[index] = 6 + utility[best][use]
    tx[index] = px[best][use]
    ty[index] = np.where(d[:, 11] > 0, np.clip(py[best]-3, 0, 14.5), py[best])[use]


def _defend(b, eligible, puller, anti_air, desc, cost):
    a = np.arange(len(cost))
    ranged, splash = desc[:, :, 19] >= 4, desc[:, :, 5] > 0
    threat = b.enemy & ((~b.structure & (b.y < 18 + 2*b.hunter)) | b.siege)
    # Pull early, meet melee threats at contact, keep shooters behind the fight.
    danger = threat*(b.power + 1.1*b.hunter + 2*b.siege)*np.clip((23-b.y)/11, .55, 1.7)
    net = b.by_lane(danger - .8*b.ally*b.power*(b.y < 16))
    lane = net.argmax(1)
    targets = b.lanes[a, lane] & threat
    front = (b.lanes[a, lane]*danger).argmax(1)

    def at(z):
        return z[a, front, None]

    defend = net.max(1, keepdims=True) > 1.6
    pull = (targets & b.hunter & (b.y > 9)).any(1, keepdims=True)
    aerial = (targets & b.air & (b.hp > 150)).any(1, keepdims=True)
    mass = targets.sum(1, keepdims=True) >= 3
    close = at(b.y) + np.clip(5*at(b.vy), -3, 0)
    defence = 7 + 4*pull*puller + 1.4*mass*splash + .6*ranged + .14*cost
    defence += 1.4*((cost >= 4) & (at(b.hp) > 1400)) - 1.65*puller
    use = defend & eligible & (~aerial | anti_air | (pull & puller))
    tx = np.where(puller | ranged, (7+3*lane)[:, None], at(b.x))
    ty = np.where(puller, 11, np.clip(close-np.where(ranged, 6, 1), 5, 14))
    return use, defence, tx, ty


def _decide(w, enemy, ally, old_kind, old_xy):
    table, roles = _cards()
    ids = w[:, 1:5] & 65535
    siege, direct, heavy, rush, princess, early, late = roles[:, ids]
    # pack_v4.hpp Card::descriptor selects the Merge Maiden form and
    # the mirrored level independently of the public base-card role.
    form = np.where(ids == 124, 256+(_feature(w, 1, 5, 16) > 0), ids)
    desc = table[form + 258*(_feature(w, 1, 5, 13) > 0)]
    spell, building, anti_air, hunter = (desc[:, :, k] > 0 for k in (0, 1, 3, 4))
    cost = np.rint(_feature(w, 1, 5, 0)*10)
    ready = ((w[:, 176:177] >> np.arange(4)) & 1) != 0
    mana = w[:, 186:187] / 10000
    a = np.arange(len(w))
    b = _Board(w, enemy, ally, old_kind, old_xy)
    puller = building & ~siege & ~direct
    eligible = ~(hunter | siege | spell | direct)
    use, defence, tx, ty = _defend(b, eligible, puller, anti_air, desc, cost)

    # Prefer a wounded tower and surviving allies. Punish a distant tank across the river.
    towers = w[:, 182:185].astype(np.float32)
    support = b.by_lane(ally*~b.structure*(b.y >= 9)*b.power)
    invest = b.by_lane(enemy*(b.y > 21)*(b.hp > 2200)*~b.structure)
    priority = towers[:, :2] - 280*support + 800*invest
    attack = np.where(towers[:, :2] > 0, priority, np.inf).argmin(1)
    push = support[a, attack, None] > .8
    king = (towers[:, 2] < towers[a, attack]) | (towers[a, attack] == 0)
    goal = np.where(king, 9, 3.5+11*attack)[:, None]
    goal_y = np.where(king, 29, 25.5)[:, None]
    wincon = direct | siege | rush
    attack_score = 1.5 + .12*cost + 3*wincon + 2.6*heavy + .85*princess + .5*hunter
    attack_score += 2*push*((desc[:, :, 19] >= 3) | anti_air)
    punish = invest.max(1, keepdims=True) > 0
    # Keep three elixir for defence, two behind a surviving push. Start a
    # slow build from the back only when nearly full.
    commit = ((mana >= 9.25) | (push & (mana >= cost+2)) |
              (wincon & (mana >= cost+3) & (punish | (cost >= 5) | (mana >= 9))))
    attack_score = np.where(commit & (~spell | direct) & ~puller, attack_score, 0)
    sx = np.where(puller, 7+3*attack[:, None], goal)
    sy = np.where(push | rush | princess, 14.5, np.where(heavy, 2, 3))
    sy = np.where(direct, goal_y, np.where(siege, 13, np.where(puller, 10, sy)))
    score = np.where(use, defence, attack_score)
    tx, ty = np.where(use, tx, sx), np.where(use, ty, sy)

    # Save elixir for real threats. Only cycle a utility card near the cap.
    cycle = (mana >= 9.65) & (score == 0)
    score = np.where(cycle, 1-.08*cost, score)
    buff = desc[:, :, 17] > 0
    tx = np.where(cycle & spell, goal, tx)
    ty = np.where(cycle & spell, np.where(buff, 14, goal_y), ty)
    damage = spell & (desc[:, :, 6] > 0) & ~buff
    _clusters(b, ready & damage, desc, cost, goal, goal_y, score, tx, ty)

    # Siege outranges the tower. Use actual visible siege coordinates.
    stop = b.siege.any(1, keepdims=True) & damage & (desc[:, :, 8] >= .6)
    target = a, b.siege.argmax(1), None
    score = np.where(stop, 12, score)
    tx, ty = np.where(stop, b.x[target], tx), np.where(stop, b.y[target], ty)

    # The projectile is public but its aim isn't. Time a lane intercept by flight progress.
    barrel_y = np.where(b.barrel & (b.y > 7), b.y, np.inf)
    nearest = barrel_y.min(1, keepdims=True)
    bx = np.where(b.x[a, barrel_y.argmin(1)] < 9, 3.5, 14.5)[:, None]
    counter = (early & (nearest < 18)) | (late & (nearest < 11))
    score = np.where(counter, 14-.2*cost, score)
    tx, ty = np.where(counter, bx, tx), np.where(counter, np.where(desc[:, :, 11] > 0, 4, 6), ty)

    # Use nominal crown damage to finish a low tower, even in the other lane.
    hp_left = np.where(towers > 0, towers, np.inf)
    weak = hp_left.argmin(1)
    lethal = damage & (desc[:, :, 7]*1000 >= hp_left[a, weak, None]) & (desc[:, :, 23] > 0)
    score = np.where(lethal, 25-cost, score)
    tx = np.where(lethal, np.where(weak == 2, 9, 3.5+11*weak)[:, None], tx)
    ty = np.where(lethal, np.where(weak == 2, 29, 25.5)[:, None], ty)

    return _place(w, np.where(ready, score, -np.inf), tx, ty)


def _place(w, score, tx, ty):
    """Project only chosen plays onto their delayed masks, including even footprints."""
    a = np.arange(len(w))
    slot = score.argmax(1)
    play = np.flatnonzero(score[a, slot] > 0)
    moves = np.zeros((len(w), 2), np.int32)
    if len(play):
        k = play, slot[play]
        words = w[:, 104:176].reshape(-1, 4, 18)[k]
        legal = np.unpackbits(words.view(np.uint8), axis=1, bitorder='little')
        even = (w[play, 176] >> (8+slot[play])) & 1
        offset = .5*(1-even[:, None])
        error = (_X+offset-tx[k][:, None])**2 + (_Y+offset-ty[k][:, None])**2
        moves[play, 0] = slot[play]+1
        moves[play, 1] = np.where(legal, error, np.inf).argmin(1)
    return moves
