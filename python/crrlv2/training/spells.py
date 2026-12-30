"""Spell telemetry. Never imported by the actor or used to construct training targets."""
from functools import lru_cache

import numpy as np
import torch

from ..env._tables import load_schema_v2
from ..env.schema import Observation


# Group by base card, just like the historical actions.card_counts records.
SUMMONS = {'GoblinBarrel', 'Graveyard'}
HEAVY = {'Fireball', 'Poison', 'Rocket', 'Lightning', 'DarkMagic'}
STRIKES = HEAVY | {'Log', 'BarbLog', 'Zap', 'Arrows', 'Snowball', 'Earthquake',
                   'Tornado', 'Freeze', 'GoblinCurse', 'RoyalDelivery', 'Vines'}
OUTCOMES = ('empty', 'tower', 'unit', 'both')


@lru_cache(maxsize=1)
def spell_groups():
    schema = load_schema_v2()
    return {name: 'summon' if name in SUMMONS else 'heavy' if name in HEAVY else 'utility'
            for i, name in enumerate(schema.card_names) if 1 <= i <= 124 and schema.v2_card_is_spell[i]}


@lru_cache(maxsize=1)
def _indices():
    names = load_schema_v2().card_names
    return np.array([n in SUMMONS for n in names]), np.array([n in STRIKES for n in names])


def non_summons(ids):
    return ~_indices()[0][ids]


def _sample_times(ids, x, y):
    """First impact for areas/projectiles, entire ground path for either barrel/log."""
    props = load_schema_v2().card_field_props
    distance = np.hypot(x - 9000, y - 3000)
    speed = props['spell_flight_speed'][ids]
    throw = props['throw_distance'][ids]
    flight = np.ceil(np.where(throw > 0, throw, distance) / np.maximum(1, speed))
    delay = props['spell_delay_ticks'][ids] + np.where(speed > 0, flight, props['area_first_ticks'][ids])
    start = Observation().command_delay_ticks + delay
    length, roll_speed = props['roll_distance'][ids], props['roll_speed'][ids]
    end = start + np.ceil(length / np.maximum(1, roll_speed))
    # Use the last available pre-impact scene. Looking just after impact
    # would systematically count killed units as misses.
    return start, (start // 5).astype(int), (end // 5).astype(int)


# Six sparse fields plus packed XY for each of the 48 V4 entity groups.
_ENTITIES = 384 + 32 * np.arange(40, 88)
_COLUMNS = np.stack((np.arange(40, 88), np.arange(192, 240), _ENTITIES, _ENTITIES + 4,
                     _ENTITIES + 6, _ENTITIES + 7, _ENTITIES + 31))


def _coverage(packed, chip, time, seat, ids, x, y, elapsed):
    """Read only the submitted seat's sampled scenes. All coordinates are seat-relative."""
    indices = torch.as_tensor(np.stack((chip, time, seat)), device=packed.device)
    columns = torch.as_tensor(_COLUMNS.ravel(), device=packed.device)
    a, b, c = indices[:, :, None]
    words = packed[a, b, c, columns].cpu().numpy().view(np.uint32)
    token, xy, team, kind, tower, air, size = words.reshape(-1, len(_COLUMNS), 48).transpose(1, 0, 2)
    # BF16 lanes f0 (ours), f9 (character), f12 (tower), f14 (air), f63 (radius/2000).
    enemy = ((token & 65536) != 0) & ((team & 65535) == 0) & ((kind >> 16) != 0)
    tx, ty = xy & 65535, xy >> 16
    enemy &= (tx <= 18000) & (ty <= 32000)
    tower = (tower & 65535) != 0
    radius = (size & np.uint32(0xffff0000)).view(np.float32) * 2000
    props = load_schema_v2().card_field_props
    enemy &= ((air & 65535) == 0) | (props['attacks_air'][ids, None] > 0)
    dx, dy = tx - x[:, None], ty - y[:, None]
    reach = props['spell_radius_tiles'][ids, None] * 1000 + radius
    inside = dx**2 + dy**2 <= reach**2
    rolling = props['roll_distance'][ids] > 0
    if rolling.any():
        # Sweep only the path segment traversed before the next sampled scene.
        speed = props['roll_speed'][ids, None]
        distance = props['roll_distance'][ids, None]
        lo = np.clip(elapsed[:, None] * speed, 0, distance)
        hi = np.clip((elapsed[:, None] + 5) * speed, 0, distance)
        depth = props['roll_half_depth'][ids, None] + radius
        strip = (np.abs(dx) <= reach) & (dy >= lo - depth) & (dy <= hi + depth)
        inside[rolling] = strip[rolling]
    covered = inside & enemy
    return (covered & tower).any(1).astype(int) + 2 * (covered & ~tower).any(1)


def estimate_coverage(batch, positions, ids, tiles):
    """Count geometric overlaps, never infer damage. Missing futures are censored."""
    strikes = _indices()[1][ids]
    n = int(strikes.sum())
    result = dict.fromkeys(OUTCOMES, 0)
    result.update(candidates=n, sampled=0, outside_window=0, interrupted=0)
    if not n:
        return result
    chip, time, seat = (i[strikes] for i in positions)
    ids, tiles = ids[strikes], tiles[strikes].astype(np.int64)
    x, y = (tiles % 18) * 1000 + 500, (tiles // 18) * 1000 + 500
    start, first, last = _sample_times(ids, x, y)
    # Interleaved environment banks. A transition mask includes both seats'
    # faults and episode ends, even for a learner in the second seat.
    transitions = batch.transition_mask.cpu().numpy()
    env = seat % transitions.shape[2]
    in_window = time + 2 * last < transitions.shape[1]
    result['outside_window'] = n - int(in_window.sum())
    index = np.flatnonzero(in_window)
    if len(index):
        steps = np.arange(last[index].max())
        rows = time[index, None] + 2 * np.minimum(steps, last[index, None])
        connected = transitions[chip[index, None], rows, env[index, None]]
        index = index[(connected | (steps >= last[index, None])).all(1)]
    result['sampled'] = len(index)
    result['interrupted'] = int(in_window.sum()) - len(index)
    if len(index):
        counts = last[index] - first[index] + 1
        i = np.repeat(index, counts)
        offsets = np.cumsum(counts) - counts
        step = first[i] + np.arange(len(i)) - np.repeat(offsets, counts)
        flags = _coverage(batch.critic_packed, chip[i], time[i] + 2 * step, seat[i],
                          ids[i], x[i], y[i], step * 5 - start[i])
        # One vote per cast even when both categories are covered on different ticks.
        outcomes = np.bitwise_or.reduceat(flags, offsets)
        result.update(zip(OUTCOMES, map(int, np.bincount(outcomes, minlength=4))))
    return result
