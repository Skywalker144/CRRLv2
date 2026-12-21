"""Versioned, stateless counter streams in physical-seat coordinates."""
from __future__ import annotations

import numpy as np
import torch

RNG_VERSION = "splitmix64-physical-seat-v1"
_ACTION = 0x414354
_DROP = 0x44524F50
_PROBE = 0x50524F4245
_U = np.uint64


def _mix(x):
    # All arithmetic is explicitly modulo 2**64, including scalar keys.
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=_U) + _U(0x9E3779B97F4A7C15)
        z = (z ^ (z >> _U(30))) * _U(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> _U(27))) * _U(0x94D049BB133111EB)
        return z ^ (z >> _U(31))


def _derive(seed, *fields):
    x = _mix(_U(int(seed) & ((1 << 64) - 1)))
    for field in fields:
        x = _mix(x ^ np.asarray(field, dtype=_U))
    return x


def first_sides(e, self_play=None):
    """Physical player occupying the logical first seat, chip-major."""
    if e <= 0 or e % 2:
        raise ValueError("E must be positive and even")
    j = np.arange(e)
    s = e//2 if self_play is None else self_play
    return np.tile(np.where(j < s, 0, (j - s) & 1).astype(np.uint8), 4)


def card_caps(e):
    if e <= 0 or e % 2:
        raise ValueError("E must be positive and even")
    return tuple(sorted({max(1, 8 * e // d) for d in (16, 8, 4, 2, 1)}))


def _base(seed, bank, e, purpose, self_play=None):
    # [chip, logical side, row]. The random field itself uses physical side.
    side = first_sides(e,self_play).reshape(4, 1, e) ^ np.arange(2, dtype=_U)[None, :, None]
    return _derive(seed, purpose, bank, np.arange(4)[:, None, None],
                   np.arange(e)[None, None, :], side)


def action_keys(seed, bank, episode, decision, self_play=None):
    """[C,2E,3,2] uint32. Each head consumes a distinct Threefry key."""
    e = episode.shape[-1]
    x = _mix(_base(seed, bank, e, _ACTION,self_play) ^ np.asarray(episode[:, None], _U))
    x = _mix(x ^ np.asarray(decision[:, None], _U))
    x = _mix(x[..., None] ^ np.arange(3, dtype=_U)).reshape(4, 2 * e, 3)
    return np.stack((x >> _U(32), x), axis=-1).astype(np.uint32)


def _unit(words):
    return (words >> _U(11)).astype(np.float64) * (2.0 ** -53)


def drop_bits(seed, bank, e, clock, rate, self_play=None):
    """The next observation's episode is unknown until step returns.

    Its persisted monotone clock is known in advance, even for auto-resets.
    """
    if clock < 0 or not 0 <= rate <= 1:
        raise ValueError("invalid clock or drop rate")
    logical = _unit(_mix(_base(seed, bank, e, _DROP,self_play) ^ _U(clock))) < rate
    logical[:, 1, (e//2 if self_play is None else self_play):] = False
    p = first_sides(e,self_play)
    mask = logical.swapaxes(1, 2).reshape(-1, 2)
    return np.where(p[:, None], mask[:, ::-1], mask).astype(np.uint8)


def probe_keys(seed, bank, episode, decision):
    e = episode.shape[-1]
    x = _mix(_base(seed, bank, e, _PROBE) ^ np.asarray(episode[:, None], _U))
    x = _mix(x ^ np.asarray(decision[:, None], _U))
    return _unit(_mix(x[..., None] ^ np.arange(3, dtype=_U))).reshape(4, 2 * e, 3)


def threefry(keys, n):
    """Threefry2x32-20. Partitionable row-major counters (hi, lo)."""
    k0, k1 = keys.view(torch.int32).unbind(-1)
    ks = (k0[:, None], k1[:, None], (k0 ^ k1 ^ 0x1BD11BDA)[:, None])
    x, y = ks[0], ks[1]+torch.arange(n, dtype=torch.int32, device=keys.device)
    rotations = (13, 15, 26, 6), (17, 29, 16, 24)
    for i in range(5):
        for r in rotations[i % 2]:
            x = x+y
            y = x ^ ((y << r) | ((y >> (32-r)) & ((1 << r)-1)))
        x, y = x+ks[(i+1) % 3], y+ks[(i+2) % 3]+i+1
    return x, y


def _categorical(keys, lp):
    hi, lo = threefry(keys, lp.size(1))
    uniform = (((hi ^ lo) >> 9) & 0x7fffff).float()*(2.**-23)
    gumbel = -torch.log(-uniform.clamp_min(torch.finfo(torch.float32).tiny).log())
    return (lp+gumbel).argmax(-1)


def sharpen(act, tile, temperature):
    if temperature == 1.:
        return act, tile
    if temperature <= 0:
        raise ValueError(temperature)
    opt = act[:, 1:]
    scaled = opt/temperature
    shifted = scaled-scaled.logsumexp(-1, True)+opt.logsumexp(-1, True)
    return (torch.cat((act[:, :1], torch.where(opt > -1.e8, shifted, -1.e9)), -1),
            torch.where(tile > -1.e8, tile/temperature, -1.e9))


def sample(act, tile, keys):
    """Apex already masked illegal logits and installed the all-invalid dummy."""
    lp = act.float().log_softmax(-1)
    slot = _categorical(keys[:, 0], lp)
    rows = torch.arange(len(slot), device=slot.device)
    conditional = tile[rows, (slot-1).clamp(0, 3)].float().log_softmax(-1)
    cell = _categorical(keys[:, 1], conditional)
    card = (slot >= 1) & (slot <= 4)
    actions = torch.stack((slot, torch.where(card, cell, 0)), -1).int()
    logp = torch.stack((lp[rows, slot], torch.where(card, conditional[rows, cell], 0.)), -1)
    return actions, logp
