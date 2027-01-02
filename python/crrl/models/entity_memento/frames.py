"""Canonical public packets and the two time windows read by the first block."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from ...policy import clicked_hand, decision_flags, legal_masks
from ..recurrent_state import choose
from ..symmetry import even_hands, mirror_tiles

GLOBAL, CARD, SKILL, ACTION, COMMAND, UNIT, PROJECTILE, AREA, EVENT, MEMORY = range(10)
CURRENT, BOTH = 47, 75  # 16 reserved rows plus 47 objects, 4 older clicks and a null key
UNITS, MOVING = 96, 96
BUCKETS = ((23, 43), (31, 59), (CURRENT, BOTH))
_bucket = ContextVar('entity_capacity', default=None)


@contextmanager
def capacity(bucket):
    token = _bucket.set(bucket)
    try:
        yield
    finally:
        _bucket.reset(token)


def elapsed(seconds):
    return seconds.clamp(0, 30).log1p() / math.log(31)


def gather(x, index):
    return x.gather(1, index[..., None].expand(-1, -1, x.shape[-1]))


def fields(*columns):
    return F.pad(torch.stack(columns, -1).float(), (0, 64 - len(columns)))


def unpack_xy(words, flip=None):
    x, y = words & 65535, (words >> 16) & 65535
    if flip is not None:
        x = torch.where(flip[:, None], 18000 - x, x)
    return torch.stack((x, y), -1)


@dataclass
class Frames:
    u: torch.Tensor
    direction: torch.Tensor
    echo: torch.Tensor
    clicked: torch.Tensor
    action_flags: torch.Tensor
    options: torch.Tensor
    legal: torch.Tensor
    even: torch.Tensor

    @classmethod
    def decode(cls, u, echo, direction):
        clicked = clicked_hand(u, echo)
        flags = decision_flags(u, clicked)
        options, mask = legal_masks(u, flags)
        even = even_hands(u)
        legal = choose(direction < 0, mirror_tiles(mask, even), mask)
        return cls(u, direction, echo, clicked, flags, options, legal, even)


@dataclass
class Objects:
    role: torch.Tensor
    raw: torch.Tensor
    valid: torch.Tensor
    history: torch.Tensor
    current: int


def _previous(x, start, shape):
    x = x.unflatten(0, shape)
    return torch.cat((start[:, None], x[:, :-1]), 1).flatten(0, 1), x[:, -1].clone()


def _aligned(records, flip):
    word = records[..., 1]
    x = word & 65535
    records[..., 1] = torch.where(flip[:, None] & (records[..., 0] != 0),
                                  (word & -65536) | (18000 - x), word)


def _physical(raw):
    return raw[:, :1152].reshape(-1, UNITS, 12), raw[:, 1152:].reshape(-1, MOVING, 5)


def _non_tower(units):
    return ((units[..., 0] & 65535) != 0) & ((units[..., 3] & 0xff00) == 0)


def _counts(u):
    a, b = u[..., 189], u[..., 190]
    return (a & 65535) + (a >> 16) + (b & 65535) + (b >> 16)


def graph_bucket(packed, state):
    u = packed.view(torch.int32).reshape(len(state['objects']), -1, 3712)
    n = _counts(u)
    units, moving = _physical(state['objects'])
    start = _non_tower(units).sum(1) + ((moving[..., 0] & 65535) != 0).sum(1)
    if n.size(1) == 1:
        prior = start[:, None]
    else:
        prev = u[:, :-1]
        old = prev[..., 1216:2368].unflatten(-1, (UNITS, 12))
        prior = torch.cat((start[:, None], _non_tower(old).sum(2) + (prev[..., 189] >> 16)), 1)
    a, b = torch.stack((n.amax(), (n + prior).amax())).tolist()
    return next(((x, y) for x, y in BUCKETS if a <= x and b <= y), None)


def _pack(u, raw, prev, keep, flip, state, steps):
    units, moving = _physical(raw)
    old, flight = _physical(prev)
    extra = u[:, 2848:3708].reshape(-1, 172, 5).clone()
    _aligned(extra, flip)
    records = torch.cat((units, F.pad(moving, (0, 7)), F.pad(extra, (0, 7)),
                         old, F.pad(flight, (0, 7))), 1)
    now = (records[:, :364, 0] & 65535) != 0
    before = torch.cat((_non_tower(old), (flight[..., 0] & 65535) != 0), 1) & keep[:, None]
    valid = torch.cat((now, before), 1)
    need = torch.stack((now.sum(1), valid.sum(1))).amax(1)
    bucket = _bucket.get()
    capturing = u.is_cuda and torch.cuda.is_current_stream_capturing()
    if bucket is None and not capturing and steps > 1:
        bucket = graph_bucket(u, state)
    if bucket is not None or capturing:
        curr, total = bucket or BUCKETS[-1]
        torch._assert_async((need[0] <= curr) & (need[1] <= total), 'Entity packet exceeds CUDA graph')
    else:
        n, m = need.tolist()
        curr, total = max(CURRENT, n), max(BOTH, m)
    rank = torch.arange(valid.size(1), device=u.device, dtype=torch.int32)
    ids = (rank + (~valid).int()*valid.size(1)).topk(total, largest=False).indices
    history = ids >= 364
    offset = ids - history * 364
    role = UNIT + (offset >= 96).long() + (offset >= 192).long() + (offset >= 224).long()
    return Objects(role, gather(records, ids), valid.gather(1, ids), history, curr)


def history(obs, dyn, state, reset):
    u, echo = obs.u, obs.echo
    tick = u[:, 177]
    previous, last_tick = _previous(tick, state['screen_tick'], reset.shape)
    keep = ~reset.flatten() & (previous > 0) & (tick == previous + 5)
    flip = obs.direction < 0
    raw = u[:, 1216:2848].clone()
    for items in _physical(raw):
        _aligned(items, flip)
    prev, last = _previous(raw, state['objects'], reset.shape)
    objects = _pack(u, raw, prev, keep, flip, state, reset.size(1))

    hand = dyn[:, 1:5]
    flags = hand[..., 13].int() + 2*hand[..., 15].int() + 4*hand[..., 16].int() + 8*hand[..., 24].int()
    slots = torch.stack(((hand[..., 22]*256).round().int(), flags), -1)
    earlier, last_hand = _previous(slots, state['hand'], reset.shape)
    which = echo[:, :1].long() - 1
    base = gather(earlier, which.clamp(0, 3)).squeeze(1)
    base = base.masked_fill(~(keep[:, None] & (which >= 0) & (which < 4)), 0)
    clicked = torch.cat((echo, base), -1).masked_fill(~keep[:, None], 0)
    tape = torch.cat((state['intents'], clicked.unflatten(0, reset.shape)), 1)
    # A discontinuity invalidates every older record, including the carried prefix.
    run = (~keep).int().view_as(reset).cumsum(1)
    segment = F.pad(run, (4, 0))
    earlier = tape.unfold(1, 4, 1).transpose(-1, -2)
    same = segment.unfold(1, 4, 1)
    past = earlier[:, :-1].masked_fill((same[:, :-1] != run[..., None])[..., None], 0)
    intents = earlier[:, -1].masked_fill((same[:, -1] != run[:, -1:])[..., None], 0)
    nxt = dict(objects=last, screen_tick=last_tick, hand=last_hand, intents=intents.contiguous())
    return objects, torch.cat((clicked[:, None], past.flatten(0, 1)), 1), nxt
