"""Tile centres, even-footprint boundaries and the arena's horizontal reflection."""
from operator import index

import numpy as np


def tile(x, y, even=False):
    x, y = index(x), index(y)
    if not (int(bool(even)) <= x < 18 and int(bool(even)) <= y < 32):
        raise ValueError('Invalid self tile')
    return y*18 + x


def rotate(seat, x, y):
    if seat not in (0, 1) or not (0 <= x <= 18000 and 0 <= y <= 32000):
        raise ValueError('Invalid seat or arena point')
    return (18000-x, 32000-y) if seat else (x, y)


def to_world(seat, tid, even=False):
    y, x = divmod(index(tid), 18)
    tile(x, y, even)
    shift = 0 if even else 500
    return rotate(seat, x*1000+shift, y*1000+shift)


def from_world(seat, wx, wy, even=False):
    x, y = rotate(seat, index(wx), index(wy))
    shift = 0 if even else 500
    if x % 1000 != shift or y % 1000 != shift:
        raise ValueError('Point is off grid')
    return tile(x//1000, y//1000, even)


def mirror(tid, even=False):
    y, x = divmod(index(tid), 18)
    tile(x, y, even)
    return tile((18 if even else 17)-x, y, even)


def mirror_world(x, y):
    rotate(0, x, y)
    return 18000-x, y


def offset(seat, even):
    return (1-seat, seat) if even else (0, 0)


def ui_mask(w, seat):
    raw = np.unpackbits(w[104:176].view(np.uint8), bitorder='little').reshape(4, 32, 18)
    result = np.zeros_like(raw, dtype=bool)
    for i in range(4):
        if int(w[176]) & (1 << i) and int(w[1+i]) & 65536:
            even = bool(int(w[176]) & (256 << i))
            dx, dy = offset(seat, even)
            if even:
                raw[i, 0, :] = raw[i, :, 0] = 0
            result[i, :32-dy, :18-dx] = raw[i, dy:, dx:]
    return result


def tile_and_world(seat, even, col, row):
    dx, dy = offset(seat, even)
    tid = tile(col+dx, row+dy, even)
    return tid, *to_world(seat, tid, even)
