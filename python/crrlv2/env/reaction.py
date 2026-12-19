"""One simultaneous pre-submit observation per bank, owned across buffer reuse."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    packed: np.ndarray
    oracle: object  # dense NumPy in evaluation, already expanded CUDA tensor in rollout


class Reaction:
    """Called once per decision, before either side submits. Only D20 + 5 uses this."""
    def __init__(self):
        self.previous = None

    def push(self, packed, oracle):
        # step_v4(k-1) returned the current state (or a fresh opening). Save it
        # for k+1, not k. Never keep a view into a reusable native output.
        old = self.previous
        self.previous = Frame(packed.copy(), oracle.copy() if isinstance(oracle, np.ndarray) else oracle)
        reset = packed[:, 177] == 0
        if old is None:
            old = Frame(np.zeros_like(packed), None if oracle is None else oracle * 0)
            reset[:] = True
        if reset.any():
            # A blank WAIT-only frame. No old episode, hand, masks or Oracle.
            old.packed[reset] = 0
            old.packed[reset, 178] = packed[reset, 178] & (1 << 20)
            old.packed[reset, 192:366] = 0xffffffff
            if old.oracle is not None:
                old.oracle[reset] = 0
        return old


def legal_intents(packed, slots, tiles, *, rows=None):
    """Check sampled non-WAIT intents against the consumed packet only."""
    i = np.arange(len(slots)) if rows is None else rows
    h = (slots - 1).clip(0, 3)
    t = tiles.clip(0, 575)
    legal = (packed[i, 176] >> (slots - 1).clip(0, 5)) & 1
    cell = (packed[i, 104 + 18*h + t//32] >> (t % 32)) & 1
    even = (packed[i, 176] >> (8+h)) & 1
    geometry = (even == 0) | ((t >= 18) & (t % 18 != 0))
    card = geometry & ((packed[i, 1+h] & 65536) != 0) & (tiles == t) & (cell != 0)
    return (slots >= 1) & (slots <= 6) & (legal != 0) & np.where(slots <= 4, card, tiles == 0)


def stale_rejections(eligible, accepted, fault):
    if eligible is None:
        return np.zeros_like(accepted, dtype=bool)
    return eligible & (accepted == 0) & (fault[:, None] == 0)
