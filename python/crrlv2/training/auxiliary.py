"""Training labels on the same bank-local clock as the delayed public frame."""
import numpy as np
import torch

from ..env._tables import load_schema_v2
from ..env.schema import STRIDE_U32, OPENING_TICKS


BELIEFS = frozenset(("opp_deck", "opp_cycle", "opp_elixir"))
AUX_WEIGHT_KEYS = {k: f"{k}_weight" for k in BELIEFS} | {"value": "actor_value_weight"}
AUX_TASKS = frozenset(AUX_WEIGHT_KEYS)
_CARDS = 124
_MIRROR = 123
_PRESENT = 1 << 16


def _field(words, token, column):
    """Read a BF16 field, optionally from several consecutive tokens."""
    cells = words[..., 384:].reshape(*words.shape[:-1], 104, 32)
    bits = cells[..., token, column // 2]
    bits = bits & np.uint32(0xffff0000) if column % 2 else bits << np.uint32(16)
    return bits.view(np.float32)


class BeliefDelay:
    """One compact record per learner seat, separate from policy inputs.

    Columns 0:8 store the opponent's eight base IDs, 8:16 the observed-time
    hand and queue base IDs (0 for a gap), 16 the continuous elixir, and 17
    a presence bit. The cache stays with this bank across rollout boundaries.
    """
    WIDTH = 18

    def __init__(self, rows, tasks=BELIEFS):
        self.previous = np.zeros((4, rows, self.WIDTH), np.float32)
        self.tasks = BELIEFS.intersection(tasks)
        if "opp_cycle" in self.tasks:
            self.base = load_schema_v2().v2_card_to_base

    def reset(self, mask):
        # Logical seats are E first, S self-play seconds, E-S frozen seconds.
        e = mask.shape[1]
        if mask.any():
            self.previous[:, :e][mask] = 0
            self.previous[:, e:][mask[:, :self.previous.shape[1] - e]] = 0

    def push(self, packed, dst):
        full = packed.reshape(4, -1, STRIDE_U32)
        e, rows = full.shape[1] // 2, self.previous.shape[1]
        self.reset(full[:, :e, 177] == OPENING_TICKS)
        dst[...] = self.previous
        u = full[:, :rows]
        valid = (u[..., 100] & _PRESENT) != 0
        if self.tasks & {"opp_deck", "opp_cycle"}:
            # Token 23 describes the owner of its own packet. Exchange only
            # those compact fields, never the complete pair of packets.
            words = full[..., 384+32*23+1:384+32*23+5]
            deck = np.empty((*full.shape[:-1], 8), np.float32)
            deck[..., 0::2] = (words << np.uint32(16)).view(np.float32)
            deck[..., 1::2] = (words & np.uint32(0xffff0000)).view(np.float32)
            deck *= 256
            self.previous[:, :e, :8] = deck[:, e:]
            self.previous[:, e:, :8] = deck[:, :rows-e]
            present = (full[..., 23] & _PRESENT) != 0
            valid[:, :e] &= present[:, e:]
            valid[:, e:] &= present[:, :rows-e]
        if "opp_cycle" in self.tasks:
            # Private hand f22 is the base ID. In the queue Mirror can
            # appear under its copied card ID, distinguished by form=3.
            slots = _field(u, slice(88, 92), 22) * 256
            raw = u[..., 92:96] & 65535
            queue = self.base[raw.clip(max=255)]
            form = _field(u, slice(92, 96), 12)
            queue = np.where(form == .75, _MIRROR, queue)
            queue = np.where((raw > 0) & (raw < 256), queue, 0)
            pos = np.concatenate((slots, queue), -1)
            self.previous[..., 8:16] = np.where(u[..., 88:96] & _PRESENT, pos, 0)
        if "opp_elixir" in self.tasks:
            # f0 contains total elixir divided by ten. The older integer
            # target loses sub-bucket precision and is deliberately unused.
            elixir = 10 * _field(u, 100, 0)
            valid &= (elixir >= 0) & (elixir <= 10)
            self.previous[..., 16] = np.where(valid, elixir, 0.)
        self.previous[..., 17] = valid


def belief_labels(delayed, valid, tasks):
    """Expand only requested target tensors after collection, on device."""
    delayed = delayed.to(valid.device, non_blocking=True)
    active = (delayed[..., 17] != 0) & valid
    result = {}
    if "opp_deck" in tasks or "opp_cycle" in tasks:
        ids = delayed[..., :8].long()
        deck = ids.new_zeros((*ids.shape[:-1], _CARDS), dtype=torch.uint8)
        deck.scatter_(-1, (ids-1).clamp(0, _CARDS-1), 1)
        active &= ((ids >= 1) & (ids <= _CARDS)).all(-1) & (deck.sum(-1) == 8)
        if "opp_deck" in tasks:
            result["opp_deck"] = deck.masked_fill(~active[..., None], 0)
    if "opp_cycle" in tasks:
        pos = delayed[..., 8:16].long()
        unique = (pos[..., :, None] == pos[..., None, :]).sum(-1) == 1
        idx = torch.where(unique & (pos > 0) & (pos <= _CARDS), pos, 0)
        cycle = idx.new_full((*idx.shape[:-1], _CARDS+1), -1, dtype=torch.int8)
        for i in range(8):
            cycle.scatter_(-1, idx[..., i:i+1], max(0, i-3))
        result["opp_cycle"] = cycle[..., 1:].masked_fill(~deck.bool() | ~active[..., None], -1)
    if "opp_elixir" in tasks:
        result["opp_elixir"] = torch.where(active, delayed[..., 16], 0.)
    result["belief_valid"] = active
    return result
