"""One rollout's worth of intact, delayed, recurrent examples across a PPG phase."""
from dataclasses import dataclass

import numpy as np
import torch

from .sequences import SeatShard


@dataclass
class _Tape:
    length: int
    reset_before: torch.Tensor
    prev_actions: torch.Tensor
    starts: dict


class Window:
    """Sample at collection time, so only 1/window of each rollout stays resident.

    Use separate RNG streams for sampling and mixing. The saved state at the
    beginning of each chunk is shared by the fresh anchor and all student passes.
    No old action likelihood or advantage is used in auxiliary training.
    """

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.parts = []

    @torch.no_grad()
    def append(self, data, update):
        if update % self.size != len(self.parts):
            raise ValueError("PPG window out of sync")
        tape = data['sequences']
        chips, ticks, rows = data['valid'].shape
        length = tape.length
        if ticks % (2*length) or chips*ticks*rows % (length*self.size):
            raise ValueError("Incomplete PPG sequences")
        count = chips*ticks*rows // length
        # Each chunk belongs to one bank, chip and seat. Adjacent storage
        # ticks are from opposite banks, including the starts of their tapes.
        rng = np.random.default_rng([self.seed, update, 170])
        chosen = rng.choice(count, count // self.size, replace=False)
        block, seat = divmod(chosen, chips*rows)
        start = block // 2 * (2*length) + block % 2
        device = data['valid'].device
        seat = torch.as_tensor(seat, device=device)
        tick = torch.as_tensor(start, device=device)[:, None] + 2*torch.arange(length, device=device)
        ix = (seat[:, None]//rows, tick, seat[:, None]%rows)
        keep = {k: v[ix] for k, v in data.items()
                if k not in ('sequences', 'adv', 'old_logp', 'idm_horizon')}
        keep['reset_before'] = tape.reset_before[ix]
        keep['prev_actions'] = tape.prev_actions[ix]
        # Copy only selected initial states. Never hold a view into collector memory.
        for first in np.unique(start):
            indices = torch.as_tensor(np.flatnonzero(start == first), device=device)
            selected = seat.index_select(0, indices)
            for name, v in tape.starts[int(first)].items():
                key = 'state.' + name
                if key not in keep:
                    keep[key] = v.new_empty((len(seat), *v.shape[1:]))
                keep[key].index_copy_(0, indices, v.index_select(0, selected))
        self.parts.append(keep)

    def take(self, update, groups):
        """Give each PPG optimizer step the same number of chunks from every age."""
        if len(self.parts) != self.size or (update+1) % self.size:
            raise ValueError("Incomplete PPG window")
        per, length = self.parts[0]['valid'].shape
        if per % groups:
            raise ValueError("Uneven PPG minibatches")
        joined = {k: torch.cat([part[k] for part in self.parts]) for k in self.parts[0]}
        self.parts.clear()
        state = {k[6:]: v for k, v in joined.items() if k.startswith('state.')}
        # Reuse the normal microbatch path as a single bank with N virtual
        # seats and length ticks. Its indices never join consecutive chunks.
        data = {k: v.transpose(0, 1).unsqueeze(0) for k,v in joined.items()
                if not k.startswith('state.')}
        data['sequences'] = _Tape(length, data.pop('reset_before'), data.pop('prev_actions'), {0: state})
        rng = np.random.default_rng([self.seed, update, 171])
        order = np.stack([rng.permutation(per) + i*per for i in range(self.size)])
        order = order.reshape(self.size, groups, -1).transpose(1, 2, 0).reshape(groups, -1)
        time = torch.arange(length, device=data['valid'].device)
        shards = []
        for seats in torch.as_tensor(order, device=time.device).unbind():
            row = seats[:, None]
            shards.append(SeatShard(0, seats, (torch.zeros_like(row), time, row)))
        return data, shards

    def state_dict(self):
        # Checkpoint blobs use NumPy. Preserve any bfloat16 histories bit-for-bit.
        return [{k: (v.view(torch.uint16) if v.dtype == torch.bfloat16 else v).cpu().numpy()
                 for k,v in part.items()} for part in self.parts]

    def load_state_dict(self, parts, update, device):
        if len(parts) != update % self.size:
            raise ValueError("Bad PPG checkpoint position")
        def restore(k, a):
            v = torch.as_tensor(a, device=device)
            return v.view(torch.bfloat16) if k.startswith('state.') and v.dtype == torch.uint16 else v
        self.parts = [{k: restore(k, v) for k,v in part.items()} for part in parts]
