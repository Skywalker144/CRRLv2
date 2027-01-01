"""astra: direct record attention, causal history reads and dual-grid placement."""
import torch
from torch import nn
from torch.nn import functional as F

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_input import BoardFrames
from .encode import AttendRecords, Geometry, Records, Semantics, attention, linear, norm, rows
from .memory import Memory, Observe, STATE, Timeline
from .policy import PolicyHead

__all__ = ['Actor', 'STATE']


class Reason(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.out = linear(128, 384), linear(128, 128)
        self.ff = nn.Sequential(linear(128, 256), nn.SiLU(), linear(256, 128))

    def forward(self, x, valid):
        q, k, v = self.qkv(norm(x)).chunk(3, -1)
        x = x + self.out(attention(q, k, v, valid))
        return (x + self.ff(norm(x))).masked_fill(~valid[..., None], 0)


class Actor(nn.Module):
    def __init__(self, enabled_aux=()):
        super().__init__()
        self.records = Records()
        self.semantics = Semantics()
        self.attend = AttendRecords()
        self.geometry = Geometry()
        self.observe = Observe()
        self.memory = Memory()
        self.reason = nn.ModuleList([Reason(), Reason()])
        self.policy = PolicyHead()
        if set(enabled_aux) - AUX_DIMS.keys():
            raise ValueError('Unsupported astra auxiliary task')
        self.aux = nn.ModuleDict({k: nn.Linear(384 if k == 'value' else 1152, d)
                                  for k, d in AUX_DIMS.items() if k in enabled_aux})

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        visible = obs.valid[:, :8].any(1).view(b, t)
        clock = Timeline(reset_before, visible, state['length'])
        movement, density = clock.movement(obs.occupancy, state['density'])
        records, mask, codes = self.records(obs)
        patches, fine = self.geometry(self.records.raster(obs, records), movement)
        semantic, valid, held, preview, inverse = self.semantics(obs)
        semantic, valid = self.attend(semantic, valid, records, mask)
        evidence, scene, types = self.observe(clock, self.records.types, codes, state['types'],
                                              patches, semantic, valid, held, preview)
        memory, belief, last, history = self.memory(clock, evidence, scene, state)

        # Context crosses both ways after recall. Memory tokens are never labels.
        x = torch.cat((patches, semantic, memory), 1)
        valid = F.pad(valid, (144, 8), value=True)
        for block in self.reason:
            x = block(x, valid)
        patches, semantic, memory = norm(x).split((144, 24, 8), 1)
        semantic = torch.cat((rows(semantic[:, :8], inverse), semantic[:, 8:]), 1)
        action, tiles = self.policy(obs, patches, fine, semantic, memory)
        aux = {}
        for key in enabled_aux:
            features = belief
            if key == 'value':
                features = torch.cat((semantic[:, 8], memory.mean(1), patches.mean(1)), 1)
            logits = self.aux[key](features).float()
            if key == 'opp_cycle':
                logits = logits.unflatten(1, (124, 5))
            aux[key + '_logits'] = logits
        output = ActorOutput(action, tiles, **aux).reshape(b, t)
        state = dict(h=last, history=history, length=clock.end, types=types, density=density)
        return output, state
