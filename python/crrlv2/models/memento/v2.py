"""Memento v2 learns what to write, and exposes the result as two Planner tokens."""
import math

import torch

from ..primitives import attention, rms
from ..recurrent_state import MEMENTO_V2
from . import Actor as Memento, V2_WIDTH


MEMORY_SHAPES = {
    'memory/query': (4, 192),
    'memory/region': (12, 128),
    'memory/cards': (192, 384),
    'memory/entities': (128, 384),
    'memory/board': (128, 384),
    'memory/x': (4 * 192 + 128, 3 * V2_WIDTH),
    'memory/h': (V2_WIDTH, 3 * V2_WIDTH),
    'memory/bias': (3 * V2_WIDTH,),
    'memory/planner': (V2_WIDTH, 2 * 192),
}


class Actor(Memento):
    history_width = V2_WIDTH
    memory_tasks = frozenset(('opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'))

    def __init__(self, name='memento_v2', **kwargs):
        if name not in MEMENTO_V2:
            raise ValueError(f'Unknown Memento v2 profile {name}')
        super().__init__(name, **kwargs)
        if name == 'memento_v2_plan':
            # Draw the same tensors first so even the value head stays paired.
            # Preserve the original fan-in scaling on the 192-wide global read.
            for task in self.memory_tasks & self.enabled_aux:
                key = 'aux/' + task
                weight = self.p[key].detach()[:192] * math.sqrt(V2_WIDTH / 192)
                self.p[key] = torch.nn.Parameter(weight)
            self.memory_tasks = frozenset()

    def _summary(self, x, dv, entities, ev, coarse, current, diffs, p, lin):
        # Four independent queries over the current public scene. The previous
        # sampled action is bound to its original hand and site by Memento.
        # Keep the query independent of h so all BPTT steps can run together.
        q = p['memory/query'].expand(len(x), -1, -1)
        kv = torch.cat((
            lin(rms(x[:, :20]), 'memory/cards'),
            lin(entities, 'memory/entities'),
            lin(rms(coarse + p['memory/region']), 'memory/board'),
        ), dim=1)
        valid = torch.cat((dv[:, :20], ev, torch.ones_like(ev[:, :12])), dim=1)
        k, v = kv.chunk(2, -1)
        summary = attention(q, k, v, valid, self.cfg.plan_heads, self.mode)
        return rms(summary).flatten(1)

    def _planner_inputs(self, x, dv, read):
        # Drop the unused click row. The global/hand/skill indices stay fixed.
        memory = rms(read.unflatten(-1, (2, 192)))
        live = dv[:, :1].expand(-1, 2)
        return (torch.cat((x[:, :20], memory * live[..., None]), 1),
                torch.cat((dv[:, :20], live), 1))
