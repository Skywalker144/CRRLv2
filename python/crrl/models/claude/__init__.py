"""claude: the rs_3m_gru topology on board-public records, with slot-free card rows.

Entity tokens and a 32x18 lattice exchange information by bilinear splats.
A single FP32 GRU reads enemy object pools directly, then sixteen semantic
rows (eight deck cards without slot numbers, global, last click, two skills,
four pending commands) query entities and coarse lattice tokens. Only the GRU
scans time; every other module runs on all B*T frames at once.
"""
import torch
from torch import nn

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead
from ..board_input import BoardFrames, motion
from .head import Head
from .parts import (D, MEMORY, EntityBlock, Lattice, Memory, Norm, PairBias, PlanBlock, Records,
                    SemanticRows, gather_rows, pool, splat_matrix, unit_norm)

__all__ = ['Actor', 'STATE']

STATE = {
    'h': ([MEMORY], torch.float32),
    'occupancy': ([32, 18, 8], torch.float32),
    'ready': ([], torch.bool),
}

# Memory input: global, click+pending, enemy units, enemy arrivals, enemy effects, traces by side.
_MEMORY_INPUT = 4 * D + 32 + 2 * 16


def _enemy_masks(units):
    f, live = units.features, units.kind != 0
    # Same public definitions as board_input.patch_masks: not ours, not a tower.
    enemy = live & (f[..., 3] < .5) & (f[..., 5] < .5)
    new = enemy & ((f[..., 22] > .5) | ((f[..., 33] > .5) & (f[..., 32] <= 5/600)))
    return enemy, new


class Actor(nn.Module):
    def __init__(self, enabled_aux=()):
        super().__init__()
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError('Unsupported claude auxiliary task')
        # Deployment modules first. Auxiliary heads are drawn last so that their
        # presence never changes any deployment parameter for a given seed.
        self.semantic = SemanticRows()
        self.records = Records()
        self.pairs = PairBias(2)
        self.entities = nn.ModuleList([EntityBlock(), EntityBlock()])
        self.lattice = Lattice()
        self.memory = Memory(_MEMORY_INPUT)
        self.bank_norm = Norm(D)
        self.bank = nn.Linear(D, 2 * D, bias=False)
        self.planner = nn.ModuleList([PlanBlock(), PlanBlock()])
        self.token_norm = Norm(D)
        self.context = nn.Sequential(nn.Linear(D + MEMORY, D), nn.SiLU())
        self.head = Head()
        self.aux = nn.ModuleDict({
            name: CycleHead() if name == 'self_cycle' else nn.Linear(D, width)
            for name, width in AUX_DIMS.items() if name in enabled
        })

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        if not t or b * t != len(obs.maps):
            raise ValueError('Expected [batch,time] reset mask and batch-major frames')
        if set(enabled_aux) - self.aux.keys():
            raise ValueError('Requested disabled auxiliary head')
        visible = obs.valid[:, :8].any(1).view(b, t)
        delta, last = motion(obs.occupancy, state['occupancy'], state['ready'], reset_before, visible)

        # Semantic rows in canonical base-card order. Restored before slot gathers.
        rows = self.semantic(obs)
        card_input = rows[:, :8]
        order = obs.card_id[:, :8].argsort(dim=1, stable=True)
        rows = torch.cat((gather_rows(rows[:, :8], order), rows[:, 8:]), 1)
        valid = torch.cat((obs.valid[:, :8].gather(1, order), obs.valid[:, 8:]), 1)

        # Entity stream and lattice.
        tokens, pos, layer, grid, fine, side = self.records(obs)
        live = obs.units.kind != 0
        team = obs.units.features[..., 3] > .5
        for block, bias in zip(self.entities, self.pairs(pos, layer, team, live)):
            tokens = block(tokens, bias, live)
        weights = splat_matrix(pos, live)
        grid, tokens, coarse = self.lattice(grid, tokens, weights, delta, live)

        # Memory reads objects directly: enemy units, enemy arrivals, enemy effects and traces.
        enemy, new = _enemy_masks(obs.units)
        own_fx = torch.cat((obs.effects.features[..., 0], obs.areas.features[..., 0]), 1) > .5
        fx_live = torch.cat((obs.effects.kind, obs.areas.kind), 1) != 0
        effects = torch.cat((side['moving'], side['area']), 1)
        trace_live = obs.traces.kind != 0
        trace_own = obs.traces.features[..., 0] > .5
        pending = pool(rows[:, 12:], valid[:, 12:])
        x = torch.cat((rows[:, 8].float(), rows[:, 9].float() + pending,
                       pool(tokens, enemy), pool(tokens, new),
                       pool(effects, fx_live & ~own_fx),
                       pool(side['trace'], trace_live & trace_own),
                       pool(side['trace'], trace_live & ~trace_own)), -1)
        history, write, h = self.memory(x, state['h'], reset_before, visible)

        # Semantic rows query entities and coarse lattice tokens.
        rows = (rows + write[:, None].to(rows.dtype)).masked_fill(~valid[..., None], 0)
        key, value = self.bank(self.bank_norm(torch.cat((tokens, coarse), 1))).unflatten(
            -1, (2, 4, D // 4)).unbind(2)
        bank_valid = torch.cat((live, torch.ones_like(live[:, :12])), 1)
        for block in self.planner:
            rows = block(rows, valid, key, value, bank_valid)
        rows = torch.cat((gather_rows(rows[:, :8], order.argsort(1)), rows[:, 8:]), 1)
        rows = self.token_norm(rows)
        cards = unit_norm(rows[:, :8] + .5 * unit_norm(card_input))
        context = self.context(torch.cat((rows[:, 8], history.to(rows.dtype)), -1))
        action, tiles = self.head(obs, grid, fine, cards, rows[:, 10:12], context)

        aux = {}
        for name in enabled_aux:
            head = self.aux[name]
            y = head(obs, cards, context) if name == 'self_cycle' else head(context)
            if name == 'opp_cycle':
                y = y.unflatten(-1, (124, 5))
            aux[name + '_logits'] = y.float()
        out = ActorOutput(action.float(), tiles.float(), **aux)
        nxt = dict(h=h, occupancy=last, ready=visible[:, -1].clone())
        return out.reshape(b, t), nxt
