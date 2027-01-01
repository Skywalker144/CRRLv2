"""claude_v2: claude's information path at legacy's cost.

Round 1 showed claude ahead of Legacy at equal frames (+40 to +130 joint Elo
from 25M to 63M frames) but 1.37x slower per update, so it lost at equal time.
claude_v2 keeps what carried information (board-public records, slot-free card
rows, object pools straight into GRU gates, unit<->lattice exchange, planner,
comparison head) and removes what cost bandwidth without evidence of value:
the 65x37 half-grid canvas and stride-2 stem, the [N,K,K] pair-bias tensors,
one-hot splat construction and the lattice feed-forward. Unit tokens use width
128 with 2-D RoPE and an always-valid sink token.

Only the GRU scans time. All other modules run on B*T frames at once.
"""
import torch
from torch import nn

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead
from ..board_input import BoardFrames, motion
from .encode import Records, SemanticRows, splat
from .head import Head
from .layers import D, MEMORY, Norm, gather_rows, pool, unit_norm
from .trunk import Entities, Lattice, Memory, PlanBlock

__all__ = ['Actor', 'STATE', 'WIDTH']

STATE = {
    'h': ([MEMORY], torch.float32),
    'occupancy': ([32, 18, 8], torch.float32),
    'ready': ([], torch.bool),
}
WIDTH = 128       # unit token width; the minimal ablation restores claude v1's 192


def _enemy_masks(units):
    f, live = units.features, units.kind != 0
    # Same public definitions as board_input.patch_masks: not ours, not a tower.
    enemy = live & (f[..., 3] < .5) & (f[..., 5] < .5)
    new = enemy & ((f[..., 22] > .5) | ((f[..., 33] > .5) & (f[..., 32] <= 5/600)))
    return enemy, new


class Actor(nn.Module):
    def __init__(self, enabled_aux=(), *, width=WIDTH):
        super().__init__()
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError('Unsupported claude_v2 auxiliary task')
        if width % 32:
            raise ValueError('Unit width must be a multiple of 32 (4 heads x 2-D RoPE)')
        # Deployment modules first. Auxiliary heads are drawn last so that their
        # presence never changes any deployment parameter for a given seed.
        self.semantic = SemanticRows()
        self.records = Records(width)
        self.entities = Entities(width)
        self.lattice = Lattice(width)
        # global, click + pending, enemy units, enemy arrivals, enemy effects, traces by side
        self.memory = Memory(2 * D + 2 * width + 16 + 2 * 8)
        self.bank_norm = Norm(width)
        self.bank = nn.Linear(width, 2 * D, bias=False)
        self.planner = nn.ModuleList([PlanBlock(), PlanBlock()])
        self.token_norm = Norm(D)
        self.context = nn.Sequential(nn.Linear(D + MEMORY, D), nn.SiLU())
        self.head = Head()
        self.aux = nn.ModuleDict({
            name: CycleHead() if name == 'self_cycle' else nn.Linear(D, width_)
            for name, width_ in AUX_DIMS.items() if name in enabled
        })

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        if not t or b * t != len(obs.maps):
            raise ValueError('Expected [batch,time] reset mask and batch-major frames')
        if set(enabled_aux) - self.aux.keys():
            raise ValueError('Requested disabled auxiliary head')
        visible = obs.valid[:, :8].any(1).view(b, t)
        delta, last = motion(obs.occupancy, state['occupancy'], state['ready'], reset_before, visible)

        # Semantic rows in canonical base-card order; restored before any slot gather.
        rows = self.semantic(obs)
        card_input = rows[:, :8]
        order = obs.card_id[:, :8].argsort(dim=1, stable=True)
        rows = torch.cat((gather_rows(rows[:, :8], order), rows[:, 8:]), 1)
        valid = torch.cat((obs.valid[:, :8].gather(1, order), obs.valid[:, 8:]), 1)

        # Unit tokens and the 32x18 lattice.
        tokens, pos, layer, grid, side = self.records(obs, delta)
        live = obs.units.kind != 0
        tokens = self.entities(tokens, pos, live)
        weights = splat(pos, live, tokens.dtype)
        grid, tokens, coarse = self.lattice(grid, tokens, weights, live)

        # Memory reads objects directly: enemy units, enemy arrivals, enemy effects, traces.
        enemy, new = _enemy_masks(obs.units)
        effects = torch.cat((side['moving'], side['area']), 1)
        fx_live = torch.cat((side['moving_live'], side['area_live']), 1)
        fx_own = torch.cat((obs.effects.features[..., 0], obs.areas.features[..., 0]), 1) > .5
        trace_own = obs.traces.features[..., 0] > .5
        x = torch.cat((rows[:, 8].float(), rows[:, 9].float() + pool(rows[:, 12:], valid[:, 12:]),
                       pool(tokens, enemy), pool(tokens, new), pool(effects, fx_live & ~fx_own),
                       pool(side['trace'], side['trace_live'] & trace_own),
                       pool(side['trace'], side['trace_live'] & ~trace_own)), -1)
        history, write, h = self.memory(x, state['h'], reset_before, visible)

        # Semantic rows query unit tokens and coarse lattice tokens.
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
        action, tiles = self.head(obs, grid, cards, rows[:, 10:12], context)

        aux = {}
        for name in enabled_aux:
            head = self.aux[name]
            y = head(obs, cards, context) if name == 'self_cycle' else head(context)
            if name == 'opp_cycle':
                y = y.unflatten(-1, (124, 5))
            aux[name + '_logits'] = y.float()
        out = ActorOutput(action.float(), tiles.float(), **aux)
        return out.reshape(b, t), dict(h=h, occupancy=last, ready=visible[:, -1].clone())
