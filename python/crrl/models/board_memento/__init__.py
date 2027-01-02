"""Axial Board Memento with recurrent global context."""
import torch
from torch import nn
from torch.nn import functional as F

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead, _gather
from ..board_trunks import _InnerNorm
from .encoder import Encoder
from .grid import GridBlock

STATE = {
    'h': ([256], torch.float32),
    'occupancy': ([32, 18, 8], torch.float32),
    'ready': ([], torch.bool),
    'hand_ids': ([4], torch.int32),
    'orders': ([10, 6], torch.int32),
    'queued': ([10], torch.bool),
    'confirmed': ([10], torch.int32),
}


def intersections(x):
    cells = x.unflatten(1, (32, 18))
    h = (cells[:, :, :-1] + cells[:, :, 1:]) * .5
    interior = (h[:, :-1] + h[:, 1:]) * .5
    return F.pad(interior, (0, 0, 1, 0, 1, 0)).flatten(1, 2)


class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(96, 64, bias=False)
        self.key = nn.Linear(96, 64, bias=False)
        self.card = nn.Linear(96+64, 96)
        self.option = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))
        self.gate = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, obs, x, s):
        hands = _gather(s[:, :8], obs.hand.clamp_min(0))
        q, k = self.query(hands), self.key(x)
        corners = intersections(k)
        even = obs.even[..., None]
        tiles = torch.where(even, q @ corners.transpose(1, 2), q @ k.transpose(1, 2)).float() * .125
        mask = obs.tile_mask()
        weights = (tiles.detach().masked_fill(~mask, -1e9).softmax(-1) * mask).to(k.dtype)
        summary = torch.where(even, weights @ corners, weights @ k)
        cards = F.silu(self.card(torch.cat((hands, summary), -1)))
        options = torch.cat((cards, s[:, 9:]), 1)
        valid = torch.cat((mask.any(-1), obs.skills & obs.valid[:, 10:12]), 1)
        context = s[:, 8]
        pooled = options.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        wait = self.gate(torch.cat((context, pooled), -1))
        score = self.option(torch.cat((options, context[:, None].expand_as(options)), -1))
        return torch.cat((wait, score.squeeze(-1)), -1).float(), tiles


class Actor(nn.Module):
    def __init__(self, enabled_aux=()):
        super().__init__()
        self.encoder = Encoder()
        self.blocks = nn.ModuleList(GridBlock() for _ in range(4))
        self.memory = nn.GRUCell(96, 256)
        self.write = nn.Linear(256, 96, bias=False)
        self.grid_norm = _InnerNorm(96)
        self.semantic_norm = _InnerNorm(96)
        self.decision = Decision()
        self.aux = nn.ModuleDict({
            name: CycleHead(96) if name == 'self_cycle' else nn.Linear(96 + 256, width)
            for name, width in AUX_DIMS.items() if name in enabled_aux
        })

    def remember(self, summary, h, reset, visible):
        with torch.autocast(device_type=summary.device.type, enabled=False):
            history = []
            for i, item in enumerate(summary.float().unflatten(0, reset.shape).unbind(1)):
                h = h.masked_fill(reset[:, i, None], 0)
                h = torch.where(visible[:, i, None], self.memory(item, h), h)
                history.append(h)
            return torch.stack(history, 1).flatten(0, 1), h

    def forward(self, obs, state, reset_before, enabled_aux=()):
        x, s, valid, visible, order, nxt = self.encoder(obs, state, reset_before)
        x, s = self.blocks[0](x, s, valid)
        x, s = self.blocks[1](x, s, valid)
        history, nxt['h'] = self.remember(s[:, 8], state['h'], reset_before, visible)
        s = torch.cat((s[:, :8], s[:, 8:9] + self.write(history)[:, None], s[:, 9:]), 1)
        x, s = self.blocks[2](x, s, valid)
        x, s = self.blocks[3](x, s, valid)
        x, s = self.grid_norm(x), self.semantic_norm(s)
        s = torch.cat((_gather(s[:, :8], order.argsort(1)), s[:, 8:]), 1)
        action, tiles = self.decision(obs, x, s)
        aux = {}
        if enabled_aux:
            context = torch.cat((s[:, 8].float(), history), -1)
            for name in enabled_aux:
                head = self.aux[name]
                if name == 'self_cycle':
                    y = head(obs, s[:, :8], s[:, 8])
                else:
                    y = head(context)
                if name == 'opp_cycle':
                    y = y.unflatten(-1, (124, 5))
                aux[name + '_logits'] = y.float()
        return ActorOutput(action, tiles, **aux).reshape(*reset_before.shape), nxt
