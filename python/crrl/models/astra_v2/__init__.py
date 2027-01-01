"""Astra V2 core for canonical Board v2 player frames."""
import torch
from torch import nn
from torch.nn import functional as F

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_input import BoardFrames, motion
from .arena import Arena, Objects, norm
from .decision import Decision, gather

__all__ = ['Actor', 'STATE']

STATE = {
    'h': ([256], torch.float32),
    'occupancy': ([32, 18, 8], torch.bfloat16),
    'ready': ([], torch.bool),
}


class Semantics(nn.Module):
    """Bind display status to base identity before any cross-row reduction."""

    def __init__(self):
        super().__init__()
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.data = nn.Linear(128, 192, bias=False)
        self.status = nn.Linear(5, 192, bias=False)
        self.members = nn.Sequential(nn.Linear(33, 64, bias=False), nn.SiLU(),
                                     nn.Linear(64, 192, bias=False))
        self.role = nn.Embedding(8, 192)
        nn.init.normal_(self.role.weight, std=.1)
        self.register_buffer('roles', torch.tensor([0]*8 + [1, 2, 3, 3, 4, 5, 6, 7]),
                             persistent=False)

    def forward(self, obs):
        identity = torch.cat((self.card(obs.card_id), self.card(obs.copy_id)), -1)
        x = self.data(torch.cat((identity, obs.attributes), -1))
        parts = obs.components
        if parts.shape[-1] == 16:
            parts = F.pad(parts, (0, 17))
        x = x + F.pad(self.members(parts).sum(2), (0, 0, 0, 8))
        located = obs.valid & obs.located
        xy = obs.xy.masked_fill(~located[..., None], 0)
        status = F.pad(torch.stack(obs.visible_cards(), -1), (0, 0, 0, 8))
        status = torch.cat((status, located[..., None], xy[..., :1]/9, xy[..., 1:]/16), -1)
        x = x + self.status(status) + self.role(self.roles).to(x.dtype)
        x = norm(F.silu(x)).masked_fill(~obs.valid[..., None], 0)
        order = obs.card_id[:, :8].argsort(1)
        x = torch.cat((gather(x[:, :8], order), x[:, 8:]), 1)
        valid = torch.cat((obs.valid[:, :8].gather(1, order), obs.valid[:, 8:]), 1)
        return x, valid, order.argsort(1)


class Memory(nn.Module):
    """One FP32 GRU. Only the hidden projection scans the time dimension."""

    def __init__(self):
        super().__init__()
        self.inputs = nn.Linear(6*64 + 2*192, 3*256)
        self.recurrent = nn.Linear(256, 3*256, bias=False)
        # Start with a range of retention times. All gates remain trainable.
        with torch.no_grad():
            self.inputs.bias[256:512].copy_(torch.linspace(0., 4., 256))

    def forward(self, h, summary, semantic, reset, visible):
        x = torch.cat((summary.flatten(1), semantic[:, 8:10].flatten(1)), 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            gates = self.inputs(x.float()).unflatten(0, reset.shape)
            steps = []
            for i, gate in enumerate(gates.unbind(1)):
                h = h.masked_fill(reset[:, i, None], 0)
                r, z, n = gate.chunk(3, -1)
                rh, zh, nh = self.recurrent(h).chunk(3, -1)
                candidate = (n + (r + rh).sigmoid() * nh).tanh()
                h = torch.lerp(candidate, h, (z + zh).sigmoid())
                h = h.masked_fill(~visible[:, i, None], 0)
                steps.append(h)
        return norm(torch.stack(steps, 1).flatten(0, 1)), h


def _attend(q, k, v, valid):
    def heads(x):
        return x.unflatten(2, (6, 32)).transpose(1, 2)

    x = F.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                       attn_mask=valid[:, None, None])
    return x.transpose(1, 2).flatten(2)


class Exchange(nn.Module):
    """Self-attention is restricted to the 16 semantic and two recurrent rows."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(192, 3*192, bias=False)
        self.out = nn.Linear(192, 192, bias=False)
        self.mlp = nn.Sequential(nn.Linear(192, 384, bias=False), nn.SiLU(),
                                 nn.Linear(384, 192, bias=False))

    def forward(self, x, valid):
        q, k, v = self.qkv(norm(x)).chunk(3, -1)
        x = x + self.out(_attend(q, k, v, valid))
        return x + self.mlp(norm(x))


class Actor(nn.Module):
    def __init__(self, enabled_aux=()):
        super().__init__()
        self.semantic = Semantics()
        self.objects = Objects()
        self.arena = Arena()
        self.memory = Memory()
        self.recall = nn.Linear(256, 2*192, bias=False)
        self.query = nn.Linear(192, 192, bias=False)
        self.kv = nn.Linear(64, 2*192, bias=False)
        self.read = nn.Linear(192, 192, bias=False)
        self.plan = nn.ModuleList([Exchange(), Exchange()])
        self.decision = Decision()

        tasks = set(enabled_aux)
        if tasks - AUX_DIMS.keys():
            raise ValueError('Unsupported astra_v2 auxiliary task')
        self.aux = nn.ModuleDict({
            name: nn.Linear(256 if name.startswith('opp_') else 192+256, size)
            for name, size in AUX_DIMS.items() if name in tasks
        })

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        if set(enabled_aux) - self.aux.keys():
            raise ValueError('Requested disabled astra_v2 auxiliary head')
        b, t = reset_before.shape
        visible = obs.valid[:, :8].any(1).view(b, t)
        # Quantize both sides of each difference identically at segment boundaries.
        delta, last = motion(obs.occupancy.bfloat16(), state['occupancy'], state['ready'],
                             reset_before, visible)
        semantic, valid, inverse = self.semantic(obs)
        field, summary, units = self.objects(obs, semantic)
        coarse, anchors = self.arena(obs, field, delta)
        memory, h = self.memory(state['h'], summary, semantic, reset_before, visible)

        # A single read of individual units and local surroundings. The coarse
        # grid remains a valid attention source even on a blank opening frame.
        x = torch.cat((semantic, self.recall(memory).view(-1, 2, 192)), 1)
        k, v = self.kv(torch.cat((coarse, units), 1)).chunk(2, -1)
        spatial = F.pad(obs.units.kind != 0, (coarse.size(1), 0), value=True)
        x = x + self.read(_attend(self.query(x), k, v, spatial))
        live = F.pad(valid, (0, 2), value=True)
        for block in self.plan:
            x = block(x, live)
        x = norm(x[:, :16]).masked_fill(~valid[..., None], 0)
        tokens = torch.cat((gather(x[:, :8], inverse), x[:, 8:]), 1)
        action, tiles = self.decision(obs, tokens, anchors)

        aux = {}
        for name in enabled_aux:
            features = memory if name.startswith('opp_') else torch.cat((memory, x[:, 8].float()), 1)
            logits = self.aux[name](features).float()
            if name == 'opp_cycle':
                logits = logits.unflatten(1, (124, 5))
            aux[name + '_logits'] = logits
        out = ActorOutput(action, tiles, **aux).reshape(b, t)
        return out, dict(h=h, occupancy=last, ready=visible[:, -1].clone())
