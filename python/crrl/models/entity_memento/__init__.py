"""Entity Memento with public temporal context and a single recurrent memory row."""
import torch
from torch import nn
from torch.nn import functional as F

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead
from .decoder import Decision
from .encoder import Encoder
from .frames import Frames, MEMORY

STATE = {
    'h': ([256], torch.float32),
    'objects': ([1632], torch.int32),
    'screen_tick': ([], torch.int32),
    'hand': ([4, 2], torch.int32),
    'intents': ([4, 9], torch.int32),
}


def geometry(xy, located, n):
    delta = (xy[:, None] - xy[:, :n, None]).float() / 8000
    both = located[:, :n, None] & located[:, None]
    delta = delta * both[..., None]
    return torch.cat((delta, delta.square().sum(-1, keepdim=True)), -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(256, eps=1e-6)
        self.query = nn.Linear(256, 256, bias=False)
        self.kv = nn.Linear(256, 512, bias=False)
        self.bias = nn.Parameter(torch.zeros(4, 3))
        self.output = nn.Linear(256, 256, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(256, eps=1e-6), nn.Linear(256, 512, bias=False),
                                nn.SiLU(), nn.Linear(512, 256, bias=False))

    def forward(self, z, live, geometry, keys=None):
        n = live.shape[1]
        x = self.norm(z)
        q = self.query(x[:, :n]).view(len(x), n, 4, 64).transpose(1, 2)
        kv = self.kv(x)
        if keys is not None:
            kv = F.pad(kv, (0, 0, 0, 1))
            keys = F.pad(keys, (0, 1), value=True)
        else:
            keys = live
        k, v = kv.view(len(x), -1, 2, 4, 64).transpose(1, 3).unbind(2)
        with torch.autocast(z.device.type, enabled=False):
            coef = torch.cat((self.bias[:, :2], -F.softplus(self.bias[:, 2:])), 1)
            bias = F.linear(geometry, coef).permute(0, 3, 1, 2)
        scores = (q @ k.transpose(-2, -1)).float() * .125 + bias
        weights = scores.masked_fill(~keys[:, None, None], -torch.inf).softmax(-1)
        update = (weights @ v).transpose(1, 2).reshape(len(x), n, 256)
        z = (z[:, :n] + self.output(update)).masked_fill(~live[..., None], 0)
        return (z + self.ff(z)).masked_fill(~live[..., None], 0)


class Actor(nn.Module):
    frames = staticmethod(Frames.decode)

    def __init__(self, enabled_aux=()):
        super().__init__()
        self.encoder = Encoder()
        self.blocks = nn.ModuleList(Block() for _ in range(4))
        self.read = nn.RMSNorm(256, eps=1e-6)
        self.memory = nn.GRUCell(512, 256)
        self.norm = nn.RMSNorm(256, eps=1e-6)
        self.decision = Decision()
        self.aux = nn.ModuleDict({
            name: CycleHead(256) if name == 'self_cycle' else nn.Linear(256, width, bias=False)
            for name, width in AUX_DIMS.items() if name in enabled_aux
        })
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(layer.weight)
            elif isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, std=.02)
                if layer.padding_idx is not None:
                    layer.weight[layer.padding_idx].zero_()
        for weight in self.encoder.project:
            nn.init.xavier_uniform_(weight)
        for weight in self.memory.weight_ih.chunk(3):
            nn.init.xavier_uniform_(weight)
        for weight in self.memory.weight_hh.chunk(3):
            nn.init.orthogonal_(weight)
        self.memory.bias_ih.zero_()
        self.memory.bias_hh.zero_()

    def remember(self, z, h, reset, visible):
        with torch.autocast(z.device.type, enabled=False):
            words = self.read(torch.stack((z[:, 0], z[:, 11]), 1).float()).flatten(1)
            history = []
            for i, pair in enumerate(words.unflatten(0, reset.shape).unbind(1)):
                h = self.memory(pair, h.masked_fill(reset[:, i, None], 0))
                h = h.masked_fill(~visible[:, i, None], 0)
                history.append(h)
            return torch.stack(history, 1).flatten(0, 1), h

    def attend(self, z, keys, live, xy, located, initial, reset, visible):
        n = live.size(1)
        geo = geometry(xy, located, n)
        z = self.blocks[0](z, live, F.pad(geo, (0, 0, 0, 1)), keys)
        geo = geo[:, :, :n]
        z = self.blocks[1](z, live, geo)
        h, last = self.remember(z, initial, reset, visible.view_as(reset))
        z = torch.cat((z, (h + self.encoder.role.weight[MEMORY])[:, None]), 1)
        live = torch.cat((live, visible[:, None]), 1)
        geo = F.pad(geo, (0, 0, 0, 1, 0, 1))
        z = self.blocks[2](z, live, geo)
        return self.norm(self.blocks[3](z, live, geo)), h, last

    def forward(self, obs, state, reset, enabled_aux=()):
        z, keys, scene, nxt = self.encoder(obs, state, reset)
        visible = (obs.u[:, 0] != 0) | (obs.u[:, 177] != 0)
        t = reset.size(1)
        rows = (z, keys, scene.valid, scene.xy, scene.located)
        # Bound the quadratic workspace on unusually dense public packets.
        # Only split on seat boundaries, keeping each GRU sequence intact.
        batch = max(1, (1024 * 64 * 96) // (t * scene.valid.size(1) * (z.size(1)+1)))
        if len(reset) <= batch:
            z, h, nxt['h'] = self.attend(*rows, state['h'], reset, visible)
        else:
            from torch.utils.checkpoint import checkpoint
            parts = []
            for i in range(0, len(reset), batch):
                seats = slice(i, i+batch)
                sl = slice(i*t, (i+batch)*t)
                args = (*(x[sl] for x in rows), state['h'][seats], reset[seats], visible[sl])
                if torch.is_grad_enabled():
                    parts.append(checkpoint(self.attend, *args, use_reentrant=False, preserve_rng_state=False))
                else:
                    parts.append(self.attend(*args))
            z, h, nxt['h'] = (torch.cat(xs) for xs in zip(*parts))
        action, tiles = self.decision(obs, scene, z)
        aux = {}
        for name in enabled_aux:
            if name == 'self_cycle':
                y = self.aux[name](scene, z[:, 1:9], z[:, 0])
            else:
                y = self.aux[name](z[:, 0] if name == 'value' else h)
            if name == 'opp_cycle':
                y = y.unflatten(-1, (124, 5))
            aux[name+'_logits'] = y.float()
        return ActorOutput(action, tiles, **aux).reshape(*reset.shape), nxt
