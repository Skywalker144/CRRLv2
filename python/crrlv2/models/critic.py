"""Privileged logical pairs, Crit-Z2-DualLane-Fast."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..env.schema import WEIGHTS, CONTRACT
from ._parameters import ApexConfig, init_critic
from .apex_deploy import _xy, load_static_table
from .distribution import expectation, wdl_prior_logits
from .primitives import BF16, attention, precision, project, rms


@dataclass
class ValueOutput:
    long_51: torch.Tensor
    short_51: torch.Tensor
    wdl: torch.Tensor
    baseline: torch.Tensor
    scale: torch.Tensor

    @property
    def value(self):
        return (self.baseline+self.scale*expectation(self.long_51)).clamp(-1., 1.)

    @property
    def short_value(self):
        return expectation(self.short_51)


def _lane_order(x, xy, ok, valid, tokens, ids):
    sx = torch.where(ok, xy[..., 0], 0.)
    tw, tid = tokens[:, 16:22], ids[:, 16:22].float()
    delta = torch.cat((sx[:, :16], sx[:, 22:], tid[:, :1]-tid[:, 1:2], tid[:, 3:4]-tid[:, 4:5],
                       tw[:, 0]-tw[:, 1], tw[:, 3]-tw[:, 4]), 1)
    first = (delta != 0).int().argmax(1, keepdim=True)
    flip = delta.gather(1, first) > 0

    def order(t):
        towers = t[:, 16:22]
        other = torch.cat((towers[:, :2].flip(1), towers[:, 2:3],
                           towers[:, 3:5].flip(1), towers[:, 5:]), 1)
        sel = flip if t.ndim == 2 else flip[..., None]
        return torch.cat((t[:, :16], torch.where(sel, other, towers), t[:, 22:]), 1)

    return order(x), order(torch.where(flip, -sx, sx)), order(xy[..., 1]), order(ok), order(valid)


class DualLaneCritic(nn.Module):
    fast_embedding = False

    def __init__(self, *, seed=0, mode=BF16):
        super().__init__()
        self.mode = mode
        self.cfg = ApexConfig()
        params = init_critic(self.cfg, np.random.default_rng(seed))
        self.p = nn.ParameterDict({k: nn.Parameter(torch.from_numpy(a)) for k, a in params.items()})
        self.register_buffer('roles', torch.tensor(
            [0]+[1]*4+[2]+[3]*3+[4]*2+[5]*4+[6]+[7, 7, 8, 9, 9, 10]+[11]*42
            +[12]*4+[13]*4+[14]*4+[15]+[16]*3))
        self.register_buffer('indices', torch.tensor([*range(15), 23, *range(40, 104)]))
        tab = torch.from_numpy(load_static_table(WEIGHTS/"static_tab_v4.npy", CONTRACT["static_tab_sha256"]))
        self.register_buffer('static', tab.clamp(-4, 4).bfloat16().float())

    def _decode(self, u, priors):
        u = u.reshape(-1, 3712).view(torch.int32)
        h = u[:, self.indices]
        ids, valid = (h & 65535).long(), (h & 65536) != 0
        fields = u[:, 384:].reshape(-1, 104, 32)[:, self.indices]
        fields[:, 76, 15] &= -65536  # never train on the elixir target
        dyn = fields.view(torch.bfloat16).float()
        dyn[:, 76, 24:29] = priors
        hand = ((1 <= self.indices) & (self.indices <= 4)) | ((88 <= self.indices) & (self.indices <= 91))
        index = torch.where(hand & (ids == 124), 229+(dyn[..., 16] > 0).long(), ids)
        tokens = torch.cat((dyn, self.static[index]), -1)
        xy = dyn.new_full((*valid.shape, 2), -99.)
        ok = torch.zeros_like(valid)
        for start, end, offset in ((9, 15, 336), (16, 64, 192), (72, 76, 368)):
            xy[:, start:end], ok[:, start:end] = _xy(u[:, offset:offset+end-start], valid[:, start:end])
        return tokens, ids, valid, xy, ok

    def forward(self, packed, z_eff_ab=0., b_t_ab=0., draw_rate=.015, *, mode=None):
        if packed.ndim == 2 and len(packed) % 2 == 0:
            packed = packed.reshape(2, -1, 3712).transpose(0, 1)
        if packed.shape[1:] != (2, 3712) or packed.dtype not in (torch.uint32, torch.int32):
            raise ValueError('Expected [B,2,3712] int32 pairs or [2B,3712] role-major')
        mode = mode or self.mode
        with precision(mode):
            return self._value(packed, z_eff_ab, b_t_ab, draw_rate, mode)


    def _value(self, packed, z, b, draw, mode):
        p = self.p

        def prior(v):
            if torch.is_tensor(v):
                return v.detach().to(device=packed.device, dtype=torch.float32).expand(len(packed))
            return torch.full((len(packed),), v, device=packed.device, dtype=torch.float32)

        def lin(x, key):
            return project(x, p[key], mode)

        z, b, draw = map(prior, (z, b, draw))
        v, scale = (.5*z).tanh(), 1+b.abs()
        a = torch.stack((z, v, 1-v*v, b, scale), -1)
        other = torch.stack((-z, -v, 1-v*v, -b, scale), -1)
        tok, ids, vm, xy, ok = self._decode(packed, torch.stack((a, other), 1).flatten(0, 1))
        table = p['0_input/ids']
        embedded = F.embedding(ids,table) if self.fast_embedding and torch.is_grad_enabled() else table[ids]
        x = lin(torch.cat((tok, embedded), -1), '0_input/tok_in')
        x = (x + p['0_input/role_emb'][self.roles])*vm[..., None]
        x, sx, y, ok, vm = _lane_order(x, xy, ok, vm, tok, ids)
        m = ok & (sx.abs() <= 9.01) & (y >= -.01) & (y <= 32.01)
        left, right = (-.8*sx).sigmoid()*m, (.8*sx).sigmoid()*m
        own, opp = (.5*(16-y)).sigmoid(), (.5*(y-16)).sigmoid()
        q = torch.stack((left*own, right*own, left*opp, right*opp), 1)
        q = q / (1+q.sum(-1, keepdim=True))
        ctx = project(q, rms(x, p['1_enc/lane_n']), mode)
        l, r = left[..., None], right[..., None]
        spatial = l+r > 1.e-4
        features = []
        for i in (0, 2):
            a, c = ctx[:, i:i+1], ctx[:, i+1:i+2]
            features.extend((torch.where(spatial, l*a+r*c, .5*(a+c)),
                             torch.where(spatial, l*c+r*a, (a-c).abs())))
        x = (x + .5*lin(torch.cat(features, -1), '1_enc/lane_proj'))*vm[..., None]
        for i in range(self.cfg.crit_layers):
            k = f'1_enc/{i}/'
            qkv = lin(rms(x, p[k+'n1']), k+'qkv').chunk(3, -1)
            x = x + .5*lin(attention(*qkv, vm, self.cfg.crit_heads, mode), k+'o')
            gate, up = lin(rms(x, p[k+'n2']), k+'gate_up').chunk(2, -1)
            x = (x + .5*lin(F.silu(gate)*up, k+'down'))*vm[..., None]
        x = rms(x, p['1_enc/final_n'])
        pool = x.sum(1)/vm.sum(1, keepdim=True).clamp_min(1)
        a, c, d, e = project(q, x, mode).unbind(1)
        h = lin(torch.cat((x[:, 0], pool, .5*(a+c), (a-c).abs(), .5*(d+e), (d-e).abs()), -1),
                '2_bro/stem')
        for i in range(self.cfg.crit_bro_blocks):
            k = f'2_bro/{i}/'
            r = F.silu(lin(rms(h, p[k+'n1']), k+'w1'))
            h = h + .5*lin(F.silu(rms(r, p[k+'n2'])), k+'w2')
        raw = lin(rms(h, p['2_bro/final_n']), '3_out/heads').reshape(-1, 2, 105)
        long, short, wdl = (.5*(t[:, 0]+t[:, 1].flip(-1)) for t in raw.split((51, 51, 3), -1))
        return ValueOutput(long, short, wdl+wdl_prior_logits(v, draw), b, scale)
