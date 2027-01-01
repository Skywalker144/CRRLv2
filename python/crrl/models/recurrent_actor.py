"""A1 research policies. Only lightweight recurrent updates scan time."""
from functools import partial
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import spatial
from ._parameters import ApexConfig, AUX_DIMS, _actor_parameters
from .apex import ActorBackbone
from .apex_deploy import _pair
from .primitives import BF16, COMPENSATED, attention, precision, project, rms
from .recurrent_state import GRU_WIDTHS, G_CHANNELS, zero_state
from .recurrent_symmetry import canonical_history, orient_state, restore_history
from .symmetry import sanitize_public_obs

WIDTH = 64
ECHO_DIM = 80


def research_shapes(name):
    cfg = ApexConfig(name)
    p = _actor_parameters(cfg, None)
    d, c, g = cfg.d_plan, WIDTH, G_CHANNELS
    p['echo/decision'] = (ECHO_DIM,d)
    p['echo/tile'] = (ECHO_DIM,cfg.c_tile)
    p.update({'grid32/send':(d,g//2), 'grid32/aux':(d,g//2), 'grid32/geo':(13,g//2),
              'grid32/input/pair':(g,c//2), 'grid32/read':(c//2,d), 'grid32/coarse':(c,d),
              'grid32/ent_up':(d,4*d), 'grid32/ent_down':(2*d,d), 'grid32/tile':(c//2,cfg.c_tile)})
    for dilation in (1,2,4):
        prefix = f'grid32/d{dilation}/'
        p[prefix+'conv'] = (3,3,c,c//2)
        p[prefix+'up/pair'] = (c,c)
        p[prefix+'down/pair'] = (2*c,c//2)
    p['grid32/motion/pair'] = (3*g,c//2)
    if name in GRU_WIDTHS:
        h = GRU_WIDTHS[name]
        p.update({'gru/inv/x':(3*d,3*h), 'gru/inv/h':(h,3*h),
                  'gru/inv/bias':(3*h,), 'gru/planner':(h,d)})
    return p


def _cpu_projection(b, x, w, mode, *, compensate=False):
    """Keep GEMM geometry identical to step() in the CPU sequence reference."""
    if len(x) <= b or w.ndim != 2:
        return project(x,w,mode,compensate=compensate)
    xs = x.unflatten(0,(b,-1)).unbind(1)
    # Preserve project()'s choice between folded mm and strided bmm.
    if x.ndim == 3 and x.stride(0) == x.size(1)*x.stride(1):
        xs = [row.contiguous() for row in xs]
    return torch.stack([project(row,w,mode,compensate=compensate) for row in xs],1).flatten(0,1)


def _cell(projected, prev, p, prefix, mm):
    a, b, n = projected.chunk(3,-1)
    r, z, h = mm(prev, p[prefix+'h']).chunk(3,-1)
    return torch.lerp((n + (a+r).sigmoid()*h).tanh(), prev, (b+z).sigmoid())


def _enemy_context(dec, ent, dyn, ev):
    # The tail is 48 entities. Skip the six tower slots.
    enemy = ev[:,6:] & (dyn[:,-42:,0] == 0)
    masks = torch.stack((enemy,enemy & (dyn[:,-42:,16] > 0)),1)
    pooled = (ent[:,None,6:] * masks[...,None]).sum(2)
    pooled = pooled * masks.sum(2,keepdim=True).float().clamp_min(1).rsqrt()
    return torch.cat((rms(dec[:,0]), pooled.flatten(1)),1)


def _invariant_gru(context, reset, hidden, p, mm):
    # Project all inputs in one GEMM. Only the recurrent product is serial.
    x = mm(context,p['gru/inv/x']) + p['gru/inv/bias']
    history = []
    for t, step in enumerate(x.unflatten(0,reset.shape).unbind(1)):
        hidden = _cell(step,hidden.masked_fill(reset[:,t,None],0),p,'gru/inv/',mm)
        history.append(hidden)
    return mm(torch.stack(history,1).flatten(0,1),p['gru/planner']), hidden


class RecurrentActor(ActorBackbone):
    def __init__(self, name, *, seed=0, mode=BF16, wait_bias_init=0., enabled_aux=()):
        super().__init__(ApexConfig(name),seed=seed, mode=mode, wait_bias_init=wait_bias_init)
        self.enabled_aux = frozenset(enabled_aux)
        if self.enabled_aux - AUX_DIMS.keys():
            raise ValueError('Unknown auxiliary head')
        rng = np.random.Generator(np.random.PCG64(seed).jumped())
        weights = {}
        for key, shape in research_shapes(name).items():
            if key in self.p:
                weights[key] = self.p[key]
                continue
            if key.startswith('echo/') or key == 'gru/planner' or key.endswith('/bias'):
                w = torch.zeros(shape)
            else:
                scale = .5/math.sqrt(math.prod(shape[:-1]))
                w = torch.from_numpy((rng.standard_normal(shape)*scale).astype(np.float32))
            weights[key] = nn.Parameter(w)
        # Append the new head after the original draws so its ablation
        # preserves every shared parameter and the value initialization.
        for key in sorted(self.enabled_aux, key=lambda k: (k == 'self_cycle', k)):
            shape = (self.cfg.d_plan, AUX_DIMS[key])
            w = rng.standard_normal(shape).astype(np.float32) * (.25/math.sqrt(shape[0]))
            weights['aux/'+key] = nn.Parameter(torch.from_numpy(w))
        self.p = nn.ParameterDict(weights)
        self.register_buffer('terrain', spatial.native_terrain(self.geo))

    def initial_state(self, batch_size, device):
        return zero_state(self.cfg.name, batch_size, device)

    @property
    def deploy_count(self):
        from .registry import public_parameter_keys
        return sum(self.p[k].numel() for k in public_parameter_keys(self))

    @staticmethod
    def expand_weight(key, w):
        return spatial.expand_spatial(key,w) if key.startswith('grid32/') else w

    def _echo(self, echo, p, mode, projection):
        slot, tile, ids, cost, form, even, submitted = echo.unbind(-1)
        xy, card = spatial.echo_location(echo)
        onehot = (slot[:,None] == torch.arange(7, device=echo.device))
        flags = torch.stack((submitted, slot > 0, card, slot >= 5, cost*.1, form*.25,
                             even, xy[:,0].abs()/9*card, xy[:,1]/32*card), -1)
        features = torch.cat((p['0_input/ids'][ids.long()]*(slot>0)[:,None],onehot,flags), -1)
        features = features*submitted[:,None]
        at = spatial.splat_weights(xy[:,None], card[:,None]).view(-1,32,18,1)
        delta = (projection(features,p['echo/decision'],mode),
                 at*projection(features,p['echo/tile'],mode)[:,None,None])
        return delta

    def _native(self, u, state, reset, ties, delta, p, mode, enabled, projection):
        b, k = reset.shape
        cfg = self.cfg

        def mm(x, w):
            return projection(x,w,mode)

        def lin(x,key):
            w = p[key]
            compensate = mode == COMPENSATED and min(w.shape) >= 64 and key.startswith(('1_entity/','3_plan/','grid32/'))
            return projection(x,w,mode,compensate=compensate)

        x,dyn,live,now,aux,even,spell,mask,avail = self._decode_public(u,p)
        dv,ev = live[:,:16],live[:,16:]
        dec = (lin(x[:,:16],'0_input/dec_in')+p['0_input/dec_slots']+delta[0][:,None])*dv[...,None]
        ent = lin(x[:,16:],'0_input/ent_in')*ev[...,None]
        pb = lin(_pair(now),'1_entity/pair_w')
        pb = pb.view(len(x),48,48,cfg.ent_layers,cfg.ent_heads).permute(3,0,4,1,2)
        for i in range(cfg.ent_layers):
            key = f'1_entity/{i}/'
            qkv = lin(rms(ent,p[key+'n1']),key+'qkv').chunk(3,-1)
            ent = ent+.5*lin(attention(*qkv,ev,cfg.ent_heads,mode,pb[i]),key+'o')
            gate, up = lin(rms(ent,p[key+'n2']),key+'gate_up').chunk(2,-1)
            ent = (ent+.5*lin(F.silu(gate)*up,key+'down'))*ev[...,None]
        ent = rms(ent,p['1_entity/final_n'])
        weights = spatial.splat_weights(*now)
        sent = mm(weights,lin(ent,'grid32/send'))
        aw = spatial.splat_weights(*aux)
        sent = sent+mm(aw,lin(rms(dec[:,9:15]),'grid32/aux'))
        terrain = project(self.terrain,p['grid32/geo'],mode)  # Static, no seat or time axis.
        grid = sent.view(len(x),32,18,1,-1)+torch.stack((terrain,terrain.flip(1)),2)
        grid = grid.flatten(-2)
        base = lin(grid,'grid32/input/pair')
        fields,updates = spatial.differences(grid.unflatten(0,(b,k)),dv[:,0].view(b,k),reset,state,ties)
        motion = fields.flatten(0,1).unflatten(-1,(2,-1))[...,G_CHANNELS//2:].flatten(-2)
        base = base+lin(motion,'grid32/motion/pair')
        grid = spatial.blocks(base,p,mode)
        left,right = grid.chunk(2,-1)
        read = mm(weights.transpose(1,2), (.5*(left+right)).flatten(1,2))
        ent = ent+lin(read,'grid32/read')
        gate,up = lin(rms(ent),'grid32/ent_up').chunk(2,-1)
        ent = rms(ent+.5*lin(F.silu(gate)*up,'grid32/ent_down'))*ev[...,None]
        plan,updates['h_inv'] = _invariant_gru(_enemy_context(dec,ent,dyn,ev),reset,state['h_inv'],p,mm)
        dec = (dec+plan[:,None])*dv[...,None]
        norm = grid.view(len(x),16,2,9,2,WIDTH).mean((2,4)).flatten(1,2)
        a,both = norm.view(len(x),4,4,3,3,WIDTH).mean((2,4)).chunk(2,-1)
        coarse = lin(torch.cat((.5*(a+both),(a-both).abs()),-1).flatten(1,2),'grid32/coarse')
        dec = self._planner(p,lin,mode,dec,ent,coarse,dv,ev)
        left,right = grid.chunk(2,-1)
        fine = rms(lin(.5*(left+right),'grid32/tile'))+delta[1]
        out = self._heads(p,lin,mm,dec,dyn,dv,even,spell,mask,avail,fine,enabled)
        return out, dict(state, **updates)

    def forward(self, obs, state, prev_actions, reset_mask, enabled_aux=(), *, return_features=False):
        if obs.ndim != 3 or obs.shape[-1] != 3712 or obs.dtype not in (torch.int32,torch.uint32):
            raise ValueError('Expected [batch,time,3712] Player View observations')
        b,k = obs.shape[:2]
        if not k or prev_actions.shape != (b,k,7) or reset_mask.shape != (b,k):
            raise ValueError('Invalid recurrent input')
        if not self.enabled_aux.issuperset(enabled_aux):
            raise ValueError('Requested disabled auxiliary head')
        echo = prev_actions.masked_fill(reset_mask[...,None],0)
        u = sanitize_public_obs(obs.flatten(0,1).view(torch.int32))
        u, aligned, history = canonical_history(u,echo,reset_mask,state['orientation'])
        state = orient_state(state, history[:,0]<0)
        with precision(self.mode):
            p = getattr(self,'_rollout_weights',None)
            if p is None:
                p = {key:self.expand_weight(key,w) for key,w in self.p.items()}
            projection = partial(_cpu_projection,b) if k > 1 and u.device.type == 'cpu' else project
            delta = self._echo(aligned.flatten(0,1),p,self.mode,projection)
            args = (u,state,reset_mask,history==0,delta,p,self.mode,enabled_aux,projection)
            if return_features:
                out,state,features = self._native(*args, return_features=True)
            else:
                out,state = self._native(*args)
        out = restore_history(out,u,history)
        state = orient_state(state,history[:,-1]<0)
        state.update(orientation=history[:,-1],echo=echo[:,-1])
        if return_features:
            # The training head needs the orientation at the prediction origin.
            return out.reshape(b,k),state,(*features,history.flatten())
        return out.reshape(b,k),state
