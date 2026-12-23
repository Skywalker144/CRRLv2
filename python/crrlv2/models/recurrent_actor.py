"""A1 research policies. Only lightweight recurrent updates scan time."""
from dataclasses import dataclass, replace
from functools import partial
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import anci, associative_memory, spatial, rs_loop
from ._parameters import ApexConfig, _actor_parameters
from .apex import ApexActor
from .apex_deploy import _pair
from .primitives import BF16, COMPENSATED, attention, expand, precision, project, rms
from .recurrent_state import (FULL_PROFILES, GRU_WIDTHS, LOOP_DEPTHS, G_CHANNELS, PROFILES, action_echo, choose, record_action,
                              reset_rows, zero_state)
from .recurrent_symmetry import canonical_history, orient_state, restore_history
from .registry import A1, reshape_output
from .symmetry import sanitize_public_obs

WIDTH = 64
ECHO_DIM = 80


@dataclass(frozen=True)
class ResearchConfig(ApexConfig):
    def __post_init__(self):
        if self.name == 'rs_3m_gru':
            for key,value in dict(d_ent=192,d_plan=192,ent_layers=2,plan_layers=2,
                                  ent_heads=4,plan_heads=4,ent_ff=384,plan_ff=480,
                                  grid_c=WIDTH,c_tile=16).items():
                object.__setattr__(self,key,value)
            return
        base = ApexConfig('apex_10m')
        for key in ('d_ent','d_plan','ent_ff','plan_ff','c_tile'):
            object.__setattr__(self, key, getattr(base,key))
        object.__setattr__(self, 'grid_c', base.grid_c if self.name == PROFILES[0] else WIDTH)


def research_shapes(name):
    cfg = ResearchConfig(name)
    p = _actor_parameters(cfg, None)
    d, c, g = cfg.d_plan, WIDTH, G_CHANNELS
    p['echo/decision'] = (ECHO_DIM,d)
    p['echo/tile'] = (ECHO_DIM,cfg.c_tile)
    if name == PROFILES[0]:
        return p
    for key in list(p):
        if (key.startswith('2_grid/') and key != '2_grid/aux_spatial_half') or key in (
                '4_heads/fine_sym_dw', '4_heads/cf_proj', '4_heads/alpha_phys','4_heads/opt_cf_proj'):
            del p[key]
    p.update({'grid32/send':(d,g//2), 'grid32/aux':(d,g//2), 'grid32/geo':(13,g//2),
              'grid32/input/pair':(g,c//2), 'grid32/read':(c//2,d), 'grid32/coarse':(c,d),
              'grid32/ent_up':(d,4*d), 'grid32/ent_down':(2*d,d), 'grid32/tile':(c//2,cfg.c_tile)})
    for dilation in (1,2,4):
        prefix = f'grid32/d{dilation}/'
        p[prefix+'conv'] = (3,3,c,c//2)
        p[prefix+'up/pair'] = (c,c)
        p[prefix+'down/pair'] = (2*c,c//2)
    if name in PROFILES[2:]:
        p['grid32/motion/pair'] = (3*g,c//2)
    if name in GRU_WIDTHS:
        h = GRU_WIDTHS[name]
        p.update({'gru/inv/x':(3*d,3*h), 'gru/inv/h':(h,3*h),
                  'gru/inv/bias':(3*h,), 'gru/planner':(h,d)})
    if name in FULL_PROFILES:
        for key, inp, hidden in [('inv',2*d+c+256,256),('side',c+256,128)]:
            p['gru/'+key+'/x'] = (inp,3*hidden)
            p['gru/'+key+'/h'] = (hidden,3*hidden)
            p['gru/'+key+'/bias'] = (3*hidden,)
        p['gru/planner'] = (512,d)
        p['gru/grid'] = (128,c)
    if name in anci.PROFILES:
        p.update(anci.shapes(cfg))
    if name == rs_loop.PROFILE:
        p.update(rs_loop.shapes(cfg))
    if name in anci.SMOOTH or name == rs_loop.PROFILE:
        p.update({'history/current': (d,64), 'history/context': (d,64),
                  'history/intent': (ECHO_DIM,64), 'history/out': (64,1)})
    if name in associative_memory.PROFILES:
        p.update(associative_memory.shapes(cfg))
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


def _update(x, prev, p, prefix, mm):
    return _cell(mm(x, p[prefix+'x']) + p[prefix+'bias'], prev, p, prefix, mm)


def _cell(projected, prev, p, prefix, mm):
    a, b, n = projected.chunk(3,-1)
    r, z, h = mm(prev, p[prefix+'h']).chunk(3,-1)
    return torch.lerp((n + (a+r).sigmoid()*h).tanh(), prev, (b+z).sigmoid())


def _enemy_context(dec, ent, dyn, ev):
    # Post-motion entities start at token 40. Exclude the six tower slots.
    enemy = ev[:,6:] & (dyn[:,46:,0] == 0)
    masks = torch.stack((enemy,enemy & (dyn[:,46:,16] > 0)),1)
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


def _summary(left, right):
    return torch.cat((left+right, (left-right).abs()), -1)


def _macro(context, lanes, reset, ties, state, p, mm):
    inv, l, r = state.h_inv, state.h_l, state.h_r
    outputs, spatial_out = [], []
    for t in range(reset.size(1)):
        keep = ~reset[:,t,None]
        inv, l, r = (torch.where(keep,x,0.) for x in (inv,l,r))
        # Both side updates use the same old invariant state and the same matrix.
        side_x = torch.cat((lanes[:,t], inv[:,None].expand(-1,2,-1)), -1)
        inv_x = torch.cat((context[:,t], _summary(l,r)), -1)
        inv = _update(inv_x, inv, p, 'gru/inv/', mm)
        l,r = _update(side_x, torch.stack((l,r),1), p, 'gru/side/', mm).unbind(1)
        if ties is not None:
            avg = .5*(l+r)
            l,r = (choose(ties[:,t], avg, x) for x in (l,r))
        outputs.append(torch.cat((inv,_summary(l,r)), -1))
        spatial_out.append(torch.stack((l,r),1))
    summary = torch.stack(outputs,1).flatten(0,1)
    plan = mm(summary, p['gru/planner'])
    sides = mm(torch.stack(spatial_out,1).flatten(0,1), p['gru/grid'])
    left, right = sides.unbind(1)
    direction = torch.stack((left,right.roll(WIDTH//2,-1)),1)
    return plan, direction, dict(h_inv=inv,h_l=l,h_r=r), summary


class RecurrentActor(ApexActor):
    stateful = True

    def __init__(self, name, *, seed=0, mode=BF16, aux_mode='legacy', **kwargs):
        # The parent initializes all shared layers from this configuration,
        # including unit RMS scales and the optional action prior.
        base = ResearchConfig(name) if name == 'rs_3m_gru' else 'apex_10m'
        super().__init__(base, seed=seed, mode=mode, **kwargs)
        if self.observation != A1 or name not in PROFILES:
            raise ValueError('Research profiles require A1')
        self.cfg = ResearchConfig(name)
        self.loop_planner = name == rs_loop.PROFILE
        self.history_head = self.loop_planner or name in anci.SMOOTH
        if self.loop_planner:
            self.register_buffer('coarse_xy',rs_loop.centers(),persistent=False)
        if name in LOOP_DEPTHS:
            self.think_loops_max = self.think_loops_eval = LOOP_DEPTHS[name]
        self.native = name != PROFILES[0]
        self.motion = name in PROFILES[2:]
        self.invariant_gru = name in GRU_WIDTHS
        self.memory = self.invariant_gru or name in FULL_PROFILES
        self.associative = name in associative_memory.PROFILES
        rng = np.random.Generator(np.random.PCG64(seed).jumped())
        weights = {}
        for key, shape in research_shapes(name).items():
            if key in self.p and tuple(self.p[key].shape) == shape:
                weights[key] = self.p[key]
                continue
            if key.startswith('mem/'):
                w = associative_memory.initialize(key,shape,rng)
            elif key in ('history/out',rs_loop.UP) or key in anci.ZERO or key.startswith('echo/') or key in ('gru/planner','gru/grid') or key.endswith('/bias'):
                w = torch.zeros(shape)
            else:
                scale = .5/math.sqrt(math.prod(shape[:-1]))
                w = torch.from_numpy((rng.standard_normal(shape)*scale).astype(np.float32))
            weights[key] = nn.Parameter(w)
        self.p = nn.ParameterDict(weights)
        if self.native:
            self.register_buffer('terrain', spatial.native_terrain(self.geo))
        if aux_mode != 'legacy':
            from .world_model import install
            install(self,aux_mode,seed)

    @property
    def deploy_count(self):
        from .registry import public_parameter_keys
        return sum(self.p[k].numel() for k in public_parameter_keys(self))

    @staticmethod
    def expand_weight(key, w):
        return spatial.expand_spatial(key,w) if key.startswith('grid32/') else expand(key,w)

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
        return (*delta,features,submitted) if self.history_head else delta

    def _native(self, u, o, state, reset, ties, delta, p, mode, auxiliary, return_features,
                anci_residual, residual_stats, projection, think_loops, disable_loop_messages):
        b, k = reset.shape
        cfg = self.cfg

        def mm(x, w):
            return projection(x,w,mode)

        def lin(x,key):
            w = p[key]
            compensate = mode == COMPENSATED and min(w.shape) >= 64 and key.startswith(('1_entity/','3_plan/','grid32/'))
            return projection(x,w,mode,compensate=compensate)

        x,dyn,live,now,future,edge,aux,even,spell,mask,avail,_ = self._decode_public(u,o)
        dv,rv,ev = live[:,:24],live[:,24:40],live[:,40:]
        dec = (lin(x[:,:24],'0_input/dec_in')+p['0_input/dec_slots']+delta[0][:,None])*dv[...,None]
        rec = lin(x[:,24:40],'0_input/rec_in')*rv[...,None]
        ent = lin(x[:,40:],'0_input/ent_in')*ev[...,None]
        pb = lin(_pair(now,future,edge),'1_entity/pair_w')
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
        aw = spatial.splat_weights(aux[0][:,:6],aux[1][:,:6])
        sent = sent+mm(aw,lin(rms(dec[:,9:15]),'grid32/aux'))
        terrain = project(self.terrain,p['grid32/geo'],mode)  # Static, no seat or time axis.
        grid = sent.view(len(x),32,18,1,-1)+torch.stack((terrain,terrain.flip(1)),2)
        grid = grid.flatten(-2)
        updates = {}
        base = lin(grid,'grid32/input/pair')
        if self.motion:
            fields,updates = spatial.differences(grid.unflatten(0,(b,k)),dv[:,0].view(b,k),reset,state,ties)
            motion = fields.flatten(0,1).unflatten(-1,(2,-1))[...,G_CHANNELS//2:].flatten(-2)
            base = base+lin(motion,'grid32/motion/pair')
        grid = spatial.blocks(base,p,mode)
        left,right = grid.chunk(2,-1)
        read = mm(weights.transpose(1,2), (.5*(left+right)).flatten(1,2))
        ent = ent+lin(read,'grid32/read')
        gate,up = lin(rms(ent),'grid32/ent_up').chunk(2,-1)
        ent = rms(ent+.5*lin(F.silu(gate)*up,'grid32/ent_down'))*ev[...,None]
        if self.invariant_gru:
            plan,updates['h_inv'] = _invariant_gru(_enemy_context(dec,ent,dyn,ev),reset,state.h_inv,p,mm)
            dec = (dec+plan[:,None])*dv[...,None]
        elif self.memory:
            # The two horizontal halves are described in lane-local coordinates.
            lane_l, lane_r = grid.view(len(x),32,2,9,WIDTH).mean((1,3)).unbind(1)
            lanes = torch.stack((lane_l,lane_r.roll(WIDTH//2,-1)),1)
            context = torch.cat((rms(dec[:,0]),ent.sum(1)/ev.sum(1,True).clamp_min(1),lanes.mean(1)), -1)
            plan, sides, memory, summary = _macro(context.unflatten(0,(b,k)),lanes.unflatten(0,(b,k)),
                                         reset,ties,state,p,mm)
            updates.update(memory)
            dec = (dec+plan[:,None])*dv[...,None]
            grid = grid+sides.repeat_interleave(9,dim=1)[:,None]
            if self.associative:
                residual,updates['mem'] = associative_memory.forward(
                    ent,ev & now[1],now[0],dec,lanes,state.mem,reset,ties,p,mm)
                dec = dec+residual[:,None]*dv[...,None]
        norm = grid.view(len(x),16,2,9,2,WIDTH).mean((2,4)).flatten(1,2)
        a,both = norm.view(len(x),4,4,3,3,WIDTH).mean((2,4)).chunk(2,-1)
        coarse = lin(torch.cat((.5*(a+both),(a-both).abs()),-1).flatten(1,2),'grid32/coarse')
        if self.loop_planner:
            y = rs_loop.planner(p,lin,mode,dec,ent,rec,coarse,dv,ev,rv,now,self.coarse_xy,
                                think_loops,self.think_loops_max,disable_loop_messages,residual_stats)
        else:
            dec = self._planner(p,lin,mode,dec,ent,rec,coarse,dv,ev,rv,None)
        left,right = grid.chunk(2,-1)
        fine = rms(lin(.5*(left+right),'grid32/tile'))+delta[1]
        if self.loop_planner:
            initial_fine = fine
            dec,fine = rs_loop.coda(y,initial_fine,p,lin)
        review = None
        if self.cfg.name in anci.PROFILES and anci_residual is not False:
            valid = ev & now[1]
            if cfg.name == anci.LOOP:
                evolved = None
                def review(proposal,local):
                    nonlocal evolved
                    result,evolved = anci.loop_review(
                        proposal,local,mask,dec,even,spell,ent,read,summary,now[0],valid,
                        p,lin,mode,anci_residual,residual_stats,think_loops,self.think_loops_max)
                    return result
            else:
                bank = anci.entity_bank(ent,read,summary,valid,lin,mode)
                def review(proposal,local):
                    return anci.review(proposal,local,mask,dec,even,spell,bank,now[0],valid,
                                       lin,mode,anci_residual,residual_stats,smooth=cfg.name in anci.SMOOTH,
                                       normalize=cfg.name == anci.V2N)

        def history_head(decisions):
            if not self.history_head:
                return None
            # EMPTY has no interaction. WAIT is a genuine submitted intent.
            intent = lin(delta[2],'history/intent')
            context = lin(rms(decisions[:,0]),'history/context')
            def history(tokens):
                current = lin(rms(tokens),'history/current')
                hidden = F.silu(current+context[:,None])*intent[:,None]
                return lin(hidden,'history/out').squeeze(-1)*delta[3][:,None]
            return history
        history = history_head(dec)
        out = self._heads(p,lin,mm,dec,ent,rec,coarse,dyn,dv,even,spell,mask,avail,None,
                          norm,fine,auxiliary,None,review,history)
        # Offline sweeps share the trunk, candidate ranking and every loop prefix.
        if residual_stats is not None and 'exits' in residual_stats:
            for trace in residual_stats['exits'].values():
                if self.loop_planner:
                    exit_dec,exit_fine = rs_loop.coda(trace['hidden'],initial_fine,p,lin)
                    trace['output'] = self._heads(p,lin,mm,exit_dec,ent,rec,coarse,dyn,dv,even,spell,
                                                  mask,avail,None,norm,exit_fine,False,None,None,history_head(exit_dec))
                    continue
                readout = trace.pop('readout')
                trace['output'] = self._heads(p,lin,mm,dec,ent,rec,coarse,dyn,dv,even,spell,mask,avail,
                                              None,norm,fine,False,None,lambda *_: readout,history)
        if return_features:
            out.features = dict(decision=dec, board=norm)
            if review is not None:
                if cfg.name != anci.LOOP:
                    evolved = bank[...,anci.WIDTH:]
                out.features['anci_future'] = evolved.sum(1)/valid.sum(1,True).clamp_min(1)
        return out, replace(state, **updates)

    def _sequence(self, packed, oracle, state, *, actions=None, prev_actions=None, reset_before=None,
                  mode=None, auxiliary=None, exact_z2=False, return_features=False, anci_residual=True,
                  residual_stats=None, think_loops=None, disable_loop_messages=False):
        if not self.loop_planner and disable_loop_messages is not False:
            raise ValueError('Message intervention requires rs_loop_10m')
        if self.cfg.name in LOOP_DEPTHS:
            if think_loops is None:
                think_loops = self.think_loops_eval
            if isinstance(think_loops,torch.Tensor):
                if (think_loops.ndim or think_loops.dtype not in (torch.int32,torch.int64)
                        or think_loops.device != packed.device):
                    raise ValueError('Expected scalar integer think_loops on the input device')
                # GPU values are checked on the host before rollout. Never sync
                # a captured graph to read its scalar depth.
                if packed.device.type == 'cpu' and not 1 <= int(think_loops) <= self.think_loops_max:
                    raise ValueError('Static depth exceeds the training range')
            elif type(think_loops) is not int or think_loops < 1:
                raise ValueError('Expected positive think_loops')
        elif think_loops is not None:
            raise ValueError('think_loops requires a loop profile')
        # Top-K is discontinuous at the cutoff. A mirrored tie must be broken
        # in the same history frame, including during training and deployment.
        exact_z2 = exact_z2 or self.invariant_gru or self.associative or self.loop_planner or self.cfg.name in anci.PROFILES
        b,k = packed.shape[:2]
        if packed.shape != (b,k,3712) or k == 0 or oracle.numel():
            raise ValueError('Expected A1 [B,K,3712] and empty Oracle')
        if state is None:
            state = zero_state(self.cfg.name,b,packed.device)
        reset = (torch.zeros((b,k),dtype=torch.bool,device=packed.device)
                 if reset_before is None else reset_before)
        if packed.dtype not in (torch.uint32,torch.int32) or reset.dtype != torch.bool:
            raise TypeError('Expected integer Schema words and boolean reset mask')
        if prev_actions is None:
            if k > 1 and actions is None:
                raise ValueError('Provide sampled actions for sequence replay')
            prev_actions = state.echo[:,None]
            if k > 1:
                prev_actions = torch.cat((prev_actions, action_echo(packed[:,:-1],actions[:,:-1])),1)
        if prev_actions.shape != (b,k,7) or reset.shape != (b,k):
            raise ValueError('Invalid replay shape')
        echo = prev_actions.masked_fill(reset[...,None],0)
        if reset_before is not None:
            state = reset_rows(state,reset[:,0])
        u = sanitize_public_obs(packed.flatten(0,1).view(torch.int32),strict_human_obs=True)
        canonical, aligned, history = canonical_history(u,echo,reset,state.orientation)
        ties = None
        if exact_z2:
            u = canonical
            state = orient_state(state, history[:,0]<0)
            ties = history == 0
        else:
            aligned = echo
        mode = mode or self.mode
        aux = self.training if auxiliary is None else auxiliary
        with precision(mode):
            p = getattr(self,'_rollout_weights',None)
            if p is None:
                p = ({key:self.expand_weight(key,w) for key,w in self.p.items()}
                     if self.native else self.p)
            cpu_sequence = (self.invariant_gru or self.associative or self.history_head) and k > 1 and u.device.type == 'cpu'
            projection = partial(_cpu_projection,b) if cpu_sequence else project
            delta = self._echo(aligned.flatten(0,1),p,mode,projection)
            o = oracle.flatten(0,1)
            if self.native:
                out,state = self._native(u,o,state,reset,ties,delta,p,mode,aux,return_features,
                                         anci_residual,residual_stats,projection,think_loops,disable_loop_messages)
            else:
                out = self._policy(u,o,mode,aux,return_features,delta)
        if exact_z2:
            out = restore_history(out,u,history,physical_board=self.invariant_gru or self.associative or self.loop_planner)
            if residual_stats is not None:
                for trace in residual_stats.get('exits',{}).values():
                    restore_history(trace['output'],u,history)
            state = orient_state(state, history[:,-1]<0)
        state = replace(state,orientation=history[:,-1],echo=echo[:,-1])
        if actions is not None:
            state = record_action(state,packed[:,-1],actions[:,-1])
        return out,state

    def step(self, packed, oracle, state=None, *, reset_before=None, **kwargs):
        if oracle is None:
            oracle = packed[:,:0]
        reset = None if reset_before is None else reset_before[:,None]
        return self._sequence(packed[:,None],oracle[:,None],state,reset_before=reset,**kwargs)

    def forward_sequence(self, packed, oracle, state=None, **kwargs):
        if oracle is None:
            oracle = packed[...,:0]
        out,state = self._sequence(packed,oracle,state,**kwargs)
        return reshape_output(out,*packed.shape[:2]),state

    def forward(self, packed, oracle, *, state=None, reset_before=None, **kwargs):
        if packed.ndim == 3:
            return self._sequence(packed,oracle,state,reset_before=reset_before,**kwargs)
        return self.step(packed,oracle,state,reset_before=reset_before,**kwargs)[0]
