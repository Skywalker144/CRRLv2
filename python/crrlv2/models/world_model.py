"""Training-only predictors. No outcome, opponent action or label enters the policy."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import anci

MODES = ('legacy', 'belief_v2', 'spr_self', 'spr_both', 'hybrid')
SPR = ('spr_self', 'spr_both', 'hybrid')
BELIEF = ('belief_v2', 'hybrid')
HORIZONS = (2, 6, 12, 20)
BOARD_HORIZONS = (4, 8)
LATENT = 64
ENTITY_CLASSES = 1536
TEACHER = ('0_input/ids', 'aux_wm/frame', 'aux_wm/project')
PREFIXES = ('aux_wm/', 'aux_belief_v2/')


def shapes(cfg, mode):
    d, g = cfg.d_plan, cfg.grid_c//2
    params = {}
    if mode in BELIEF:
        params.update({'aux_belief_v2/deck': (d,124), 'aux_belief_v2/cycle': (d,124*5),
                       'aux_belief_v2/elixir': (d,16)})
    if mode in SPR:
        # No teacher consumes recurrent state. Its public frame encoder shares the
        # online ID table and the two learned projections used to build z.
        params.update({'aux_wm/frame': (3*64+32+2*16,LATENT), 'aux_wm/project': (LATENT,LATENT),
                       'aux_wm/context': (d,LATENT), 'aux_wm/self': (64+11,LATENT),
                       'aux_wm/transition': (2*LATENT,2*LATENT),
                       'aux_wm/predict': (LATENT,LATENT),
                       'aux_wm/cells': (g,6), 'aux_wm/film': (LATENT,2*g),
                       'aux_wm/event': (LATENT,2*ENTITY_CLASSES),
                       'aux_wm/arrival': (LATENT,1)})
        if mode == 'spr_both':
            params['aux_wm/opponent'] = (11,LATENT)
        if cfg.name in anci.PROFILES:
            params['aux_wm/anci_future'] = (anci.WIDTH,LATENT)
    return params


def install(actor, mode, seed):
    if mode not in MODES or (mode != 'legacy' and not getattr(actor,'stateful',False)):
        raise ValueError('Wave 3 heads require an A1 recurrent policy')
    old = getattr(actor,'aux_mode','legacy')
    if old == mode:
        return
    if old != 'legacy':
        raise ValueError('Cannot change a live training head layout')
    rng = np.random.Generator(np.random.PCG64(seed).jumped(3))
    device = next(actor.parameters()).device
    for name, shape in shapes(actor.cfg,mode).items():
        data = rng.standard_normal(shape).astype(np.float32)/math.sqrt(shape[0])
        actor.p[name] = nn.Parameter(torch.as_tensor(data,device=device))
    actor.aux_mode = mode


def belief_logits(p, context):
    deck, cycle, elixir = (context @ p['aux_belief_v2/'+key] for key in ('deck','cycle','elixir'))
    return deck, cycle.unflatten(-1,(124,5)), elixir


def frame_encoder(p, u):
    """Encodes just one strict public frame, invariant to entity-slot permutations."""
    h = u[:,:88]
    live = (h & 65536) != 0
    tok = F.embedding((h & 65535).long(),p['0_input/ids'])
    dyn = u[:,384:3200].view(torch.bfloat16).reshape(-1,88,64)
    own = dyn[:,40:,0] > .5
    def pool(v, mask):
        return (v*mask[...,None]).sum(1)/mask.sum(1,True).clamp_min(1).sqrt()
    ally, enemy = [pool(tok[:,40:],live[:,40:] & side) for side in (own,~own)]
    hand = pool(tok[:,1:6],live[:,1:6])
    attrs = dyn[:,40:,:16].float()
    physical = [pool(attrs,live[:,40:] & side) for side in (own,~own)]
    x = torch.cat((hand,ally,enemy,dyn[:,0,:32].float(),*physical),-1)
    return F.silu(x @ p['aux_wm/frame']) @ p['aux_wm/project']


@torch.no_grad()
def encode_targets(teacher, packed):
    # Iterate over time to avoid materializing a full contiguous public ring.
    return torch.stack([frame_encoder(teacher,v.flatten(0,1)).view(v.size(0),v.size(1),-1)
                        for v in packed.unbind(1)],1)


def _intent(a):
    slot,tile,even = a.long().unbind(-1)
    play = ((slot>=1)&(slot<=4)).float()
    xy = torch.stack(((tile%18+.5-.5*even)/9-1,(tile//18+.5-.5*even)/16-1),-1)
    return torch.cat(((slot[...,None]==torch.arange(7,device=a.device)).float(),
                      xy*play[...,None],even[...,None].float(),play[...,None]),-1)


def predict(p, features, b):
    """Free-running action-conditioned transitions. Never teacher-force future states."""
    z = frame_encoder(p,b['packed']) + features['decision'][:,0] @ p['aux_wm/context']
    if 'aux_wm/anci_future' in p:
        z = z + features['anci_future'] @ p['aux_wm/anci_future']
    z = F.layer_norm(z,(LATENT,))
    a = b['wm_self']
    card = F.embedding(a[...,3].long(),p['0_input/ids'])*(a[...,0:1]!=0)
    u = torch.cat((_intent(a[...,:3]),card),-1) @ p['aux_wm/self']
    if 'wm_opp' in b:
        u = u + _intent(b['wm_opp']) @ p['aux_wm/opponent']
    future = {}
    for h, control in enumerate(u.unbind(1),1):
        gate, proposal = (torch.cat((z,control),-1) @ p['aux_wm/transition']).chunk(2,-1)
        z = F.layer_norm(z + gate.sigmoid()*proposal.tanh(),(LATENT,))
        if h in HORIZONS or h in BOARD_HORIZONS:
            future[h] = z
    prediction = torch.stack([future[h] for h in HORIZONS],1) @ p['aux_wm/predict']
    board = features['board']
    left,right = board.chunk(2,-1)
    spatial = .5*(left+right)
    at = torch.stack([future[h] for h in BOARD_HORIZONS],1)
    w,bias = (at @ p['aux_wm/film']).chunk(2,-1)
    cells = F.silu(spatial[:,None]*(1+w[:,:,None]) + bias[:,:,None]) @ p['aux_wm/cells']
    event = future[2] @ p['aux_wm/event']
    arrival = (future[2] @ p['aux_wm/arrival']).squeeze(-1)
    return prediction,cells,event,arrival
