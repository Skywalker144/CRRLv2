"""Amortized neural counterfactual imagination over public entities and card proposals.

All tensors belong to one policy call. No environment, reference maps or action
labels are consulted. A candidate is a hypothesis, never a submitted intent.
"""
import torch
from torch.nn import functional as F

from .primitives import attention, rms

PROFILE = 'anci_10m_full'
MEM_PROFILE = 'anci_10m_mem'
V2 = 'anci_v2_10m'
PROFILES = (PROFILE, MEM_PROFILE, V2)
TAU, BOUND = .25, 1.5
K, WIDTH, HEADS = 12, 96, 4
EVOLVE, REVIEWS = 2, 2
ZERO = ('anci/tile', 'anci/card')


def layout(name=PROFILE):
    if name == V2:
        return dict(layout(), boundary='smoothstep-13', tau=TAU, bound=BOUND,
                    card_pool='legal-softmax-gated', history='slot-interaction-v1')
    return dict(candidates=K, width=WIDTH, heads=HEADS, evolution_steps=EVOLVE,
                reviews=REVIEWS, geometry='public-relative-7-v1', proposal='pre-cap-v1',
                orientation='canonical-history-tie-average-v1')


def shapes(cfg):
    d = WIDTH
    tree = {
        'anci/now': (cfg.d_ent+cfg.grid_c//2,d),
        'anci/history': (512,d),
        'anci/evolve/qkv': (d,3*d),
        'anci/evolve/out': (d,d),
        'anci/evolve/up': (d,640),
        'anci/evolve/down': (320,d),
        'anci/planner': (cfg.d_plan,d),
        'anci/local': (cfg.c_tile+2,d),
        'anci/geometry': (7,HEADS*REVIEWS),
        'anci/tile': (d,1),
        'anci/card': (d,cfg.d_plan),
    }
    for i in range(REVIEWS):
        prefix = f'anci/review{i}/'
        tree.update({prefix+'query': (d,d), prefix+'kv': (2*d,2*d),
                     prefix+'out': (d,d), prefix+'up': (d,8*d), prefix+'down': (4*d,d)})
    return tree


def candidates(proposal, legal, even, *, smooth=False):
    """Only indices are discrete. Gather the original scores for differentiable pooling."""
    ranks = proposal.detach().masked_fill(~legal,-1.e9).topk(K+int(smooth),dim=-1).indices
    index = ranks[...,:K]
    valid = legal.gather(2,index)
    offset = .5*even[...,None].float()
    xy = torch.stack((index%18-8.5-offset,index//18+.5-offset),-1)
    result = index,valid,xy.masked_fill(~valid[...,None],0.)
    if not smooth:
        return result
    # Gather from the live scores so gradients include the cutoff. At a
    # 12/13 exchange both the residual and its margin derivative vanish.
    cutoff = ranks[...,K:]
    margin = proposal.gather(-1,index)-proposal.gather(-1,cutoff)
    x = (margin/TAU).clamp(0.,1.)
    gate = torch.where(legal.gather(-1,cutoff),x.square()*(3-2*x),1.)
    return (*result,gate.masked_fill(~valid,0.))


def relative_geometry(xy, now, valid):
    """Tile units. Only horizontal-reflection invariants enter the pair bias."""
    px,py = xy.unbind(-1)
    ex,ey = now.masked_fill(~valid[...,None],0.).unbind(-1)
    dx = px[:,:,None]-ex[:,None]
    dy = py[:,:,None]-ey[:,None]
    rr = dx.square()+dy.square()
    features = torch.stack((dx.abs()/18,dy/32,rr.sqrt()/32,(-rr/4).exp(),(-rr/16).exp(),
                            ((4/81)*px[:,:,None]*ex[:,None]).tanh(),torch.ones_like(dx)),-1)
    return features.masked_fill(~valid[:,None,:,None],0.)


def _feed_forward(x, prefix, lin):
    gate,value = lin(rms(x),prefix+'up').chunk(2,-1)
    return x+.5*lin(F.silu(gate)*value,prefix+'down')


def entity_bank(ent, read, summary, valid, lin, mode):
    """Two tied latent evolution steps. No physical duration is assumed for a step."""
    mask = ~valid[...,None]
    current = lin(torch.cat((ent,read),-1),'anci/now')+lin(summary,'anci/history')[:,None]
    current = current.masked_fill(mask,0.)
    x = current
    for _ in range(EVOLVE):
        q,k,v = lin(rms(x),'anci/evolve/qkv').chunk(3,-1)
        x = x+.5*lin(attention(q,k,v,valid,HEADS,mode),'anci/evolve/out')
        x = _feed_forward(x,'anci/evolve/',lin).masked_fill(mask,0.)
    return torch.cat((rms(current),rms(x)),-1)


def review(proposal, local, legal, dec, even, spell, bank, now, valid, lin, mode, enabled, residual_stats=None, *, smooth=False):
    """Four independent sets of K queries. Invalid padding carries no value or gradient."""
    index,live,xy,*gates = candidates(proposal,legal,even,smooth=smooth)
    picked = local.gather(2,index[...,None].expand(-1,-1,-1,local.size(-1)))
    picked = picked.masked_fill(~live[...,None],0.)
    flags = torch.stack((spell,even),-1).to(picked.dtype)[:,:,None].expand(-1,-1,K,-1)
    q = lin(torch.cat((picked,flags),-1),'anci/local')+lin(dec[:,1:5],'anci/planner')[:,:,None]
    q = q.masked_fill(~live[...,None],0.).flatten(1,2)
    pair = relative_geometry(xy.flatten(1,2),now,valid)
    bias = lin(pair,'anci/geometry').permute(0,3,1,2)
    for i,block in enumerate(bias.chunk(REVIEWS,1)):
        prefix = f'anci/review{i}/'
        key,value = lin(bank,prefix+'kv').chunk(2,-1)
        ctx = attention(lin(rms(q),prefix+'query'),key,value,valid,HEADS,mode,block)
        q = _feed_forward(q+.5*lin(ctx,prefix+'out'),prefix,lin)
    q = rms(q).unflatten(1,(4,K)).masked_fill(~live[...,None],0.)
    delta = lin(q,'anci/tile').squeeze(-1).masked_fill(~live,0.)
    if smooth:
        gate, = gates
        delta = gate*BOUND*torch.tanh(delta/BOUND)
        logits = proposal.scatter_add(2,index,delta).masked_fill(~legal,-1.e9)
        weight = logits.softmax(-1).gather(2,index)*gate
    else:
        logits = (proposal.gather(2,index)+delta).masked_fill(~live,-1.e9)
        weight = logits.softmax(-1).masked_fill(~live,0.)
    card = lin((weight[...,None]*q).sum(2),'anci/card')
    # Mixed normal/proposal rows are used only for paired offline interventions.
    if isinstance(enabled,torch.Tensor) and enabled.dtype == torch.bool:
        off = ~enabled.reshape(-1,1,1)
        card = card.masked_fill(off,0.)
        delta = delta.masked_fill(off,0.)
    elif isinstance(enabled,torch.Tensor) or enabled is not True:
        factor = enabled.reshape(-1,1,1) if isinstance(enabled,torch.Tensor) else float(enabled)
        delta,card = delta*factor,card*factor
    if residual_stats is not None:
        residual_stats['candidates'] = index.masked_fill(~live,-1)
        residual_stats['tile_sq'] = delta.float().square().sum()
        # Offline instrumentation only. Norms are mirror invariant.
        residual_stats['norms'] = torch.stack((delta.float().flatten(1).norm(dim=1),
                                               card.float().flatten(1).norm(dim=1)),1)
    return proposal.scatter_add(2,index,delta),card

