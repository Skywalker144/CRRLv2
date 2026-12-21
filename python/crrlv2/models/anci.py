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
V2N = 'anci_v2n_10m'
LOOP = 'anci_loop_10m'
SMOOTH = (V2, V2N, LOOP)
PROFILES = (PROFILE, MEM_PROFILE, *SMOOTH)
TAU, BOUND = .25, 1.5
POOL_EPS = .10
MODES, RANK = 4, 32
ETA, INJECT = .25, .10
K, WIDTH, HEADS = 12, 96, 4
EVOLVE, REVIEWS = 2, 2
ZERO = ('anci/tile', 'anci/card')


def layout(name=PROFILE):
    if name == LOOP:
        return dict(layout(V2N), evolution_steps='shared-depth', reviews='shared-depth',
                    response='conditional-product-v1', modes=MODES, rank=RANK,
                    eta=ETA, injection=INJECT)
    if name == V2N:
        return dict(layout(V2), card_pool=f'soft-norm-{POOL_EPS:.2f}')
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
    if cfg.name == LOOP:
        tree['anci/geometry'] = (7,HEADS)
        tree.update({
            'anci/loop/query': (d,d), 'anci/loop/kv': (2*d,2*d),
            'anci/loop/prototypes': (MODES,d),
            'anci/loop/context': (cfg.d_plan,MODES*d),
            'anci/loop/prior': (cfg.d_plan,MODES),
            'anci/loop/modes': (d,2*RANK),
            'anci/loop/condition': (2*d,2*RANK),
            'anci/loop/response': (RANK,d),
            'anci/loop/up': (3*d,1024), 'anci/loop/down': (512,d),
        })
        return tree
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


def _queries(proposal, local, legal, dec, even, spell, now, valid, lin, smooth):
    index,live,xy,*gates = candidates(proposal,legal,even,smooth=smooth)
    picked = local.gather(2,index[...,None].expand(-1,-1,-1,local.size(-1)))
    picked = picked.masked_fill(~live[...,None],0.)
    flags = torch.stack((spell,even),-1).to(picked.dtype)[:,:,None].expand(-1,-1,K,-1)
    q = lin(torch.cat((picked,flags),-1),'anci/local')+lin(dec[:,1:5],'anci/planner')[:,:,None]
    q = q.masked_fill(~live[...,None],0.).flatten(1,2)
    pair = relative_geometry(xy.flatten(1,2),now,valid)
    bias = lin(pair,'anci/geometry').permute(0,3,1,2)
    return index,live,gates,q,bias


def review(proposal, local, legal, dec, even, spell, bank, now, valid, lin, mode, enabled,
           residual_stats=None, *, smooth=False, normalize=False):
    """Four independent sets of K queries. Invalid padding carries no value or gradient."""
    index,live,gates,q,bias = _queries(proposal,local,legal,dec,even,spell,now,valid,lin,smooth)
    for i,block in enumerate(bias.chunk(REVIEWS,1)):
        prefix = f'anci/review{i}/'
        key,value = lin(bank,prefix+'kv').chunk(2,-1)
        ctx = attention(lin(rms(q),prefix+'query'),key,value,valid,HEADS,mode,block)
        q = _feed_forward(q+.5*lin(ctx,prefix+'out'),prefix,lin)
    q = rms(q).unflatten(1,(4,K)).masked_fill(~live[...,None],0.)
    return _readout(proposal,legal,index,live,gates,q,lin,enabled,residual_stats,normalize)


def _readout(proposal,legal,index,live,gates,q,lin,enabled,residual_stats,normalize):
    delta = lin(q,'anci/tile').squeeze(-1).masked_fill(~live,0.)
    if gates:
        gate, = gates
        delta = gate*BOUND*torch.tanh(delta/BOUND)
        logits = proposal.scatter_add(2,index,delta).masked_fill(~legal,-1.e9)
        weight = logits.softmax(-1).gather(2,index)*gate
        if normalize:
            weight = weight/(POOL_EPS+weight.sum(2,keepdim=True))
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
        if residual_stats.get('trace',False):
            residual_stats['scores'] = (proposal.gather(2,index)+delta).masked_fill(~live,-1.e9)
        residual_stats['tile_sq'] = delta.float().square().sum()
        # Offline instrumentation only. Norms are mirror invariant.
        residual_stats['norms'] = torch.stack((delta.float().flatten(1).norm(dim=1),
                                               card.float().flatten(1).norm(dim=1)),1)
    return proposal.scatter_add(2,index,delta),card


def loop_review(proposal, local, legal, dec, even, spell, ent, read, summary, now, valid,
                p, lin, mode, enabled, stats, depth, maximum):
    """One ranking, shared public evolution, independent hypotheses, no persistent state.

    Integer depths specialize inference. Training supplies a scalar tensor in a
    graph input slot. Both the entity and query paths stop at that depth.
    """
    index,live,gates,q0,bias = _queries(proposal,local,legal,dec,even,spell,now,valid,lin,True)
    padding = ~valid[...,None]
    invalid = ~live.flatten(1,2)[...,None]
    e0 = lin(torch.cat((ent,read),-1),'anci/now') + lin(summary,'anci/history')[:,None]
    e0 = rms(e0.masked_fill(padding,0.))
    q0 = rms(q0)
    # This prior is computed before any hypothetical play. Only the delayed
    # response below depends on the candidate and its local entity context.
    context = rms(dec[:,0])
    prior = lin(context,'anci/loop/prior').log_softmax(-1)[:,None]
    modes = lin(context,'anci/loop/context').unflatten(-1,(MODES,WIDTH))
    modes = rms(modes+p['anci/loop/prototypes'])
    keys,values = lin(modes,'anci/loop/modes').chunk(2,-1)
    e,q = e0,q0
    static = isinstance(depth,torch.Tensor)
    trace_response = stats is not None and stats.get('trace',False)
    sweep = stats.get('sweep') if stats is not None else None
    if sweep and static:
        raise ValueError('Depth sweeps require integer inference depth')
    steps = maximum if static else depth
    if sweep:
        stats['exits'] = {}
        steps = max(steps,max(sweep))
    for i in range(steps):
        a,k,v = lin(e,'anci/evolve/qkv').chunk(3,-1)
        att = attention(a,k,v,valid,HEADS,mode)
        hidden = e + ETA*lin(att,'anci/evolve/out') + INJECT*e0
        evolved = rms(_feed_forward(hidden,'anci/evolve/',lin)).masked_fill(padding,0.)
        k,v = lin(torch.cat((e0,evolved),-1),'anci/loop/kv').chunk(2,-1)
        u = attention(lin(q,'anci/loop/query'),k,v,valid,HEADS,mode,bias)
        qu = torch.cat((q,u),-1)
        score,outcome = lin(qu,'anci/loop/condition').chunk(2,-1)
        rho = (prior + torch.bmm(score,keys.mT)*(RANK**-.5)).softmax(-1)
        # F_R = W (outcome_i * value_m). Sum modes before projection to
        # avoid allocating [B,48,4,96] activations for every iteration.
        response = lin(outcome*torch.bmm(rho,values),'anci/loop/response')
        gate,up = lin(torch.cat((qu,response),-1),'anci/loop/up').chunk(2,-1)
        change = lin(F.silu(gate)*up,'anci/loop/down')
        updated = rms(q+ETA*change+INJECT*q0).masked_fill(invalid,0.)
        if static:
            active = depth > i
            e,q = torch.where(active,evolved,e),torch.where(active,updated,q)
            if trace_response:
                selected_rho = rho if i == 0 else torch.where(active,rho,selected_rho)
        else:
            e,q = evolved,updated
            if trace_response and i+1 == depth:
                selected_rho = rho
        if sweep:
            if i+1 in sweep:
                trace = dict(trace=True,entities=e,queries=q,valid=valid)
                trace['readout'] = _readout(proposal,legal,index,live,gates,q.unflatten(1,(4,K)),
                                             lin,enabled,trace,True)
                stats['exits'][i+1] = trace
            if i+1 == depth:
                chosen = e,q
    if sweep:
        e,q = chosen
    if trace_response:
        stats.update(entities=e,queries=q,valid=valid,prior=prior.exp(),response=selected_rho)
    result = _readout(proposal,legal,index,live,gates,q.unflatten(1,(4,K)),lin,enabled,stats,True)
    return result,e

