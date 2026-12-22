"""Depth-shared public Planner. All pass-local tensors die at the decision boundary."""
import torch
from torch.nn import functional as F

from .anci import relative_geometry
from .primitives import attention, rms

PROFILE = 'rs_loop_10m'
HEADS, FF, RANK = 4, 640, 32
GATE_BOUND, SPATIAL_GAIN = .5, .25
UP = 'loop/gate_up'


def layout():
    return dict(core='anchored-planner-v1', heads=HEADS, hidden=FF, rank=RANK,
                gate=GATE_BOUND, spatial=SPATIAL_GAIN, grid=[4,3], upsample='nearest',
                geometry='coarse-entity-7', normalization='pre-branch-qk-rms-v1',
                history='slot-interaction-v1', orientation='canonical-history-tie-average-v1')


def shapes(cfg):
    d = cfg.d_plan
    return {'3_plan/1/gate_up': (d,2*FF), '3_plan/1/down': (FF,d),
            'loop/gate_down': (2*d,RANK), UP: (RANK,d),
            'loop/geometry': (7,HEADS), 'loop/spatial': (d,cfg.c_tile)}


def centers():
    # Row-major centers of 8 x 6 tiles, in the same units as public entity xy.
    return torch.tensor([(x,y) for y in (4.,12.,20.,28.) for x in (-6.,0.,6.)])


def _qk(x):
    return rms(x.unflatten(-1,(HEADS,-1))).flatten(-2)


def _prelude(p, lin, mode, dec, dv, kv, valid):
    # The first Planner block keeps its original unnormalized attention projections.
    prefix = '3_plan/0/'
    qkv = lin(rms(dec,p[prefix+'n1']),prefix+'sqkv').chunk(3,-1)
    dec = dec + .5*lin(attention(*qkv,dv,HEADS,mode),prefix+'so')
    q = lin(rms(dec,p[prefix+'n2']),prefix+'cq')
    dec = dec + .5*lin(attention(q,*kv,valid,HEADS,mode),prefix+'co')
    gate,up = lin(rms(dec,p[prefix+'n3']),prefix+'gate_up').chunk(2,-1)
    return (dec + .5*lin(F.silu(gate)*up,prefix+'down'))*dv[...,None]


def _block(x, p, lin, mode, active, kv, valid, bias):
    prefix = '3_plan/1/'
    q,k,v = lin(rms(x,p[prefix+'n1']),prefix+'sqkv').chunk(3,-1)
    ctx = attention(_qk(q),_qk(k),v,active,HEADS,mode)
    x = x + .5*rms(lin(ctx,prefix+'so'))
    q = _qk(lin(rms(x,p[prefix+'n2']),prefix+'cq'))
    ctx = attention(q,*kv,valid,HEADS,mode,bias)
    x = x + .5*rms(lin(ctx,prefix+'co'))
    gate,up = lin(rms(x,p[prefix+'n3']),prefix+'gate_up').chunk(2,-1)
    return (x + .5*rms(lin(F.silu(gate)*up,prefix+'down')))*active[...,None]


def planner(p, lin, mode, dec, ent, rec, coarse, dv, ev, rv, now, xy,
            depth, maximum, disable_messages, stats):
    """Share the Prelude, memory and geometry across all passes and offline exits."""
    grid_valid = torch.ones_like(ev[:,:12])
    valid = torch.cat((ev,grid_valid,rv),1)
    active = torch.cat((dv,grid_valid),1)
    k,v = lin(torch.cat((ent,coarse,rec),1),'3_plan/mem_kv').chunk(2,-1)
    dec = _prelude(p,lin,mode,dec,dv,(k,v),valid)
    kv = _qk(k),v
    pair = relative_geometry(xy[None].expand(len(ent),-1,-1),now[0],ev & now[1])
    # Only coarse queries (rows 24..35) to entity keys (columns 0..47).
    bias = F.pad(lin(pair,'loop/geometry').permute(0,3,1,2),(0,28,24,0))
    anchor = torch.cat((dec,coarse),1)
    normalized = rms(anchor)
    static = isinstance(depth,torch.Tensor)
    sweep = stats.get('sweep') if stats is not None else None
    steps = maximum if static else depth
    if sweep:
        if static:
            raise ValueError('Depth sweeps require integer inference depth')
        steps = max(steps,max(sweep))
        stats['exits'] = {}
    x = anchor
    for i in range(1,steps+1):
        if i > 1:
            message = rms(y)
            down = lin(torch.cat((normalized,message),-1),'loop/gate_down')
            gate = GATE_BOUND * lin(F.silu(down),UP).tanh()
            contribution = gate*message
            if isinstance(disable_messages,torch.Tensor):
                contribution = contribution.masked_fill(disable_messages[:,None,None],0.)
            elif disable_messages:
                contribution = torch.zeros_like(contribution)
            x = anchor + contribution
        candidate = _block(x,p,lin,mode,active,kv,valid,bias)
        if sweep and i in sweep:
            stats['exits'][i] = dict(hidden=candidate, valid=active,
                                     previous=y if i>1 else None, gate=gate if i>1 else None,
                                     message=contribution if i>1 else None)
        y = torch.where(depth>=i,candidate,y) if static and i>1 else candidate
        if sweep and i == depth:
            selected = y
    return selected if sweep else y


def upsample(coarse):
    # Nearest expansion by whole blocks commutes exactly with horizontal reflection.
    b,_,c = coarse.shape
    return coarse.view(b,4,1,3,1,c).expand(-1,-1,8,-1,6,-1).reshape(b,32,18,c)


def coda(y, fine, p, lin):
    dec,coarse = rms(y,p['3_plan/final_n']).split((24,12),1)
    return dec, fine + SPATIAL_GAIN*upsample(lin(coarse,'loop/spatial'))
