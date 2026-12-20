"""Public, lane-paired fast weights. Only the FP32 delta recurrence scans time."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .anci import MEM_PROFILE
from .primitives import rms

PROFILES = ('rs_10m_mem', MEM_PROFILE)
RETENTION = (.90, .97, .99, .997)
PAIRS = len(RETENTION)
HEADS, DIM, HIDDEN = 2*PAIRS, 32, 288
SHAPE = (HEADS, DIM, DIM)


def layout():
    return dict(rule='fp32-normalized-delta-v1', shape=SHAPE, retention=RETENTION,
                pairing='adjacent-lr', readout='sum-abs-v1', orientation='canonical-history-v1')


def shapes(cfg):
    return {
        'mem/pool': (cfg.d_ent, 2*PAIRS),
        'mem/write': (PAIRS, cfg.d_ent+cfg.grid_c, 2*DIM+2),
        'mem/retention_bias': (PAIRS,),
        'mem/context': (2*cfg.d_plan+cfg.grid_c, HIDDEN),
        'mem/query': (HIDDEN, PAIRS*DIM),
        'mem/out': (HEADS*DIM, cfg.d_plan),
    }


def initialize(key, shape, rng):
    if key == 'mem/out':
        return torch.zeros(shape)
    if key == 'mem/retention_bias':
        return torch.logit(torch.tensor(RETENTION, dtype=torch.float32))
    w = rng.standard_normal(shape)/math.sqrt(shape[-2])
    if key == 'mem/write':
        w[..., -1] = 0.  # Exactly the per-pair retention prior at initialization.
    return torch.from_numpy(w.astype(np.float32))


def mirror(matrix):
    return matrix.unflatten(-3, (PAIRS, 2)).flip(-3).flatten(-4, -3)


def delta_step(matrix, key, value, beta, lam, query):
    """Normalized keys, bounded values and 0 <= beta <= 1, 1/2 <= lam < 1.

    The linear part contracts by lam orthogonally to the key and by lam-beta
    along it for a unit key. Explicit reductions avoid TF32 in the state path.
    """
    axis = key.unsqueeze(-1)
    retrieved = (matrix*axis).sum(-2)
    correction = beta[..., None]*(value-retrieved)
    updated = lam[..., None, None]*matrix + correction.unsqueeze(-2)*axis
    return updated, (updated*query.unsqueeze(-1)).sum(-2)


def _tokens(ent, valid, xy, dec, lanes, p, mm):
    # [N,E,P,2]. Reflection negates x and swaps the two scores of each pair.
    content, slope = mm(ent,p['mem/pool']).chunk(2,-1)
    direction = (xy[...,0:1]/9)*(1+slope)
    logits = torch.stack((content-direction,content+direction),-1).flatten(2).transpose(1,2)
    mask = valid[:,None]
    attn = logits.masked_fill(~mask,-1e9).softmax(-1).masked_fill(~mask,0.)
    pooled = (attn @ ent).unflatten(1,(PAIRS,2))
    sides = rms(lanes)
    writes = torch.cat((pooled,sides[:,None].expand(-1,PAIRS,-1,-1)),-1)
    # The same write matrix handles both lanes, independently for each pair.
    w = mm(writes.transpose(0,1).flatten(1,2),p['mem/write'])
    w = w.transpose(0,1).unflatten(0,(len(ent),2)).transpose(1,2)
    key, value, gate, retain = w.float().split((DIM,DIM,1,1),-1)
    key = key.flatten(1,2)
    value = value.flatten(1,2)
    value = value*torch.rsqrt(1+value.square().sum(-1,keepdim=True))
    beta = (gate.flatten(1)-1).sigmoid()*valid.any(1,keepdim=True)
    lam = (retain.squeeze(-1)+p['mem/retention_bias'][None,:,None]).clamp(0,9).sigmoid().flatten(1)

    context = torch.cat((rms(dec[:,0]),rms(dec[:,1:5].mean(1))),-1)
    x = torch.cat((context[:,None].expand(-1,2,-1),sides),-1)
    q = mm(F.silu(mm(x,p['mem/context'])),p['mem/query'])
    q = q.unflatten(-1,(PAIRS,DIM)).transpose(1,2).flatten(1,2)
    return key, value, beta, lam, q.float()


def forward(ent, valid, xy, dec, lanes, matrix, reset, ties, p, mm):
    """Batch the public encoder and planner projections across all B*K frames."""
    b,k = reset.shape
    if k > 1 and ent.device.type == 'cpu':
        # CPU bmm and sigmoid dispatch can depend on the leading batch size.
        args = [x.unflatten(0,(b,k)).unbind(1) for x in (ent,valid,xy,dec,lanes)]
        by_time = [_tokens(*frame,p,mm) for frame in zip(*args)]
        tokens = tuple(torch.stack(xs,1).flatten(0,1) for xs in zip(*by_time))
    else:
        tokens = _tokens(ent,valid,xy,dec,lanes,p,mm)
    invariant,matrix = scan(tokens,matrix,reset,ties)
    return mm(invariant,p['mem/out']), matrix


def scan(tokens, matrix, reset, ties):
    """Consume batch-major projections, retaining only the final matrix per seat."""
    b,k = reset.shape
    # A history tie has no preferred physical side. Average the inputs in
    # pairs before the scan so the state stays symmetric even across a cutoff.
    if ties is not None:
        def symmetric(x):
            pair = x.unflatten(1,(PAIRS,2))
            mask = ties.reshape(b*k,*([1]*(pair.ndim-1)))
            return torch.where(mask,pair.mean(2,keepdim=True),pair).flatten(1,2)
        tokens = tuple(symmetric(x) for x in tokens)
    key,value,beta,lam,query = tokens
    tokens = (F.normalize(key,dim=-1,eps=1e-6),value,beta,lam,F.normalize(query,dim=-1,eps=1e-6))
    steps = [x.unflatten(0,(b,k)).unbind(1) for x in tokens]
    reads = []
    for clear, *inputs in zip(reset.unbind(1),*steps):
        matrix = matrix.masked_fill(clear[:,None,None,None],0.)
        matrix, read = delta_step(matrix,*inputs)
        reads.append(read)
    left,right = torch.stack(reads,1).reshape(b*k,PAIRS,2,DIM).unbind(2)
    invariant = torch.cat((left+right,(left-right).abs()),-1).flatten(1)
    return invariant, matrix
