"""Truncated BPTT on bank-local timelines, with ordinary flattened PPO denominators."""
import numpy as np
import torch

from ..models.recurrent_state import ECHO_WIDTH, gather_rows


class SequenceRollout:
    def __init__(self, cfg, device, *, think_loops=None):
        self.length = cfg.seq_len
        self.think_loops = think_loops
        if think_loops is not None:
            self.depth = torch.tensor(think_loops,device=device,dtype=torch.int32)
        shape = (4,cfg.ticks,cfg.learners)
        self.reset_before = torch.empty(shape, device=device, dtype=torch.bool)
        self.prev_actions = torch.empty((*shape,ECHO_WIDTH), device=device, dtype=torch.int32)
        self.starts = {}

    def save(self, t, state, reset):
        if (t//2) % self.length == 0:
            # Collector states are immutable and never part of an autograd graph.
            self.starts[t] = state.map(torch.Tensor.detach)
        self.reset_before[:,t].copy_(reset.view(4,-1))
        self.prev_actions[:,t].copy_(state.echo.view(4,-1,ECHO_WIDTH))


def groups(ticks, macro, seq_len, rng):
    """Shuffle intact chunks. Pair any two short bank tails before shuffling macros."""
    if ticks%2 or ticks%macro or macro%seq_len:
        raise ValueError('Sequence length must divide the macro and macro must divide rollout')
    full, tail = [], []
    for bank in range(2):
        for start in range(bank,ticks,2*seq_len):
            chunk = np.arange(start,min(ticks,start+2*seq_len),2)
            (full if len(chunk)==seq_len else tail).append(chunk)
    rng.shuffle(full)
    ordered = np.concatenate(full+tail).reshape(-1,macro)
    return list(rng.permutation(ordered))


def microbatches(data, ticks, size):
    """All tensors except initial state and history are flat, in [seat, time] order."""
    sequences = data['sequences']
    chips,total,rows = data['valid'].shape
    device = data['valid'].device
    offset = 0
    while offset < len(ticks):
        first = int(ticks[offset])
        end = min(total, first+2*sequences.length)
        k = (end-first+1)//2
        if not np.array_equal(ticks[offset:offset+k],np.arange(first,end,2)):
            raise ValueError('Broken bank-local chunk')
        offset += k
        initial = sequences.starts[first]
        width = max(1,size//k)
        times = torch.arange(first,end,2,device=device)
        for i in range(0,chips*rows,width):
            stop = min(chips*rows,i+width)
            ix = torch.arange(i,stop,device=device)[:,None]
            index = (ix//rows,times,ix%rows)
            b = {key:v[index].flatten(0,1) for key,v in data.items() if key != 'sequences'}
            b['state'] = gather_rows(initial,slice(i,stop))
            b['prev_actions'] = sequences.prev_actions[index]
            b['reset_before'] = sequences.reset_before[index]
            if getattr(sequences,'think_loops',None) is not None:
                b['think_loops'] = sequences.depth
            yield b


def forward(model, b, auxiliary, **opts):
    if 'state' not in b:
        return model(b['packed'],b['oracle'],auxiliary=auxiliary)
    shape = b['reset_before'].shape
    if 'think_loops' in b:
        opts['think_loops'] = b['think_loops']
    if auxiliary and ('wm_valid' in b or 'bv_cycle' in b):
        opts['return_features'] = True
    out,_ = model(b['packed'].unflatten(0,shape), b['oracle'].unflatten(0,shape), state=b['state'],
                  reset_before=b['reset_before'], prev_actions=b['prev_actions'], auxiliary=auxiliary, **opts)
    return out
