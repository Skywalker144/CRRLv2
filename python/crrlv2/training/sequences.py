"""Truncated BPTT on bank-local timelines, with ordinary flattened PPO denominators."""
from dataclasses import dataclass

import numpy as np
import torch

from ..models.recurrent_state import ECHO_WIDTH, gather_rows


class SequenceRollout:
    def __init__(self, cfg, device, *, think_loops=None):
        self.length = cfg.seq_len
        self.envs = getattr(cfg,'envs_per_chip',None)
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


def check_shards(cfg, macro, micro):
    length = cfg.seq_len
    if macro < 1 or length % macro or (cfg.ticks//2) % length:
        raise ValueError('Long seq_len must be a macro multiple dividing a bank rollout')
    shards = length//macro
    if any(count % (2*shards) for count in (cfg.self_play, cfg.envs_per_chip-cfg.self_play)):
        raise ValueError('Seat shards require equal numbers of opening pairs per chip and role')
    if micro <= 0 or micro % length or (4*cfg.learners*macro) % micro:
        raise ValueError('actor_micro must contain whole sequences and divide the macro')


@dataclass(frozen=True)
class SeatShard:
    first: int
    seats: torch.Tensor
    index: tuple


def _shards(ticks, macro, length, rng, tape):
    # Chip rows are [self first, frozen matchup, self second]. Interleave
    # adjacent pairs within each stratum and mirror the self row selection.
    chips,_,rows = tape.reset_before.shape
    envs = tape.envs
    parts = length//macro
    pairs = np.arange(envs).reshape(-1,2)
    result = []
    for part in range(parts):
        first = pairs[part::parts].reshape(-1)
        local = np.r_[first, envs+first[first<rows-envs]]
        seats = (np.arange(chips)[:,None]*rows+local).ravel()
        seats = torch.as_tensor(seats,device=tape.reset_before.device)
        chip, row = seats[:,None]//rows, seats[:,None]%rows
        for bank in range(2):
            for t in range(bank,ticks,2*length):
                time = torch.arange(t,t+2*length,2,device=seats.device)
                result.append(SeatShard(t,seats,(chip,time,row)))
    rng.shuffle(result)
    return result


def groups(ticks, macro, seq_len, rng, tape=None):
    """Shuffle intact chunks. Pair any two short bank tails before shuffling macros."""
    if seq_len > macro and tape is not None:
        return _shards(ticks,macro,seq_len,rng,tape)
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


def _batch(data, index, initial, rows):
    sequences = data['sequences']
    b = {key:v[index].flatten(0,1) for key,v in data.items() if key != 'sequences'}
    b['state'] = gather_rows(initial,rows)
    b['prev_actions'] = sequences.prev_actions[index]
    b['reset_before'] = sequences.reset_before[index]
    if getattr(sequences,'think_loops',None) is not None:
        b['think_loops'] = sequences.depth
    return b


def microbatches(data, ticks, size):
    """All tensors except initial state and history are flat, in [seat, time] order."""
    sequences = data['sequences']
    chips,total,rows = data['valid'].shape
    device = data['valid'].device
    if isinstance(ticks,SeatShard):
        chip,time,row = ticks.index
        width = size//sequences.length
        for i in range(0,len(ticks.seats),width):
            s = slice(i,i+width)
            yield _batch(data,(chip[s],time,row[s]),sequences.starts[ticks.first],ticks.seats[s])
        return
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
            yield _batch(data,index,initial,slice(i,stop))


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
