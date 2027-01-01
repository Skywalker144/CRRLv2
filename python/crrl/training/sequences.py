"""Truncated BPTT on bank-local timelines, with ordinary flattened PPO denominators."""
from dataclasses import dataclass

import numpy as np
import torch

from ..policy import distribution
from ..models import registry


class SequenceRollout:
    def __init__(self, cfg, device):
        self.length = cfg.bptt_steps
        self.envs = getattr(cfg,'envs_per_chip',None)
        self.adaptive = getattr(cfg, 'pfsp_adaptive', False)
        shape = (4,cfg.ticks,cfg.learners)
        self.reset_before = torch.empty(shape, device=device, dtype=torch.bool)
        self.prev_actions = torch.empty((*shape,registry.ACTION_HISTORY_WIDTH), device=device, dtype=torch.int32)
        self.starts = {}

    def save(self, t, state, reset):
        if (t//2) % self.length == 0:
            # Collector states are immutable and never part of an autograd graph.
            self.starts[t] = {k:x.detach() for k,x in state.items()}
        self.reset_before[:,t].copy_(reset.view(4,-1))
        self.prev_actions[:,t].copy_(registry.previous_actions(state).view(4,-1,registry.ACTION_HISTORY_WIDTH))


def check_shards(cfg, macro, micro):
    length = cfg.bptt_steps
    if macro < 1 or length % macro or (cfg.ticks//2) % length:
        raise ValueError('Long bptt_steps must divide rollout_steps_per_env and be a multiple of the PPO minibatch length')
    shards = length//macro
    if any(count % (2*shards) for count in (cfg.self_play, cfg.envs_per_chip-cfg.self_play)):
        raise ValueError('Seat shards require equal numbers of even and odd rows per chip and role')
    if micro <= 0 or micro % length or (4*cfg.learners*macro) % micro:
        raise ValueError('actor_microbatch_size must contain whole sequences and divide the PPO minibatch')


@dataclass(frozen=True)
class SeatShard:
    first: int
    seats: torch.Tensor
    index: tuple


def compact_shards(shards, valid, micro):
    """Drop whole non-learner sequences while retaining fixed CUDA graph shapes."""
    used = torch.stack([valid[q.index].any(1) for q in shards]).cpu().numpy()
    result = []
    for q, keep in zip(shards, used):
        chip, time, row = q.index
        width = micro // len(time)
        empty = np.flatnonzero(~keep)
        drop = min(len(empty)//width * width, len(keep)-width)
        if drop <= 0:
            result.append(q)
            continue
        keep[empty[drop:]] = True
        ix = torch.as_tensor(np.flatnonzero(keep), device=valid.device)
        result.append(SeatShard(q.first, q.seats[ix], (chip[ix], time, row[ix])))
    return result


def _shards(ticks, macro, length, rng, tape):
    # Chip rows are [self first, frozen matchup, self second]. Balance physical
    # sides by parity. Adjacent rows no longer imply paired openings.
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


def groups(ticks, macro, bptt_steps, rng, tape=None):
    """Shuffle intact chunks. Pair any two short bank tails before shuffling macros."""
    if bptt_steps > macro and tape is not None:
        return _shards(ticks,macro,bptt_steps,rng,tape)
    if ticks%2 or ticks%macro or macro%bptt_steps:
        raise ValueError('Sequence length must divide the macro and macro must divide rollout')
    full, tail = [], []
    for bank in range(2):
        for start in range(bank,ticks,2*bptt_steps):
            chunk = np.arange(start,min(ticks,start+2*bptt_steps),2)
            (full if len(chunk)==bptt_steps else tail).append(chunk)
    rng.shuffle(full)
    ordered = np.concatenate(full+tail).reshape(-1,macro)
    return list(rng.permutation(ordered))


def _batch(data, index, initial, rows):
    sequences = data['sequences']
    b = {key:v[index].flatten(0,1) for key,v in data.items() if key != 'sequences'}
    b['state'] = registry.gather_rows(initial,rows)
    b['prev_actions'] = sequences.prev_actions[index]
    b['reset_before'] = sequences.reset_before[index]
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


def forward(model, b, enabled_aux=(), *, penalty=False, return_features=False):
    """Recurrent states are opaque. Replay the public action history in seat order."""
    shape = b['reset_before'].shape
    args = (b['packed'].unflatten(0,shape), b['state'], b['prev_actions'], b['reset_before'], enabled_aux)
    if return_features:
        raw,_,features = model(*args, return_features=True)
        return distribution(raw.flatten_time(), b['packed'], penalty=penalty), features
    raw,_ = model(*args)
    return distribution(raw.flatten_time(), b['packed'], penalty=penalty)
