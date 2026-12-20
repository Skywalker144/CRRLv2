"""Pick the first distinguishing event of the public history, never a hidden field."""
import torch

from .symmetry import mirror_public, restore
from .recurrent_state import State, choose, mirror_echo, mirror_grid, mirror_state


def orient_state(state, flip):
    other = mirror_state(state)
    return State(**{k:choose(flip,getattr(other,k),x) for k,x in vars(state).items()})


def canonical_history(u, echo, reset, initial):
    """u is sanitized and flattened in batch-major order. +1 normal, -1 mirrored."""
    b, k = reset.shape
    v, _ = mirror_public(u, u.new_empty((len(u),0)))
    first = (u != v).int().argmax(1, keepdim=True)
    a, z = u.gather(1, first), v.gather(1, first)
    direction = ((a < z).int()-(a > z).int()).view(b,k)
    other = mirror_echo(echo)
    prev = (other[...,1]-echo[...,1]).sign()
    history = []
    side = initial
    for t in range(k):
        side = torch.where(reset[:,t], 0, side)
        side = torch.where(side != 0, side, prev[:,t])
        side = torch.where(side != 0, side, direction[:,t])
        history.append(side)
    history = torch.stack(history, 1)
    flip = history < 0
    return choose(flip.flatten(), v, u), choose(flip, other, echo), history


def restore_history(out, u, history, *, physical_board=False):
    side = history.reshape(-1,1)
    # Training-only grid readouts must match physical public targets, just as
    # restored tile and spatial AUX logits do. Planner and pooled keys are invariant.
    if out.features is not None and (physical_board or 'anci_future' in out.features):
        grid = out.features['board'].unflatten(1,(16,9))
        mirrored = mirror_grid(grid)
        direction = side.flatten()
        aligned = choose(direction < 0,mirrored,grid)
        grid = choose(direction==0,.5*(grid+mirrored),aligned)
        out.features['board'] = grid.flatten(1,2)
    return restore(out, u, side < 0, side == 0)
