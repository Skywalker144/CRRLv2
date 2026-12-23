"""Immutable, physical-seat state. No module or cached weight owns episode data."""
from dataclasses import dataclass, replace

import torch

from . import associative_memory as associative
from .anci import PROFILE as ANCI, SMOOTH, LOOP
from .rs_loop import PROFILE as RS_LOOP

LOOP_DEPTHS = {LOOP:4, RS_LOOP:3}

G_CHANNELS = 24
GRU_PROFILE = 'rs_10m_gru'
GRU_WIDTH = 384
GRU_WIDTHS = {GRU_PROFILE: GRU_WIDTH, 'rs_3m_gru': 160}
ECHO_WIDTH = 7  # slot, tile, public id, cost, form, even, submitted (WAIT included)
# Keep the established full baseline last for callers selecting PROFILES[-1].
FULL_PROFILES = (ANCI, *SMOOTH, *associative.PROFILES, RS_LOOP, 'rs_10m_full')
PROFILES = ('apex_10m_echo', 'rs_10m_grid32', 'rs_10m_ema', *GRU_WIDTHS, *FULL_PROFILES)


@dataclass(frozen=True)
class State:
    h_inv: torch.Tensor
    h_l: torch.Tensor
    h_r: torch.Tensor
    g_prev: torch.Tensor
    g_ema_fast: torch.Tensor
    g_ema_slow: torch.Tensor
    g_init: torch.Tensor
    echo: torch.Tensor
    orientation: torch.Tensor
    mem: torch.Tensor | None = None

    def __post_init__(self):
        # vars(state) is the tensor-only wire format for rollout and graphs.
        # Absent optional fields resolve to their class default without a slot.
        if self.mem is None:
            object.__delattr__(self, 'mem')

    def gather_into(self, rows, dst, previously_used):
        """Stage inference rows into fixed graph slots, clearing unused tails."""
        n = len(rows)
        for name, x in vars(self).items():
            if x.numel():
                slot = getattr(dst,name)
                if n < previously_used:
                    slot[n:previously_used].zero_()
                torch.index_select(x,0,rows,out=slot[:n])

    def scatter_from(self, rows, src):
        """Inference only. The caller owns unique physical rows in this bank."""
        for name, x in vars(self).items():
            if x.numel():
                x.index_copy_(0,rows,getattr(src,name)[:len(rows)])

    def map(self, fn):
        return State(**{k:fn(x) for k,x in vars(self).items()})


def state_schema(profile):
    if profile not in PROFILES:
        return {}
    full = profile in FULL_PROFILES
    grid = [32,18,G_CHANNELS] if profile in PROFILES[2:] else [0]
    schema = dict(h_inv=[256 if full else 0], h_l=[128 if full else 0], h_r=[128 if full else 0],
                g_prev=grid, g_ema_fast=grid, g_ema_slow=grid, g_init=[], echo=[ECHO_WIDTH], orientation=[])
    if profile in GRU_WIDTHS:
        schema['h_inv'] = [GRU_WIDTHS[profile]]
    if profile in associative.PROFILES:
        schema['mem'] = list(associative.SHAPE)
    return schema


def zero_state(profile, rows, device):
    schema = state_schema(profile)
    if not schema:
        return None
    types = dict(g_init=torch.bool, echo=torch.int32, orientation=torch.int32)
    return State(**{key:torch.zeros((rows,*shape), device=device, dtype=types.get(key, torch.float32))
                    for key, shape in schema.items()})


def choose(mask, yes, no):
    return torch.where(mask.reshape(*mask.shape, *([1]*(yes.ndim-mask.ndim))), yes, no)


def reset_rows(state, mask):
    if state is None or mask is None:
        return state
    return state.map(lambda x:choose(mask, x.new_zeros(()).expand_as(x), x))


def gather_rows(state, rows):
    return None if state is None else state.map(lambda x:x[rows])


def scatter_rows(state, rows, update):
    if state is None:
        return None
    return State(**{k:torch.index_copy(x,0,rows,getattr(update,k)) for k,x in vars(state).items()})


def mirror_echo(echo):
    slot, tile, _, _, _, even, _ = echo.unbind(-1)
    x = tile % 18
    other = tile-x+(17+even-x) % 18
    result = echo.clone()
    result[...,1] = torch.where((slot >= 1) & (slot <= 4), other, tile)
    return result


def mirror_grid(grid):
    if grid.size(-1) == 0:
        return grid
    return grid.flip(-2).roll(grid.shape[-1]//2, -1)


def mirror_state(state):
    if state is None:
        return None
    return replace(state, h_l=state.h_r, h_r=state.h_l, orientation=-state.orientation,
                   g_prev=mirror_grid(state.g_prev), g_ema_fast=mirror_grid(state.g_ema_fast),
                   g_ema_slow=mirror_grid(state.g_ema_slow), echo=mirror_echo(state.echo),
                   mem=None if state.mem is None else associative.mirror(state.mem))


def action_echo(packed, actions):
    """Read just the submitting seat's consumed public token. No engine outcome."""
    u = packed.view(torch.int32)
    slot, tile = actions.int().unbind(-1)
    card = (slot >= 1) & (slot <= 4)
    ability = slot >= 5
    token = torch.where(ability, slot+4, slot).long()
    def word(index):
        return u.gather(-1,index[...,None]).squeeze(-1)
    def feature(column):
        # Dynamic fields are packed BF16 pairs. Work on integer words for strided inputs.
        bits = word(384+32*token+column//2)
        return (((bits >> (16*(column%2))) & 65535) << 16).contiguous().view(torch.float32)
    cost = torch.where(ability, feature(5), feature(0))
    form = torch.where(card, (4*feature(20)).round().int(), 2*ability.int())
    even = ((u[...,176] >> (slot+7)) & 1)*card
    return torch.stack((slot, tile*card, (word(token)&65535)*(slot>0),
                        (cost*10).round().int()*(slot>0), form, even, torch.ones_like(slot)), -1)


def record_action(state, packed, actions):
    if state is None:
        return None
    echo = action_echo(packed, actions)
    direction = (mirror_echo(echo)[...,1]-echo[...,1]).sign()
    return replace(state, echo=echo, orientation=torch.where(state.orientation == 0, direction, state.orientation))
