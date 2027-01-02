"""Immutable, physical-seat state. No module or cached weight owns episode data."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import torch

G_CHANNELS = 24
GRU_PROFILE = 'rs_10m_gru'
GRU_WIDTH = 384
GRU_WIDTHS = {GRU_PROFILE: GRU_WIDTH, 'rs_3m_gru': 160, 'legacy_v2': 160}
ECHO_WIDTH = 7  # slot, tile, public id, cost, form, even, submitted (WAIT included)
# An arm can be developed independently. Do not register absent packages or
# import other competitors' code while constructing a particular model.
VARIANTS = tuple(n for n in ('astra', 'gemini', 'claude', 'sky',
                             'astra_v2', 'claude_v2', 'gemini_v2', 'astra_v3', 'board_memento',
                             'entity_memento')
                 if (Path(__file__).parent / n / '__init__.py').is_file())
BOARD_PROFILES = ('board_cnn', 'board_hybrid', 'board_tf', 'board_tf_v2') + VARIANTS
MEMENTO_V2 = ('memento_v2', 'memento_v2_plan')
MEMENTO = ('memento_gru', 'memento_lstm') + MEMENTO_V2 + ('memento_v3',)
ACTION_FORECAST = ('legacy_v3',) + MEMENTO
PROFILES = tuple(GRU_WIDTHS) + ACTION_FORECAST + BOARD_PROFILES


@lru_cache(maxsize=None)
def variant(profile):
    if profile not in VARIANTS:
        raise ValueError(f'Unknown Board actor {profile}')
    module = import_module(f'.{profile}', __package__)
    for name, (shape, dtype) in module.STATE.items():
        if (not isinstance(name, str) or name in ('orientation', 'echo')
                or not all(type(d) is int and d > 0 for d in shape)
                or dtype not in (torch.float32, torch.bfloat16, torch.int32, torch.bool)):
            raise ValueError(f'Invalid state field {profile}.{name}')
    return module


def state_schema(profile):
    if profile in MEMENTO:
        from .memento import state_spec
        return {k: list(shape) for k, (shape, _) in state_spec(profile).items()}
    if profile == 'legacy_v3':
        from .legacy_v3 import STATE
        return {key: list(shape) for key, (shape, _) in STATE.items()}
    if profile in VARIANTS:
        shapes = {k: list(v[0]) for k, v in variant(profile).STATE.items()}
        return dict(shapes, echo=[ECHO_WIDTH], orientation=[])
    if profile in BOARD_PROFILES:
        return dict(h=[256], c=[256], occupancy=[32,18,8], ready=[], echo=[ECHO_WIDTH], orientation=[])
    grid = [32,18,G_CHANNELS]
    return dict(h_inv=[GRU_WIDTHS[profile]], g_prev=grid, g_ema_fast=grid, g_ema_slow=grid,
                g_init=[], echo=[ECHO_WIDTH], orientation=[])


def zero_state(profile, rows, device):
    if profile in MEMENTO:
        from .memento import state_spec
        return {k: torch.zeros((rows, *shape), dtype=dtype, device=device)
                for k, (shape, dtype) in state_spec(profile).items()}
    if profile == 'legacy_v3':
        from .legacy_v3 import Actor
        return Actor.initial_state(rows, device)
    types = dict(ready=torch.bool, g_init=torch.bool, echo=torch.int32, orientation=torch.int32)
    if profile in VARIANTS:
        types.update({k: dtype for k, (_, dtype) in variant(profile).STATE.items()})
    return {key:torch.zeros((rows,*shape), device=device, dtype=types.get(key,torch.float32))
            for key,shape in state_schema(profile).items()}


def choose(mask, yes, no):
    return torch.where(mask.reshape(*mask.shape, *([1]*(yes.ndim-mask.ndim))), yes, no)


def reset_rows(state, mask):
    if state is None or mask is None:
        return state
    return {k:choose(mask, torch.zeros_like(x), x) for k,x in state.items()}


def gather_rows(state, rows):
    return {k:x[rows] for k,x in state.items()}


def scatter_rows(state, rows, update):
    return {k:torch.index_copy(x,0,rows,update[k]) for k,x in state.items()}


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
    result = dict(state, orientation=-state['orientation'], echo=mirror_echo(state['echo']))
    if 'g_prev' not in state:
        # Board actors and legacy_v3 keep history in the locked canonical view.
        return result
    for key in ('g_prev','g_ema_fast','g_ema_slow'):
        result[key] = mirror_grid(state[key])
    return result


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
    return dict(state, echo=echo, orientation=torch.where(state['orientation'] == 0, direction, state['orientation']))
