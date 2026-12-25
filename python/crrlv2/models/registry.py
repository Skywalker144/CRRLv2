"""Construction, public layout and the single-step rollout adapter."""
from functools import lru_cache
from hashlib import sha256
import json
import torch

from ..env.schema import Observation
from ._parameters import AUX_KEYS
from .recurrent_state import (BOARD_PROFILES, PROFILES, ECHO_WIDTH as ACTION_HISTORY_WIDTH, gather_rows, reset_rows,
                              record_action, state_schema as _schema, zero_state)
from .recurrent_actor import RecurrentActor, research_shapes

A1 = Observation()


def profile_name(profile):
    name = profile.cfg.name if hasattr(profile, 'cfg') else profile
    if name not in PROFILES:
        raise ValueError(f'Unknown policy {name}')
    return name


def is_board(profile):
    return profile_name(profile) in BOARD_PROFILES


def build(profile, *, observation=None, **kwargs):
    if observation is not None and observation != A1:
        raise ValueError("Expected Player View with 20 command ticks and 5 reaction ticks")
    if is_board(profile):
        from .board_player import BoardPlayer
        return BoardPlayer(profile_name(profile), **kwargs)
    return RecurrentActor(profile_name(profile), **kwargs)


def state_schema(model):
    return _schema(profile_name(model))


def initial_state(model, rows, device=None):
    if isinstance(model, str):
        return zero_state(profile_name(model), rows, device or 'cpu')
    return model.initial_state(rows, device or next(model.parameters()).device)


def previous_actions(state):
    return state['echo']


def step(model, packed, state=None, *, enabled_aux=(), reset_before=None):
    from ..policy import distribution
    if state is None:
        state = initial_state(model,len(packed),packed.device)
    if reset_before is None:
        reset_before = packed.new_zeros(len(packed),dtype=torch.bool)
    raw, next_state = model(packed[:,None],state,previous_actions(state)[:,None],reset_before[:,None],enabled_aux)
    raw = raw.flatten_time()
    return distribution(raw,packed,penalty=False),next_state


def parameter_map(model):
    """Checkpoint names in the optimizer's iteration order, independent of the state layout."""
    return {k.removeprefix("p."): v for k,v in model.named_parameters()}


@torch.no_grad()
def load_parameters(model, arrays):
    params = parameter_map(model)
    if params.keys() != arrays.keys():
        raise ValueError('Parameter names changed')
    for key, p in params.items():
        value = torch.tensor(arrays[key])
        if value.shape != p.shape or value.dtype != p.dtype:
            raise ValueError(f'Parameter layout changed for {key}')
        p.copy_(value)


def training_parameter_keys(model):
    return public_parameter_keys(model) if isinstance(model,str) else frozenset(parameter_map(model))


@lru_cache(maxsize=2)
def _board_shapes(name):
    from .board_actor import BoardActor
    with torch.random.fork_rng(devices=[]):
        model = BoardActor(name.removeprefix('board_'))
    return {k:tuple(p.shape) for k,p in model.named_parameters()}


def public_shapes(profile):
    name = profile_name(profile)
    return dict(_board_shapes(name)) if is_board(name) else research_shapes(name)


def public_parameter_keys(model):
    return frozenset(public_shapes(model))


def layout_digest(model, *, click_feedback=None):
    name = profile_name(model)
    spec = dict(profile=name, public=public_shapes(name), dtype='float32',
                state=state_schema(name), semantics='strict-d20-r5-open80-joint-v2')
    if is_board(name):
        spec['semantics'] = 'player-board-1-d20-r5-open80-rope64-probability'
        if click_feedback is None:
            click_feedback = getattr(getattr(model, 'cfg', None), 'click_feedback', True)
        if click_feedback:
            spec['semantics'] += '-click1'
    return sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def layout_options(profile, digest):
    """A published board policy keeps the click semantics it was trained with."""
    if digest == layout_digest(profile):
        return {}
    if is_board(profile) and digest == layout_digest(profile, click_feedback=False):
        return dict(click_feedback=False)
    raise ValueError('Incompatible policy layout')


def expand_frozen_weights(model):
    if model.training or any(w.requires_grad for w in model.parameters()):
        raise ValueError('Expected frozen policy')
    if is_board(model):
        return {}
    return {k:model.expand_weight(k,w) for k,w in model.p.items() if k not in AUX_KEYS}
