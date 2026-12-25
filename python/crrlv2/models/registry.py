"""Construction, public layout and the single-step rollout adapter."""
from hashlib import sha256
import json
import torch

from ..env.schema import Observation
from ._parameters import AUX_KEYS
from .recurrent_state import (PROFILES, ECHO_WIDTH as ACTION_HISTORY_WIDTH, gather_rows, reset_rows,
                              record_action, state_schema as _schema, zero_state)
from .recurrent_actor import RecurrentActor, research_shapes

A1 = Observation()


def profile_name(profile):
    name = profile.cfg.name if hasattr(profile, 'cfg') else profile
    if name not in PROFILES:
        raise ValueError(f'Unknown policy {name}')
    return name


def build(profile, *, observation=None, **kwargs):
    if observation is not None and observation != A1:
        raise ValueError("Expected Player View with 20 command ticks and 5 reaction ticks")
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
    return frozenset(model.p) if hasattr(model,'p') else public_parameter_keys(model)


def public_parameter_keys(model):
    return frozenset(research_shapes(profile_name(model)))


def layout_digest(model):
    name = profile_name(model)
    spec = dict(profile=name, public=research_shapes(name), dtype='float32',
                state=state_schema(name), semantics='strict-d20-r5-open80-joint-v2')
    return sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def expand_frozen_weights(model):
    if model.training or any(w.requires_grad for w in model.parameters()):
        raise ValueError('Expected frozen policy')
    return {k:model.expand_weight(k,w) for k,w in model.p.items() if k not in AUX_KEYS}
