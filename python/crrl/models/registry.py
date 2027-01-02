"""Construction, public layout and the single-step rollout adapter."""
from functools import lru_cache
from hashlib import sha256
import json
import torch

from ..env.schema import Observation
from ._parameters import AUX_KEYS
from .recurrent_state import (ACTION_FORECAST, BOARD_PROFILES, MEMENTO, MEMENTO_V2, PROFILES, VARIANTS, variant,
                              ECHO_WIDTH as ACTION_HISTORY_WIDTH, gather_rows, reset_rows,
                              record_action, state_schema as _schema, zero_state)
from .recurrent_actor import RecurrentActor, research_shapes

A1 = Observation()
DYNAMICS = ('legacy_v2',) + ACTION_FORECAST


def profile_name(profile):
    name = profile.cfg.name if hasattr(profile, 'cfg') else profile
    if name == 'legacy_tf':
        return 'rs_3m_gru'  # retain the original identity in archives and state schemas
    if name not in PROFILES:
        raise ValueError(f'Unknown policy {name}')
    return name


def is_board(profile):
    return profile_name(profile) in BOARD_PROFILES


def uses_visible_age(profile):
    return profile_name(profile) == 'memento_v3'


def build(profile, *, observation=None, idm=False, dynamics=False, **kwargs):
    if observation is not None and observation != A1:
        raise ValueError("Expected Player View with 20 command ticks and 5 reaction ticks")
    profile = profile_name(profile)
    if idm and profile != 'board_tf':
        raise ValueError('IDM requires board_tf')
    if dynamics and profile not in DYNAMICS:
        raise ValueError('Dynamics requires a supported Legacy or Memento actor')
    if uses_visible_age(profile):
        from .memento.v3 import Actor
        return Actor(profile, dynamics=dynamics, **kwargs)
    if profile in MEMENTO_V2:
        from .memento.v2 import Actor
        return Actor(profile, dynamics=dynamics, **kwargs)
    if profile in MEMENTO:
        from .memento import Actor
        return Actor(profile, dynamics=dynamics, **kwargs)
    if is_board(profile):
        from .board_player import BoardPlayer
        return BoardPlayer(profile, idm=idm, **kwargs)
    if profile == 'legacy_v2':
        from .legacy_v2 import Actor
        return Actor(dynamics=dynamics, **kwargs)
    if profile == 'legacy_v3':
        from .legacy_v3 import Actor
        return Actor(dynamics=dynamics, **kwargs)
    return RecurrentActor(profile, **kwargs)


def state_schema(model):
    return _schema(profile_name(model))


def initial_state(model, rows, device=None):
    if isinstance(model, str):
        return zero_state(profile_name(model), rows, device or 'cpu')
    return model.initial_state(rows, device or next(model.parameters()).device)


def previous_actions(state):
    return state['echo']


def fits_graph(packed, state):
    if 'objects' not in state:
        return True
    from .entity_memento.frames import graph_bucket
    return graph_bucket(packed, state) is not None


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
    if getattr(getattr(model, 'cfg', None), 'name', None) in VARIANTS:
        return dict(model.core.named_parameters())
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


@lru_cache(maxsize=None)
def _board_shapes(name, version):
    from .board_actor import BoardActor
    with torch.random.fork_rng(devices=[]):
        model = (variant(name).Actor(enabled_aux=()) if name in VARIANTS else
                 BoardActor(name.removeprefix('board_'), version=version))
    return {k:tuple(p.shape) for k,p in model.named_parameters()}


def public_shapes(profile, *, version=None):
    name = profile_name(profile)
    if name in MEMENTO:
        from . import memento
        return memento.public_shapes(name)
    if name == 'legacy_v2':
        from . import legacy_v2
        return legacy_v2.public_shapes()
    if name == 'legacy_v3':
        from . import legacy_v3
        return legacy_v3.public_shapes()
    if version is None:
        version = getattr(getattr(profile, 'cfg', None), 'version', 2)
    return dict(_board_shapes(name, version)) if is_board(name) else research_shapes(name)


def public_parameter_keys(model):
    return frozenset(public_shapes(model))


def layout_digest(model, *, click_feedback=None, version=None):
    name = profile_name(model)
    if version is None:
        version = getattr(getattr(model, 'cfg', None), 'version', 2)
    spec = dict(profile=name, public=public_shapes(name, version=version), dtype='float32',
                state=state_schema(name), semantics='strict-d20-r5-open80-joint-v2')
    if name in MEMENTO:
        from .memento import state_spec
        spec['semantics'] = ('strict-d20-r5-open80-memento-attention-v2' if name in MEMENTO_V2
                             else 'strict-d20-r5-open80-memento-sampled-action-v1')
        spec['state_types'] = {k: str(dtype) for k, (_, dtype) in state_spec(name).items()}
        if uses_visible_age(name):
            spec['semantics'] = 'strict-d20-r5-open80-memento-unified-v3-visible-age-v1'
    if name == 'legacy_v3':
        from .legacy_v3 import STATE
        spec['semantics'] = 'strict-d20-r5-open80-eight-card-delta-v1'
        spec['state_types'] = {k: str(dtype) for k, (_, dtype) in STATE.items()}
    if is_board(name):
        spec['semantics'] = f'player-board-{version}-d20-r5-open80-rope64-probability'
        if click_feedback is None:
            click_feedback = getattr(getattr(model, 'cfg', None), 'click_feedback', True)
        if click_feedback:
            spec['semantics'] += '-click1'
        if name in VARIANTS:
            if version != 2 or not click_feedback:
                raise ValueError('Experimental actors require Board v2 click feedback')
            spec['semantics'] = 'player-board-2-d20-r5-probability-click1-variant-v1'
            spec['state_types'] = {k: str(dtype) for k, (_, dtype) in variant(name).STATE.items()}
    return sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def layout_options(profile, digest):
    """A published board policy keeps the click semantics it was trained with."""
    if digest == layout_digest(profile):
        return {}
    if is_board(profile) and profile_name(profile) not in VARIANTS:
        for version in ((2,) if profile_name(profile) in ('board_tf', 'board_tf_v2') else (2, 1)):
            for click in (False, True):
                if digest == layout_digest(profile, version=version, click_feedback=click):
                    return dict(version=version, click_feedback=click)
    raise ValueError('Incompatible policy layout')


def expand_frozen_weights(model):
    if model.training or any(w.requires_grad for w in model.parameters()):
        raise ValueError('Expected frozen policy')
    if is_board(model):
        return {}
    return {k:model.expand_weight(k,w) for k,w in model.p.items() if k not in AUX_KEYS}
