"""One policy interface for training, frozen opponents, publication and evaluation."""
from dataclasses import asdict
from hashlib import sha256
import json

from ..env.schema import Observation
from ._parameters import AUX_KEYS, ApexConfig, _actor_parameters
from .apex import ApexActor, PolicyOutput
from .primitives import expand
from .recurrent_state import GRU_PROFILE, LOOP_DEPTHS, PROFILES, record_action, state_schema as _schema, zero_state

A1 = Observation(20,False,False,False,5,True)


def profile_name(profile):
    if hasattr(profile, 'cfg'):
        profile = profile.cfg.name
    return profile if profile in PROFILES else ApexConfig(profile).name


def recurrent(model):
    return getattr(model, 'stateful', False)


def build(profile, *, observation=None, **kwargs):
    name = profile_name(profile)
    if observation is not None:
        kwargs = asdict(observation) | kwargs
    if name in PROFILES:
        from .recurrent_actor import RecurrentActor
        return RecurrentActor(name, **(asdict(A1) | kwargs))
    if kwargs.pop('aux_mode','legacy') != 'legacy':
        raise ValueError('Wave 3 heads require an A1 recurrent policy')
    return ApexActor(name, **kwargs)


def state_schema(model):
    return _schema(profile_name(model))


def initial_state(model, rows, device=None):
    if isinstance(model, str):
        return zero_state(profile_name(model),rows,device or 'cpu')
    if not recurrent(model):
        return None
    return zero_state(model.cfg.name, rows, device or next(model.parameters()).device)


def step(model, packed, oracle, state=None, *, reset_before=None, **kwargs):
    if not recurrent(model):
        return model(packed, oracle, **kwargs), None
    return model.step(packed, oracle, state, reset_before=reset_before, **kwargs)


def reshape_output(out, *shape):
    return PolicyOutput(**{key:(value.reshape(*shape,*value.shape[1:]) if value is not None else None)
                           for key,value in vars(out).items() if key != 'features'})


def forward_sequence(model, packed, oracle, state=None, *, actions=None, reset_before=None,
                     prev_actions=None, **kwargs):
    """[B,K,...] -> output with the same leading axes, final physical state."""
    if recurrent(model):
        return model.forward_sequence(packed, oracle, state, actions=actions, reset_before=reset_before,
                                      prev_actions=prev_actions, **kwargs)
    out = model(packed.flatten(0,1), oracle.flatten(0,1), **kwargs)
    return reshape_output(out, *packed.shape[:2]), None


def _shapes(model):
    name = profile_name(model)
    if name in PROFILES:
        from .recurrent_actor import research_shapes
        return research_shapes(name)
    return _actor_parameters(ApexConfig(name), None)


def training_parameter_keys(model):
    keys = frozenset(_shapes(model))
    if getattr(model,'aux_mode','legacy') != 'legacy':
        from .world_model import shapes
        keys = keys.union(shapes(model.cfg,model.aux_mode))
    return keys


def public_parameter_keys(model):
    return frozenset(_shapes(model))-AUX_KEYS


def layout_digest(model):
    name = profile_name(model)
    spec = dict(profile=name, public={k:v for k,v in _shapes(name).items() if k not in AUX_KEYS},
                dtype='float32', state=state_schema(name), semantics='intent-v1-grid-v1-gru-v1')
    from . import anci, associative_memory, rs_loop
    if name == GRU_PROFILE:
        spec['semantics'] = 'intent-v1-grid-v1-invariant-gru-enemy-deploy-sqrt-v1'
    if name == rs_loop.PROFILE:
        spec['planner_loop'] = rs_loop.layout()
    if name in associative_memory.PROFILES:
        spec['associative_memory'] = associative_memory.layout()
    if name in anci.PROFILES:
        spec['anci'] = anci.layout(name)
    return sha256(json.dumps(spec, sort_keys=True, separators=(',',':')).encode()).hexdigest()


def expand_frozen_weights(model):
    if model.training or any(w.requires_grad for w in model.parameters()):
        raise ValueError('Expected a frozen policy snapshot')
    fn = model.expand_weight if recurrent(model) else expand
    return {k:fn(k,w) for k,w in model.p.items()}
