"""Write the current public policy contract and an optional training-head sidecar."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ..env.schema import CONTRACT, WEIGHTS
from . import registry
from ._parameters import AUX_KEYS

ACTOR_FORMAT = 'crrlv2_policy_v5'
HEAD_FORMAT = 'crrlv2_analysis_v1'


def _actor_digest(arrays):
    h = sha256()
    for key in sorted(arrays):
        h.update(memoryview(np.ascontiguousarray(arrays[key])).cast("B"))
    return h.hexdigest()


def _archive(actor, keys):
    arrays = {}
    params = registry.parameter_map(actor)
    for name in sorted(keys):
        x = params[name].detach().cpu().numpy()
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f'Invalid parameter {name}')
        arrays[name] = x
    buf = BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def contract(profile, *, click_feedback=None, version=None):
    return dict(format=ACTOR_FORMAT, profile=profile, architecture=profile,
                contract=CONTRACT, layout_sha256=registry.layout_digest(profile, click_feedback=click_feedback,
                                                                      version=version),
                state_schema=registry.state_schema(profile), **asdict(registry.A1), **registry.A1.versions)


def export_actor(path, actor, *, update):
    """The policy NPZ never contains private supervision or analysis tensors."""
    from ..training.checkpoint import atomic, canonical

    path = Path(path)
    if path.suffix != '.npz' or path.resolve().is_relative_to(WEIGHTS.resolve()):
        raise ValueError('Choose a new .npz path outside the frozen weights directory')
    if actor.observation != registry.A1 or type(update) is not int or update < 0:
        raise ValueError('Expected strict D20 + reaction 5 and a nonnegative update')
    public = registry.public_parameter_keys(actor)
    params = registry.training_parameter_keys(actor)
    if registry.is_board(actor):
        # The two-frame inverse model belongs only to a training checkpoint.
        params = {k for k in params if not k.startswith('aux.idm.')}
        heads = {k for k in params if k.startswith('aux.')}
        if {k.split('.')[1] for k in heads} != actor.enabled_aux:
            raise ValueError('Unexpected board analysis heads')
    else:
        if actor.cfg.name in registry.DYNAMICS:
            params = {k for k in params if not k.startswith('aux.dynamics.')}
        heads = {'aux/'+name for name in actor.enabled_aux}
        if not heads <= AUX_KEYS:
            raise ValueError('Unexpected analysis heads')
    if params != public | heads:
        raise ValueError('Unexpected policy parameter layout')
    payload = _archive(actor, public)
    doc = dict(contract(actor.cfg.name, click_feedback=getattr(actor.cfg, 'click_feedback', None),
                        version=getattr(actor.cfg, 'version', None)),
               update=update, npz_sha256=sha256(payload).hexdigest())
    # Analysis stays out of Elo, PFSP and inference-only archives. Publish the
    # manifest last so a reader can never silently pair heads with another run.
    target = path.parent.parent/'analysis_heads'/path.name
    if path.parent.name == 'policies' and not heads and target.exists():
        raise ValueError('Refusing to publish a headless policy over existing analysis heads')
    if heads and path.parent.name == 'policies' and path.parent.parent.name != 'elo':
        aux = _archive(actor, heads)
        meta = dict(format=HEAD_FORMAT, profile=doc['profile'], update=update,
                    actor_sha256=doc['npz_sha256'], aux_sha256=sha256(aux).hexdigest(),
                    tasks=sorted(actor.enabled_aux))
        atomic(target, aux)
        atomic(target.with_suffix('.json'), canonical(meta))
    atomic(path, payload)
    atomic(path.with_suffix('.json'), canonical(doc))
    return doc
