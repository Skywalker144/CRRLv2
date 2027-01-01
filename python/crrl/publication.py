"""Public policy snapshots for evaluation, separate from resumable learner state."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .env.schema import match_protocol
from .models import registry
from .models.export import ACTOR_FORMAT, _actor_digest, contract, export_actor
from .models.primitives import BF16, COMPENSATED


def observation_from_manifest(doc):
    if (not isinstance(doc, dict) or doc.get('format') != ACTOR_FORMAT
            or doc.get('profile') not in registry.PROFILES):
        raise ValueError(f'Expected a {ACTOR_FORMAT} policy')
    expected = contract(doc['profile'], **registry.layout_options(doc['profile'], doc.get('layout_sha256')))
    if (set(doc) != set(expected) | {'update','npz_sha256'}
            or any(doc[k] != v or type(doc[k]) is not type(v) for k,v in expected.items())
            or not isinstance(doc['npz_sha256'],str) or len(doc['npz_sha256']) != 64
            or type(doc['update']) is not int or doc['update'] < 0):
        raise ValueError('Incompatible policy, layout or observation contract')
    return registry.A1


def check_opponent(path, observation, profile=None):
    opponent = policy(path, 'cpu')
    match_protocol((observation, opponent.observation))
    if profile is not None and registry.is_board(profile) != registry.is_board(opponent.model):
        raise ValueError('Cannot mix Board and V4 player packets in one evaluation')


def public_digest(params):
    return _actor_digest({k: v for k, v in params.items() if not k.startswith(('aux/', 'aux.'))})


def publish(folder, actor, update):
    path = Path(folder)/f'actor_u{update:06d}.npz'
    export_actor(path, actor, update=update)
    return path


def load_tensors(model, payload, keys):
    """Validate exact keys, shapes and values before replacing any weights."""
    params = registry.parameter_map(model)
    with np.load(BytesIO(payload), allow_pickle=False) as weights:
        if sorted(weights.files) != sorted(keys):
            raise ValueError('Snapshot contains unexpected tensors')
        arrays = {k:weights[k] for k in keys}
    for k, x in arrays.items():
        if k not in params or x.shape != params[k].shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f'Invalid policy parameter {k}')
    with torch.no_grad():
        for k, x in arrays.items():
            params[k].copy_(torch.from_numpy(x))


class ResearchPolicy:
    def __init__(self, path, doc, device, mode=COMPENSATED, *, expected_sha=None):
        if mode not in (BF16, COMPENSATED):
            raise ValueError('Unsupported policy precision')
        self.observation = observation_from_manifest(doc)
        # Hash and decode the same bytes, including during concurrent publication.
        payload = Path(path).read_bytes()
        actual = sha256(payload).hexdigest()
        if actual != doc['npz_sha256'] or expected_sha is not None and actual != expected_sha:
            raise ValueError('Actor archive SHA-256 mismatch')
        self.manifest = doc
        options = registry.layout_options(doc['profile'], doc['layout_sha256'])
        self.model = registry.build(doc['profile'], mode=mode, enabled_aux=(), **options).eval().requires_grad_(False)
        load_tensors(self.model, payload, registry.public_parameter_keys(self.model))
        self.device = torch.device(device)
        self.model.to(self.device)


def a1_snapshot(path, template, *, expected_sha=None):
    source = policy(path, 'cpu', mode=BF16, expected_sha=expected_sha)
    if source.manifest['layout_sha256'] != registry.layout_digest(template):
        raise ValueError('Incompatible policy layout')
    return source


def policy(path, device, mode=COMPENSATED, *, expected_sha=None):
    path = Path(path)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    return ResearchPolicy(path, doc, device, mode, expected_sha=expected_sha)
