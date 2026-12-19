"""Public policy snapshots for evaluation, separate from resumable learner state."""
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .env.schema import CONTRACT, Observation, match_protocol
from .models import ApexActor
from .models.apex_deploy import Apex18MActor
from .models.export import AUX_KEYS, _actor_digest, export_actor
from .models.primitives import BF16, COMPENSATED
from .training.checkpoint import atomic, canonical, digest

LEGACY = 'crrlv2_research_policy_v1'
PREVIOUS = 'crrlv2_research_policy_v2'
RESEARCH = 'crrlv2_research_policy_v3'


def observation_from_manifest(doc):
    keys = asdict(Observation())
    versions = Observation().versions
    if doc.get('format') == PREVIOUS:
        for key in ('reaction_delay_ticks', 'strict_human_obs'):
            if key in doc:
                raise ValueError('Unexpected observation metadata in v2 policy')
            keys.pop(key)
    if doc.get('format') in (PREVIOUS, RESEARCH):
        if not keys.keys() <= doc.keys():
            raise ValueError('Missing observation contract')
        obs = Observation(**{k:doc[k] for k in keys})
        if any(doc.get(k) != v for k, v in obs.versions.items()):
            raise ValueError('Incompatible observation contract')
        return obs
    if (keys.keys() | versions.keys()) & doc.keys():
        raise ValueError('Unexpected observation metadata in legacy policy')
    return Observation()


def check_opponent(path, observation):
    path = Path(path)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    match_protocol((observation, observation_from_manifest(doc)))
    if doc.get('format') in (LEGACY, PREVIOUS, RESEARCH):
        ResearchPolicy(path, doc, 'cpu')
    else:
        ApexActor.from_npz(path)


def public_digest(params):
    """Use the deployment archive's FP32 digest, excluding training-only heads."""
    return _actor_digest({k: v for k, v in params.items() if k not in AUX_KEYS})


def publish(folder, actor, update):
    path = Path(folder)/f'actor_u{update:06d}.npz'
    if actor.cfg.name == CONTRACT['profile'] and actor.observation == Observation():
        export_actor(path, actor, update=update)
    else:
        buf = BytesIO()
        np.savez(buf, **{k: v.detach().cpu().numpy() for k, v in actor.p.items() if k not in AUX_KEYS})
        atomic(path, buf.getvalue())
        atomic(path.with_suffix('.json'), canonical(dict(format=RESEARCH, update=update,
               profile=actor.cfg.name, contract=CONTRACT, npz_sha256=digest(path),
               **actor.observation.versions,
               **asdict(actor.observation))))
    return path


class ResearchPolicy:
    def __init__(self, path, doc, device, mode=COMPENSATED):
        if doc.get('format') not in (LEGACY, PREVIOUS, RESEARCH) or mode not in (BF16, COMPENSATED):
            raise ValueError('Unsupported research format or precision')
        self.observation = observation_from_manifest(doc)
        profiles = ('apex_6m', 'apex_10m') if doc['format'] == LEGACY else ('apex_6m', 'apex_10m', CONTRACT['profile'])
        if (doc.get('profile') not in profiles or type(doc.get('update')) is not int or doc['update'] < 0 or doc.get('contract') != CONTRACT
                or doc.get('npz_sha256') != digest(path)):
            raise ValueError('Incompatible research policy or digest')
        self.manifest = doc
        self.model = ApexActor(doc['profile'], mode=mode, **asdict(self.observation)).eval().requires_grad_(False)
        with np.load(path, allow_pickle=False) as weights:
            if sorted(weights.files) != sorted(set(self.model.p)-AUX_KEYS):
                raise ValueError('Research snapshot contains unexpected tensors')
            for k in weights.files:
                x = weights[k]
                if x.shape != self.model.p[k].shape or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError(f'Invalid research parameter {k}')
                self.model.p[k].copy_(torch.from_numpy(x))
        self.device = torch.device(device)
        self.model.to(self.device)

    @torch.inference_mode()
    def forward_batch(self, packed, oracle):
        if not self.observation.use_oracle:
            oracle = np.empty((len(packed), 0), np.int32)
        out = self.model(*(torch.from_numpy(x.view(np.int32)).to(self.device) for x in (packed, oracle)))
        return out.act.cpu().numpy(), out.tile.cpu().numpy()


def policy(path, device, mode=COMPENSATED):
    doc = json.loads(path.with_suffix('.json').read_bytes())
    if doc.get('format') in (LEGACY, PREVIOUS, RESEARCH):
        return ResearchPolicy(path, doc, device, mode)
    observation_from_manifest(doc)
    return Apex18MActor(path, device=device)
