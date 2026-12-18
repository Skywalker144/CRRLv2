"""Public policy snapshots for evaluation, separate from resumable learner state."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .env.schema import CONTRACT
from .models import ApexActor
from .models.apex_deploy import Apex18MActor
from .models.export import AUX_KEYS, _actor_digest, export_actor
from .models.primitives import COMPENSATED
from .training.checkpoint import atomic, canonical, digest

RESEARCH = 'crrlv2_research_policy_v1'


def public_digest(params):
    """Use the deployment archive's FP32 digest, excluding training-only heads."""
    return _actor_digest({k: v for k, v in params.items() if k not in AUX_KEYS})


def publish(folder, actor, update):
    path = Path(folder)/f'actor_u{update:06d}.npz'
    if actor.cfg.name == CONTRACT['profile']:
        export_actor(path, actor, update=update)
    else:
        buf = BytesIO()
        np.savez(buf, **{k: v.detach().cpu().numpy() for k, v in actor.p.items() if k not in AUX_KEYS})
        atomic(path, buf.getvalue())
        atomic(path.with_suffix('.json'), canonical(dict(format=RESEARCH, update=update,
               profile=actor.cfg.name, contract=CONTRACT, npz_sha256=digest(path))))
    return path


class ResearchPolicy:
    def __init__(self, path, doc, device):
        if (doc.get('profile') not in ('apex_6m', 'apex_10m') or doc.get('contract') != CONTRACT
                or doc.get('npz_sha256') != digest(path)):
            raise ValueError('Incompatible research policy or digest')
        self.manifest = doc
        self.model = ApexActor(doc['profile'], mode=COMPENSATED).eval().requires_grad_(False)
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
        out = self.model(*(torch.from_numpy(x.view(np.int32)).to(self.device) for x in (packed, oracle)))
        return out.act.cpu().numpy(), out.tile.cpu().numpy()


def policy(path, device):
    doc = json.loads(path.with_suffix('.json').read_bytes())
    if doc.get('format') == RESEARCH:
        return ResearchPolicy(path, doc, device)
    return Apex18MActor(path, device=device)
