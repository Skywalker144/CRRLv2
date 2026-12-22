"""Public policy snapshots for evaluation, separate from resumable learner state."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .env.schema import CONTRACT, Observation, match_protocol
from .models import ApexActor, registry
from .models.apex_deploy import Apex18MActor
from .models.export import AUX_KEYS, _actor_digest, export_actor
from .models.primitives import BF16, COMPENSATED
from .training.checkpoint import atomic, canonical, digest

LEGACY = 'crrlv2_research_policy_v1'
PREVIOUS = 'crrlv2_research_policy_v2'
RESEARCH = 'crrlv2_research_policy_v3'
RECURRENT = 'crrlv2_research_policy_v4'


def split_depth(spec):
    """Strip a terminal #L=N before parsing aliases or evaluation temperatures."""
    base,sep,depth = str(spec).rpartition('#L=')
    if not sep:
        return str(spec),None
    if not base or '#L=' in base or not depth.isdecimal() or int(depth) < 1:
        raise ValueError('Expected a positive depth suffix #L=N')
    return base,int(depth)


def depth_options(doc, override=None):
    if doc['profile'] not in registry.LOOP_DEPTHS:
        if override is not None or 'think_loops_eval' in doc:
            raise ValueError('think_loops requires a loop profile')
        return {}
    default = doc.get('think_loops_eval',registry.LOOP_DEPTHS[doc['profile']])
    depth = default if override is None else override
    if any(type(x) is not int or x < 1 for x in (default,depth)):
        raise ValueError('Expected positive think_loops')
    return dict(think_loops=depth)


def observation_from_manifest(doc):
    if doc.get('profile') in registry.PROFILES and doc.get('format') != RECURRENT:
        raise ValueError('Stateful profiles require a v4 manifest')
    keys = asdict(Observation())
    versions = Observation().versions
    if doc.get('format') == PREVIOUS:
        for key in ('reaction_delay_ticks', 'strict_human_obs'):
            if key in doc:
                raise ValueError('Unexpected observation metadata in v2 policy')
            keys.pop(key)
    if doc.get('format') in (PREVIOUS, RESEARCH, RECURRENT):
        if not keys.keys() <= doc.keys():
            raise ValueError('Missing observation contract')
        obs = Observation(**{k:doc[k] for k in keys})
        if any(doc.get(k) != v for k, v in obs.versions.items()):
            raise ValueError('Incompatible observation contract')
        if doc['format'] == RECURRENT:
            name = doc.get('profile')
            if (obs != registry.A1 or name not in registry.PROFILES or doc.get('architecture') != name
                    or doc.get('layout_sha256') != registry.layout_digest(name)
                    or doc.get('state_schema') != registry.state_schema(name)
                    or doc.get('contract') != CONTRACT):
                raise ValueError('Invalid v4 architecture, layout or observation')
            depth_options(doc)
        return obs
    if (keys.keys() | versions.keys()) & doc.keys():
        raise ValueError('Unexpected observation metadata in legacy policy')
    return Observation()


def check_opponent(path, observation):
    path = Path(path)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    match_protocol((observation, observation_from_manifest(doc)))
    if doc.get('format') in (LEGACY, PREVIOUS, RESEARCH, RECURRENT):
        ResearchPolicy(path, doc, 'cpu')
    else:
        ApexActor.from_npz(path)


def public_digest(params):
    """Use the deployment archive's FP32 digest, excluding training-only heads."""
    return _actor_digest({k: v for k, v in params.items() if k not in AUX_KEYS and not k.startswith(('aux_wm/','aux_belief_v2/'))})


def publish(folder, actor, update):
    path = Path(folder)/f'actor_u{update:06d}.npz'
    if actor.cfg.name == CONTRACT['profile'] and actor.observation == Observation():
        export_actor(path, actor, update=update)
    else:
        buf = BytesIO()
        is_v4 = registry.recurrent(actor)
        keys = registry.public_parameter_keys(actor)
        if set(actor.p) != registry.training_parameter_keys(actor):
            raise ValueError('Unexpected policy parameter layout')
        params = {k:v.detach().cpu().numpy() for k,v in actor.p.items() if k in keys}
        extra = {}
        if is_v4:
            if actor.observation != registry.A1 or not all(np.isfinite(v).all() for v in params.values()):
                raise ValueError('Invalid v4 policy')
            extra = dict(architecture=actor.cfg.name, layout_sha256=registry.layout_digest(actor),
                         state_schema=registry.state_schema(actor))
            if actor.cfg.name in registry.LOOP_DEPTHS:
                extra['think_loops_eval'] = actor.think_loops_eval
        np.savez(buf, **params)
        atomic(path, buf.getvalue())
        atomic(path.with_suffix('.json'), canonical(dict(format=RECURRENT if is_v4 else RESEARCH, update=update, **extra,
               profile=actor.cfg.name, contract=CONTRACT, npz_sha256=digest(path),
               **actor.observation.versions,
               **asdict(actor.observation))))
    return path


class ResearchPolicy:
    def __init__(self, path, doc, device, mode=COMPENSATED, *, expected_sha=None):
        if doc.get('format') not in (LEGACY, PREVIOUS, RESEARCH, RECURRENT) or mode not in (BF16, COMPENSATED):
            raise ValueError('Unsupported research format or precision')
        self.observation = observation_from_manifest(doc)
        profiles = ('apex_6m', 'apex_10m') if doc['format'] == LEGACY else ('apex_6m', 'apex_10m', CONTRACT['profile'])
        if doc['format'] == RECURRENT:
            profiles = registry.PROFILES
        if expected_sha is not None:
            # Read once. A concurrent publisher replacing the NPZ cannot
            # change what is decoded between digest validation and admission.
            payload = Path(path).read_bytes()
            actual = sha256(payload).hexdigest()
            if actual != expected_sha:
                raise ValueError('Opponent manifest digest mismatch')
            path = BytesIO(payload)
        else:
            actual = digest(path)
        if (doc.get('profile') not in profiles or type(doc.get('update')) is not int or doc['update'] < 0 or doc.get('contract') != CONTRACT
                or doc.get('npz_sha256') != actual):
            raise ValueError('Incompatible research policy or digest')
        self.manifest = doc
        self.model = registry.build(doc['profile'], mode=mode, **asdict(self.observation)).eval().requires_grad_(False)
        if doc['profile'] in registry.LOOP_DEPTHS:
            self.model.think_loops_eval = depth_options(doc)['think_loops']
        with np.load(path, allow_pickle=False) as weights:
            if sorted(weights.files) != sorted(registry.public_parameter_keys(self.model)):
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
        if registry.recurrent(self.model):
            raise ValueError('Stateful inference requires explicit registry.step and record_action')
        if not self.observation.use_oracle:
            oracle = np.empty((len(packed), 0), np.int32)
        out = self.model(*(torch.from_numpy(x.view(np.int32)).to(self.device) for x in (packed, oracle)))
        return out.act.cpu().numpy(), out.tile.cpu().numpy()


def a1_snapshot(path, template, *, expected_sha=None):
    """Strict same-layout import, including v3 snapshots without a layout field."""
    path = Path(path)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    name = registry.profile_name(template)
    expected = RECURRENT if registry.recurrent(template) else RESEARCH
    if (not isinstance(doc,dict) or template.observation != registry.A1 or doc.get('format') != expected
            or doc.get('profile') != name or doc.get('architecture',name) != name
            or observation_from_manifest(doc) != template.observation):
        raise ValueError('Incompatible A1 policy profile or observation')
    # v4 requires both fields. On older v3 files ResearchPolicy validates the
    # complete public key set and each shape, dtype and value against the factory.
    if (('layout_sha256' in doc and doc['layout_sha256'] != registry.layout_digest(template))
            or ('state_schema' in doc and doc['state_schema'] != registry.state_schema(template))):
        raise ValueError('Incompatible A1 policy layout')
    return ResearchPolicy(path,doc,'cpu',mode=BF16,expected_sha=expected_sha)


def exploiter_weights(path, template, *, expected_sha=None):
    """Load public weights and reconstruct only the missing training-only fields."""
    if template.observation == registry.A1:
        loaded = a1_snapshot(path,template,expected_sha=expected_sha)
        source,version = loaded.model,loaded.manifest['update']
    else:
        if expected_sha is not None:
            raise ValueError('External manifests require A1')
        source = ApexActor.from_npz(path)
        if source.cfg != template.cfg or template.observation.reaction_delay_ticks or template.observation.strict_human_obs:
            raise ValueError('incompatible exploiter')
        version = source.update
    keys = registry.public_parameter_keys(template)
    if set(template.p) != registry.training_parameter_keys(template):
        raise ValueError('Unexpected learner parameter layout')
    weights = {k:(source.p[k].detach().cpu().numpy() if k in keys else np.zeros(tuple(v.shape),np.float32))
               for k,v in template.p.items()}
    return weights,version


def policy(path, device, mode=COMPENSATED, *, think_loops=None):
    source,depth = split_depth(path)
    if depth is not None:
        if think_loops is not None:
            raise ValueError('Specify think_loops only once')
        think_loops = depth
    path = Path(source)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    if think_loops is not None:
        depth_options(doc,think_loops)
    if doc.get('format') in (LEGACY, PREVIOUS, RESEARCH, RECURRENT):
        result = ResearchPolicy(path, doc, device, mode)
        if think_loops is not None:
            result.model.think_loops_eval = think_loops
        return result
    observation_from_manifest(doc)
    return Apex18MActor(path, device=device)
