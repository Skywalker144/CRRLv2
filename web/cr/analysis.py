"""Read-only diagnostics from the playing Actor's public forward pass."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from crrlv2.models._parameters import AUX_KEYS
from crrlv2.models.apex_deploy import GREEDY, apply_eval_temp_7way, extract_legal_masks
from crrlv2.models.distribution import expectation
from crrlv2.models import registry
from crrlv2.models.export import HEAD_FORMAT
from crrlv2.publication import load_tensors


def load_heads(path, actor):
    """An optional, checksum-bound sidecar. Missing heads never use random defaults."""
    path = Path(path)
    if path.parent.name != 'policies':
        return frozenset()
    target = path.parent.parent/'analysis_heads'/path.name
    if not target.is_file():
        return frozenset()
    payload = target.read_bytes()
    meta = json.loads(target.with_suffix('.json').read_bytes())
    tasks = meta.get('tasks') if isinstance(meta,dict) else None
    expected = dict(format=HEAD_FORMAT, profile=actor.manifest['profile'],
                    update=actor.manifest['update'], actor_sha256=actor.manifest['npz_sha256'],
                    aux_sha256=sha256(payload).hexdigest(), tasks=tasks)
    if (meta != expected or not isinstance(tasks,list) or not tasks
            or any(not isinstance(t,str) or 'aux/'+t not in AUX_KEYS for t in tasks)
            or tasks != sorted(set(tasks))):
        raise ValueError('Analysis heads do not match published Actor')
    options = registry.layout_options(meta['profile'], actor.manifest['layout_sha256'])
    model = registry.build(meta['profile'],mode=actor.model.mode,enabled_aux=tasks,**options).eval().requires_grad_(False)
    public = registry.public_parameter_keys(model)
    load_tensors(model, payload, set(registry.parameter_map(model)) - public)
    model.to(actor.device)
    with torch.no_grad():
        dst, src = registry.parameter_map(model), registry.parameter_map(actor.model)
        for key in public:
            dst[key].copy_(src[key])
    actor.model = model
    return model.enabled_aux


def predictions(out, enabled, names):
    result = {}
    if 'value' in enabled:
        v = float(expectation(out.value_logits[0].float()).clamp(-1, 1))
        # Discounted Actor return rescaled to [0,1], not a calibrated win probability.
        result.update(value=v, win_probability=(1+v)/2)
    if {'opp_deck', 'opp_cycle'} <= enabled:
        deck = out.opp_deck_logits[0].float().sigmoid()
        in_hand = out.opp_cycle_logits[0].float().softmax(-1)[:,0]
        score = (deck * in_hand).cpu().numpy()
        result['predicted_hand'] = [names[i+1] for i in np.argsort(-score, kind='stable')[:4]]
    if 'opp_elixir' in enabled:
        p = out.opp_elixir_logits[0].float().softmax(-1).cpu().numpy()
        result['predicted_elixir'] = float(np.clip(p @ np.linspace(0,10,21),0,10))
    return result


def placements(packet, act, tiles, temps, *, board=False):
    """P(card play) and P(location | card play) in board units, player at bottom."""
    legal, mask = extract_legal_masks(packet)
    legal &= act[1:] > -1e8  # the player may have just clicked a still-lit slot
    if not legal[:4].any():
        return 0., []
    if temps == GREEDY:
        slot = int(np.where(legal, act[1:], -np.inf).argmax())
        if slot >= 4:
            return 0., []
        weights = np.eye(4)[slot]
        prob = 1-float(torch.from_numpy(act).softmax(0)[0])
    else:
        z = apply_eval_temp_7way(act, legal, temps[1])
        p = z.masked_fill(~torch.tensor([True, *legal.tolist()]), -torch.inf).softmax(0)[1:5]
        prob = float(p.sum())
        if not prob:
            return 0., []
        weights = p.numpy()/prob
    # Even footprints lie on intersections. Keep them separate from cell centres.
    layers = np.zeros((2, 576))
    for i, weight in enumerate(weights):
        if not weight:
            continue
        layer = layers[(int(packet[176]) >> (8+i)) & 1]
        if temps == GREEDY:
            z = np.where(mask[i], tiles[i], -np.inf)
            if board:
                tied = mask[i] & (z == z.max())
                layer[tied] += weight / tied.sum()
            else:
                layer[z.argmax()] += weight
        else:
            z = torch.from_numpy(tiles[i]).float().masked_fill(~torch.from_numpy(mask[i]), -torch.inf)
            layer += weight*(z/temps[2]).softmax(0).numpy()
    # Opposite seats always face each other. Raw indices are in the AI's local frame.
    points = []
    for layer, shift in zip(layers, (.5, 0.)):
        for tid in np.flatnonzero(layer):
            row, col = divmod(int(tid), 18)
            points.append((18-col-shift, row+shift, float(layer[tid])))
    return prob, points
