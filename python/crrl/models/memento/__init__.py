"""Memento: strict V4 perception and sampled-action recurrent memory.

The caller samples *after* the policy returns and records the physical (slot,
tile). Fuse the write into the following cell input so PPO can batch the
encoder and action binding over time. The state carries just one public frame
of binding keys across sequence cuts. No acceptance event enters the policy.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import legacy_v3
from ..legacy_v3.parameters import Config
from ..primitives import FP32, rms
from ..recurrent_actor import _cell
from ..recurrent_state import MEMENTO, MEMENTO_V2, zero_state

V2_WIDTH = 256


def state_spec(name):
    if name not in MEMENTO:
        raise ValueError(f'Unknown Memento profile {name}')
    # Match forward's key order so a sequence starting at reset can replay the
    # same graph as a continuation (the signature includes ordered keys).
    hidden = ([V2_WIDTH], torch.float32) if name in MEMENTO_V2 or name == 'memento_v3' else legacy_v3.STATE['h_inv']
    spec = dict(h_inv=hidden, hand_keys=([7, 192], torch.float32),
                site_keys=([576, 32], torch.float32))
    if name == 'memento_lstm':
        spec['cell'] = ([160], torch.float32)
    snapshot = () if name == 'memento_v3' else ('hist_tag', 'hist_xy', 'hist_val')
    for key in (*snapshot, 'ready', 'orientation', 'echo'):
        spec[key] = legacy_v3.STATE[key]
    return spec


def public_shapes(name):
    # Keep all common V3 draws identical across arms, including the policy heads.
    shapes = {k: v for k, v in legacy_v3.public_shapes().items() if not k.startswith('gru/')}
    shapes.update({
        'memory/slot': (7, 32), 'memory/row': (32, 16), 'memory/col': (18, 16),
        'memory/action': (192 + 32 + 32 + 32, 128),
    })
    if name == 'memento_v3':
        from .v3 import unified_shapes
        return unified_shapes(shapes)
    if name in MEMENTO_V2:
        from .v2 import MEMORY_SHAPES
        return {**shapes, **MEMORY_SHAPES}
    gates = 160 * (4 if name == 'memento_lstm' else 3)
    shapes.update({
        'memory/cards': (192, 16), 'memory/board': (128, 8),
        'memory/planner': (160, 192),
        'memory/x': (576 + 11*16 + 12*8 + 128, gates),
        'memory/h': (160, gates), 'memory/bias': (gates,),
    })
    return shapes


def _previous(keys, initial, indices):
    """Read t-1 using the action that led to t. Only shift selected vectors."""
    b, t = indices.shape
    first = initial.detach().gather(1, indices[:, :1, None].expand(-1, 1, keys.size(-1)))
    if t == 1:
        return first[:, 0]
    src = keys.unflatten(0, (b, t))[:, :-1]
    ix = indices[:, 1:, None, None].expand(-1, -1, 1, keys.size(-1))
    rest = src.gather(2, ix).squeeze(2)
    return torch.cat((first, rest), 1).flatten(0, 1)


class Actor(legacy_v3.Actor):
    click_token = False

    def __init__(self, name, *, seed=0, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.cfg = Config(name)
        shapes = public_shapes(name)
        for k in list(self.p):
            if not k.startswith('aux/') and (k not in shapes or self.p[k].shape != shapes[k]):
                del self.p[k]
        rng = np.random.Generator(np.random.PCG64(seed).jumped(2))
        for k, shape in shapes.items():
            if k in self.p:
                continue
            if k == 'memory/bias':
                value = torch.zeros(shape)
            elif len(shape) == 1:
                value = torch.ones(shape)
            else:
                std = (1. if k in ('memory/slot', 'memory/row', 'memory/col',
                                   'memory/query', 'memory/region', 'memory/summary')
                       else (.25 if k == 'memory/planner' else .5) / math.sqrt(shape[0]))
                if k.startswith('3_plan/') and k.endswith(('/qkv', '/gate_up')):
                    std = 1. / math.sqrt(shape[0])
                value = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32) * np.float32(std))
            self.p[k] = nn.Parameter(value)

    @property
    def deploy_count(self):
        return sum(self.p[k].numel() for k in public_shapes(self.cfg.name))

    def initial_state(self, batch_size, device):
        return zero_state(self.cfg.name, batch_size, device)

    def _summary(self, x, dv, entities, ev, coarse, current, diffs, p, lin):
        context = super()._summary(x, dv, entities, ev, coarse, current, diffs, p, lin)
        cards = lin(rms(x[:, 9:20]), 'memory/cards').flatten(1)
        board = lin(coarse, 'memory/board').flatten(1)
        return torch.cat((context, cards, board), 1)

    def _memory(self, context, x, fine, echo, state, reset, live, use, p, mm, lin, last):
        # Orientation is locked by canonical_history. These learned addresses
        # distinguish left and right after the first asymmetric observation/action.
        pos = torch.cat((p['memory/row'][:, None].expand(-1, 18, -1),
                         p['memory/col'][None].expand(32, -1, -1)), -1)
        hand = x[:, 9:16]
        sites = fine.flatten(1, 2)
        slot, tile = echo[:, :2].long().unbind(1)
        play = (slot >= 1) & (slot <= 4)
        tile = tile.masked_fill(~play, 0)
        # Skip preview row 13 when resolving abilities. WAIT has no card/site.
        token = (slot - 1 + (slot > 4).long()).clamp_min(0)
        card = _previous(hand, state['hand_keys'], token.view_as(use))
        cell = _previous(sites, state['site_keys'], tile.view_as(use))
        where = torch.cat((cell, pos.flatten(0, 1)[tile]), 1).masked_fill(~play[:, None], 0)
        selected = rms(card).masked_fill((slot == 0)[:, None], 0)
        a = torch.cat((selected, where, p['memory/slot'][slot]), 1)
        action = rms(F.silu(lin(a, 'memory/action'))).masked_fill(~use.reshape(-1, 1), 0)
        src = torch.cat((context, action), 1)
        gates = (mm(src, p['memory/x'], FP32) + p['memory/bias']).unflatten(0, reset.shape)
        h = state['h_inv'].detach()
        c = state['cell'].detach() if 'cell' in state else None
        history = []
        for i, gate in enumerate(gates.unbind(1)):
            clear, dead = reset[:, i, None], ~live[:, i, None]
            h = h.masked_fill(clear, 0)
            if c is None:
                h = _cell(gate, h, p, 'memory/', torch.matmul)
            else:
                write, keep, value, read = (gate + h @ p['memory/h']).chunk(4, -1)
                c = keep.sigmoid() * c.masked_fill(clear, 0) + write.sigmoid() * value.tanh()
                c = c.masked_fill(dead, 0)
                h = read.sigmoid() * c.tanh()
            h = h.masked_fill(dead, 0)
            history.append(h)
        history = torch.stack(history, 1).flatten(0, 1)
        new = dict(h_inv=h, hand_keys=last(hand), site_keys=last(sites).masked_fill(
            ~live[:, -1, None, None], 0))
        if c is not None:
            new['cell'] = c
        # The same positional basis is visible to the memory-conditioned
        # placement queries. Keep the unmodified board for the Dynamics target.
        return history, lin(history, 'memory/planner'), fine + .15 * pos, new
