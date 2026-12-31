"""Strict V4 actor with eight base identities and a one-frame entity snapshot.

Adapted from ../apex.py and ../recurrent_actor.py. CR-Kata-v2 (MIT),
copyright (c) 2026 chen-006. See THIRD_PARTY_NOTICES.md and LICENSE-MIT.upstream.
"""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ...env.schema import CONTRACT, WEIGHTS, Observation
from ...policy import legal_masks
from .._parameters import AUX_DIMS
from ..apex import ActorBackbone, ActorOutput
from ..apex_deploy import _geo, _pair, _xy, load_static_table
from ..primitives import BF16, COMPENSATED, FP32, attention, precision, project, rms
from ..recurrent_actor import _cell, _cpu_projection
from ..recurrent_state import MEMENTO_V2
from ..recurrent_symmetry import canonical_history, restore_history
from ..spatial import native_terrain, splat_weights
from ..symmetry import even_hands, sanitize_public_obs
from . import cards, decision, field
from .parameters import PROFILE, STATE, Config, initialize, public_shapes


class Actor(ActorBackbone):
    click_token = True
    visible_age = False
    history_width = 160
    memory_tasks = frozenset()

    def __init__(self, *, seed=0, mode=BF16, wait_bias_init=0., enabled_aux=(), dynamics=False):
        nn.Module.__init__(self)
        self.cfg, self.mode, self.observation = Config(), mode, Observation()
        self.enabled_aux = frozenset(enabled_aux)
        if self.enabled_aux - AUX_DIMS.keys():
            raise ValueError('Unknown auxiliary head')
        self.p = initialize(seed, self.enabled_aux, wait_bias_init,
                            memory_tasks=self.memory_tasks, history_width=self.history_width)
        if dynamics:
            from .forecast import Forecast
            # Keep policy initialization and the rollout random stream identical.
            with torch.random.fork_rng(devices=[]):
                self.aux = nn.ModuleDict({'dynamics': Forecast(self.history_width)})
        table = load_static_table(WEIGHTS / 'static_tab_v4.npy', CONTRACT['static_tab_sha256'])
        self.register_buffer('static', torch.from_numpy(table).clamp(-4, 4).bfloat16().float())
        terrain = native_terrain(torch.from_numpy(_geo()))[..., :12].reshape(576, 12)
        self.register_buffer('terrain', terrain.contiguous())
        self.register_buffer('roles', torch.tensor([0] + [1]*8 + [2]*4 + [3] + [4]*2 + [5]*4 + [6]))
        slots = torch.zeros(21, 4)
        for start, width in ((9, 4), (14, 2), (16, 4)):
            slots[start:start+width] = torch.eye(4)[:width]
        self.register_buffer('slots', slots)

    @property
    def deploy_count(self):
        return sum(self.p[k].numel() for k in public_shapes())

    @staticmethod
    def initial_state(batch_size, device):
        return {k: torch.zeros((batch_size, *shape), device=device, dtype=dtype)
                for k, (shape, dtype) in STATE.items()}

    @staticmethod
    def expand_weight(key, w):
        if key.endswith('/conv'):
            return torch.cat((w, w[:, :1]), 1).permute(3, 2, 0, 1)
        return w

    def _entities(self, inputs, now, valid, p, lin):
        e = lin(inputs, '0_input/ent_in').masked_fill(~valid[..., None], 0)
        bias = lin(_pair(now), '1_entity/pair_w').unflatten(-1, (2, 4)).permute(3, 0, 4, 1, 2)
        for i in range(2):
            k = f'1_entity/{i}/'
            qkv = lin(rms(e, p[k+'n1']), k+'qkv').chunk(3, -1)
            y = attention(*qkv, valid, 4, self.mode, bias[i])
            e = (e + .5 * lin(y, k+'o')).masked_fill(~valid[..., None], 0)
            gate, up = lin(rms(e, p[k+'n2']), k+'gate_up').chunk(2, -1)
            e = (e + .5 * lin(F.silu(gate) * up, k+'down')).masked_fill(~valid[..., None], 0)
        return rms(e, p['1_entity/final_n'])

    @staticmethod
    def _scan(context, h, reset, live, p, mm):
        # Match per-step CPU GEMM geometry before rounding the downstream planner input.
        gates = (mm(context, p['gru/inv/x'], FP32) + p['gru/inv/bias']).unflatten(0, reset.shape)
        history = []
        for i, x in enumerate(gates.unbind(1)):
            h = _cell(x, h.masked_fill(reset[:, i, None], 0), p, 'gru/inv/', torch.matmul)
            h = h.masked_fill(~live[:, i, None], 0)
            history.append(h)
        return torch.stack(history, 1).flatten(0, 1), h

    def _summary(self, x, dv, entities, ev, coarse, current, diffs, p, lin):
        count, groups = current[3:]
        pooled = (groups @ entities) * count.clamp_min(1).rsqrt()
        return torch.cat((rms(x[:, 0] + x[:, 20]), pooled.flatten(1), diffs[2]), -1)

    def _planner_inputs(self, x, dv, read):
        return (x + read[:, None]) * dv[..., None], dv

    def _memory(self, context, x, fine, echo, state, reset, live, use, p, mm, lin, last):
        history, h = self._scan(context, state['h_inv'].detach(), reset, live, p, mm)
        return history, lin(history, 'gru/planner'), fine, dict(h_inv=h)

    def _scene(self, u, f, x, dv, locations, state, use, p, lin, embedding, last):
        ev = ((u[:, 40:88] & 65536) != 0) & dv[:, :1]
        ids = (u[:, 40:88] & 65535).masked_fill(~ev, 0).long()
        now = _xy(u[:, 192:240], ev)
        inputs = torch.cat((f[:, 40:88], self.static[ids], embedding(ids)), -1)
        entities = self._entities(inputs, now, ev, p, lin)
        weights = splat_weights(*now)
        tag = field.tags(ids, f[:, 40:88], ev, now[1])
        values = lin(entities, 'grid32/send')
        current = field.measure(tag, weights, values, embedding)
        diffs = field.changes(state, current, use, embedding)
        fine, entities, coarse = field.spatial(
            x, entities, weights, locations, current, diffs, self.terrain, p, lin, self.mode)
        context = self._summary(x, dv, entities, ev, coarse, current, diffs, p, lin)
        previous = dict(hist_tag=last(tag), hist_xy=last(u[:, 192:240].masked_fill(~now[1], 0)),
                        hist_val=last(values[..., :8]))
        return x, dv, context, fine, (entities, coarse, ev), previous

    def _decision(self, x, dv, read, detail, p, lin):
        entities, coarse, ev = detail
        x, dv = self._planner_inputs(x, dv, read)
        return self._planner(p, lin, self.mode, x, entities, coarse, dv, ev)

    def _native(self, u, echo, state, reset, p, enabled, return_features):
        b, t = reset.shape
        mm = (partial(_cpu_projection, b) if t > 1 and u.device.type == 'cpu' else project)

        def lin(x, key):
            w = p[key]
            if key == '4_heads/query' and x.device.type == 'cpu' and (self.cfg.name in MEMENTO_V2 or self.visible_age):
                # Keep each seat's four queries in a separate matrix. Folding
                # batches into one GEMM gives the tail a different reduction.
                # Older policies retain their original CPU inference arithmetic.
                w = w.expand(len(x), -1, -1)
            compensate = (self.mode == COMPENSATED and min(w.shape) >= 64
                          and key.startswith(('1_entity/', '3_plan/', 'grid32/')))
            return mm(x, w, self.mode, compensate=compensate)

        def embedding(ids):
            table = p['0_input/ids']
            return F.embedding(ids, table) if self.fast_embedding and torch.is_grad_enabled() else table[ids]

        def last(x):
            return x.unflatten(0, (b, t))[:, -1].clone(memory_format=torch.contiguous_format)

        f = u[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64).float()
        live = ((u[:, 0] & 65536) != 0).view(b, t)
        use = live & ~reset & field.shift(state['ready'], live)
        hand = cards.pack_hand(u, f)
        prev = None
        if self.click_token:
            prev = field.shift(state['last_card'], hand.view(b, t, 4)).masked_fill(~use[..., None], 0)
            prev = prev.flatten(0, 1)
        avail, mask = legal_masks(u)
        even = even_hands(u)
        spell = ((u[:, 176:177] >> torch.arange(12, 16, device=u.device)) & 1).bool()
        buffers = p['0_input/role'][self.roles], self.slots, self.static
        x, dv, locations = cards.semantic(u, f, hand, prev, echo if self.click_token else None, even, spell,
                                          buffers, lin, embedding)
        x, dv, context, fine, detail, previous = self._scene(
            u, f, x, dv, locations, state, use, p, lin, embedding, last)
        history, read, placement, new = self._memory(
            context, x, fine, echo, state, reset, live, use, p, mm, lin, last)
        dec = self._decision(x, dv, read, detail, p, lin)
        g = dec[:, 0]
        tiles, hand_rows = decision.placement(placement, g, dec[:, 9:13], even, mask, spell, p, lin)
        actions = decision.actions(g, hand_rows, dec[:, 14:16], f, dv[:, 9:13], avail, p, lin)
        aux = {}
        memory = rms(history) if self.memory_tasks and enabled else None
        for name in enabled:
            logits = lin(memory if name in self.memory_tasks else g, 'aux/' + name)
            aux[name + '_logits'] = logits.unflatten(-1, (124, 5)) if name == 'opp_cycle' else logits
        out = ActorOutput(actions.masked_fill(~dv[:, :1], 0),
                          tiles.masked_fill(~dv[:, :1, None], 0), **aux)
        new.update(previous)
        if self.click_token:
            new['last_card'] = last(hand)
        new['ready'] = live[:, -1].clone()
        return out, new, (fine, history, g, dec[:, 9:16]) if return_features else None

    def forward(self, obs, state, prev_actions, reset_mask, enabled_aux=(), *, return_features=False):
        if obs.ndim != 3 or obs.shape[-1] != 3712 or obs.dtype not in (torch.int32, torch.uint32):
            raise ValueError('Expected [batch,time,3712] strict V4 player observations')
        if not obs.size(1) or reset_mask.shape != obs.shape[:2] or prev_actions.shape != (*reset_mask.shape, 7):
            raise ValueError('Invalid recurrent sequence axes')
        if not self.enabled_aux.issuperset(enabled_aux):
            raise ValueError(f'Requested disabled {self.cfg.name} auxiliary head')
        echo = prev_actions.masked_fill(reset_mask[..., None], 0)
        raw = obs.flatten(0, 1).view(torch.int32)
        torch._assert_async((raw[:, 187] != 0x424F4101).all(), 'Unexpected Board packet for V4')
        u = sanitize_public_obs(raw, visible_age=self.visible_age)
        u, aligned, direction = canonical_history(u, echo, reset_mask, state['orientation'])
        with precision(self.mode):
            p = getattr(self, '_rollout_weights', None)
            if p is None:
                p = {k: self.expand_weight(k, w) for k, w in self.p.items()}
            out, new, features = self._native(u, aligned.flatten(0, 1), state, reset_mask,
                                              p, enabled_aux, return_features)
        new.update(orientation=direction[:, -1].clone(), echo=echo[:, -1].clone())
        out = restore_history(out, u, direction).reshape(*reset_mask.shape)
        if return_features:
            return out, new, (*features, direction.flatten())
        return out, new
