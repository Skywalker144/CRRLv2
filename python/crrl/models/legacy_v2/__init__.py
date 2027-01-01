"""A1 research policies. Only lightweight recurrent updates scan time.

Legacy V2 keeps the strict V4 actor and removes just the three pointwise
grid MLPs. Adapted from ../recurrent_actor.py and ../spatial.py. For the
CR-Kata-v2 model components see THIRD_PARTY_NOTICES.md and LICENSE-MIT.upstream
(Copyright (c) 2026 chen-006).
"""

import torch
from torch.nn import functional as F

from .. import spatial
from .._parameters import ApexConfig
from ..apex_deploy import _pair
from ..primitives import BF16, COMPENSATED, attention, project, rms
from ..recurrent_actor import (
    WIDTH, RecurrentActor, _enemy_context, _invariant_gru, research_shapes,
)
from ..recurrent_state import G_CHANNELS, state_schema, zero_state

PROFILE = "legacy_v2"
_BASE = "rs_3m_gru"
_DILATIONS = (1, 2, 4)
_REMOVED = tuple(
    f"grid32/d{d}/{side}/pair" for d in _DILATIONS for side in ("up", "down")
)
_DTYPES = dict(g_init=torch.bool, echo=torch.int32, orientation=torch.int32)
STATE = {k: (shape, _DTYPES.get(k, torch.float32)) for k, shape in state_schema(_BASE).items()}


class _Config(ApexConfig):
    def __init__(self):
        # Resolve all dimensions with the original 3M preset, then give this
        # immutable configuration its own identity for manifests and caches.
        super().__init__(_BASE)
        object.__setattr__(self, "name", PROFILE)


def public_shapes():
    """Unexpanded FP32 archive layout, excluding all training-only heads."""
    return {k: shape for k, shape in research_shapes(_BASE).items() if k not in _REMOVED}


def _residuals(x, p, mode):
    """Native NHWC lattice. Directional channel halves exchange under reflection."""
    for dilation in _DILATIONS:
        h = rms(x).permute(0, 3, 1, 2)
        w = p[f"grid32/d{dilation}/conv"]
        if mode == BF16 and x.is_cuda:
            h, w = h.bfloat16(), w.bfloat16()
        h = F.conv2d(h, w, padding=dilation, dilation=dilation)
        x = x + 0.5 * F.silu(h.permute(0, 2, 3, 1).float())
    return rms(x)


def _blocks(grid, p, mode):
    # Keep spatial.blocks' cuDNN guard local. Both policies can be live at once.
    if grid.is_cuda and not torch.compiler.is_compiling() and not torch.are_deterministic_algorithms_enabled():
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            return _residuals(grid, p, mode)
    return _residuals(grid, p, mode)


class Actor(RecurrentActor):
    def __init__(self, *, seed=0, mode=BF16, wait_bias_init=0., enabled_aux=(), dynamics=False):
        # Consume the original RNG draws, including the six retired matrices,
        # so all shared parameters (even the GRU and auxiliaries) start equal.
        super().__init__(_BASE, seed=seed, mode=mode, wait_bias_init=wait_bias_init,
                         enabled_aux=enabled_aux)
        for key in _REMOVED:
            del self.p[key]
        self.cfg = _Config()
        if dynamics:
            from .forecast import Forecast
            # Adding this task must not advance the policy or rollout RNG.
            with torch.random.fork_rng(devices=[]):
                self.aux = torch.nn.ModuleDict({'dynamics': Forecast(WIDTH, self.cfg.d_plan)})

    def initial_state(self, batch_size, device):
        return zero_state(_BASE, batch_size, device)

    @property
    def deploy_count(self):
        return sum(self.p[key].numel() for key in public_shapes())

    def _native(self, u, state, reset, ties, delta, p, mode, enabled, projection, *, return_features=False):
        # RecurrentActor._native calls spatial.blocks directly. Keep its wiring
        # local until there is a shared dispatch point for the spatial kernel.
        b, k = reset.shape
        cfg = self.cfg

        def mm(x, w):
            return projection(x, w, mode)

        def lin(x, key):
            w = p[key]
            compensate = (mode == COMPENSATED and min(w.shape) >= 64
                          and key.startswith(("1_entity/", "3_plan/", "grid32/")))
            return projection(x, w, mode, compensate=compensate)

        x, dyn, live, now, aux, even, spell, mask, avail = self._decode_public(u, p)
        dv, ev = live[:, :16], live[:, 16:]
        dec = (lin(x[:, :16], "0_input/dec_in") + p["0_input/dec_slots"] + delta[0][:, None]) * dv[..., None]
        ent = lin(x[:, 16:], "0_input/ent_in") * ev[..., None]
        pb = lin(_pair(now), "1_entity/pair_w")
        pb = pb.view(len(x), 48, 48, cfg.ent_layers, cfg.ent_heads).permute(3, 0, 4, 1, 2)
        for i in range(cfg.ent_layers):
            key = f"1_entity/{i}/"
            qkv = lin(rms(ent, p[key + "n1"]), key + "qkv").chunk(3, -1)
            ent = ent + 0.5 * lin(attention(*qkv, ev, cfg.ent_heads, mode, pb[i]), key + "o")
            gate, up = lin(rms(ent, p[key + "n2"]), key + "gate_up").chunk(2, -1)
            ent = (ent + 0.5 * lin(F.silu(gate) * up, key + "down")) * ev[..., None]
        ent = rms(ent, p["1_entity/final_n"])

        weights = spatial.splat_weights(*now)
        sent = mm(weights, lin(ent, "grid32/send"))
        aw = spatial.splat_weights(*aux)
        sent = sent + mm(aw, lin(rms(dec[:, 9:15]), "grid32/aux"))
        terrain = project(self.terrain, p["grid32/geo"], mode)
        grid = sent.view(len(x), 32, 18, 1, -1) + torch.stack((terrain, terrain.flip(1)), 2)
        grid = grid.flatten(-2)
        base = lin(grid, "grid32/input/pair")
        fields, updates = spatial.differences(grid.unflatten(0, (b, k)), dv[:, 0].view(b, k),
                                              reset, state, ties)
        motion = fields.flatten(0, 1).unflatten(-1, (2, -1))[..., G_CHANNELS // 2:].flatten(-2)
        grid = _blocks(base + lin(motion, "grid32/motion/pair"), p, mode)

        left, right = grid.chunk(2, -1)
        read = mm(weights.transpose(1, 2), (0.5 * (left + right)).flatten(1, 2))
        ent = ent + lin(read, "grid32/read")
        gate, up = lin(rms(ent), "grid32/ent_up").chunk(2, -1)
        ent = rms(ent + 0.5 * lin(F.silu(gate) * up, "grid32/ent_down")) * ev[..., None]
        plan, updates["h_inv"] = _invariant_gru(_enemy_context(dec, ent, dyn, ev),
                                                reset, state["h_inv"], p, mm)
        dec = (dec + plan[:, None]) * dv[..., None]
        pooled = grid.view(len(x), 16, 2, 9, 2, WIDTH).mean((2, 4)).flatten(1, 2)
        a, b_side = pooled.view(len(x), 4, 4, 3, 3, WIDTH).mean((2, 4)).chunk(2, -1)
        coarse = lin(torch.cat((0.5 * (a + b_side), (a - b_side).abs()), -1).flatten(1, 2), "grid32/coarse")
        dec = self._planner(p, lin, mode, dec, ent, coarse, dv, ev)
        left, right = grid.chunk(2, -1)
        fine = rms(lin(0.5 * (left + right), "grid32/tile")) + delta[1]
        out = self._heads(p, lin, mm, dec, dyn, dv, even, spell, mask, avail, fine, enabled)
        if return_features:
            return out, dict(state, **updates), (grid, plan)
        return out, dict(state, **updates)
