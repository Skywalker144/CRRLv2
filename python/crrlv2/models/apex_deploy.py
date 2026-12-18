"""PyTorch + NumPy inference for CR-Kata-v2 Apex-18M (cr_clean_7way_v1, Schema 4.2).

Adapted under MIT from chen-006, see THIRD_PARTY_NOTICES.md.
Implements exact Z2-equivariant Entity-Grid-Planner + 7-way joint action / conditional 32x18 tile
actor, WAIT-preserving evaluation temperature scaling, and SHA-256 integrity checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from ..env.schema import ACTOR, CONTRACT, SCHEMA_MAJOR, SCHEMA_MINOR, STRIDE_U32, WEIGHTS, verify_files

ACTOR_FORMAT = "cr_clean_7way_v1"
VALID_BIT = 1 << 16
EVEN_OK = (np.arange(576) % 18 != 0) & (np.arange(576) >= 18)

STANDARD = (1.0, 0.5, 0.5)  # (T_wait_unused_1.0, T_opt, T_tile)
SHARP = (1.0, 0.25, 0.25)
GREEDY = (1.0, 0., 0.)
PRESETS = dict(standard=STANDARD, sharp=SHARP, greedy=GREEDY)


def temperatures(value):
    if isinstance(value, str):
        value = PRESETS.get(value.lower(), value.split(','))
    values = tuple(map(float, value))
    if (len(values) != 3 or values[0] != 1 or not np.isfinite(values).all()
            or (values != GREEDY and min(values) <= 0)):
        raise ValueError('Use STANDARD, SHARP, GREEDY or 1,option_temperature,tile_temperature')
    return values


_U64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class ModelConfig:
    name: str = "apex_18m_7way"
    ent_layers: int = 3
    ent_heads: int = 4
    grid_c: int = 256
    grid_blocks_per_ex: int = 1
    d_plan: int = 512
    plan_layers: int = 2
    plan_heads: int = 4
    c_tile: int = 32
    cap_act: float = 8.0
    cap_tile: float = 10.0


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + _GOLDEN) & _U64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64
    return state, (z ^ (z >> 31)) & _U64


def init_seat_rng(match_seed: int, side: int) -> int:
    """Initialize once per physical seat. Carry sample_action's final return value forward."""
    if side not in (0, 1) or not isinstance(match_seed, (int, np.integer)):
        raise ValueError("Expected physical side 0/1 and integer seed")
    return _splitmix64((int(match_seed) & _U64) ^ (int(side) * 0xD1B54A32D192ED03))[1]


def _geo() -> np.ndarray:
    row, col = np.mgrid[:32, :18].astype(np.float32)
    x, y = col - 8.5, (row + 0.5) / 32.0
    a = abs(x) / 9.0
    river, bridge = (row == 15) | (row == 16), (col == 3) | (col == 14)

    def dist(dx, target):
        return np.sqrt((dx / 32.0) ** 2 + ((row + 0.5 - target) / 32.0) ** 2)

    geo = np.stack((
        y, 1.0 - y, a, a * a,
        dist(abs(x) - 5.5, 6.5), dist(abs(x) - 5.5, 25.5),
        dist(x, 3.0), dist(x, 29.0),
        river & ~bridge, river & bridge, row < 15, row > 16,
    ), axis=-1)
    return geo.reshape(16, 2, 9, 2, 12).transpose(0, 2, 3, 1, 4).reshape(1, 144, 48)


def _rms(x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-5)
    return y if scale is None else y * scale


def _pool(x: torch.Tensor) -> torch.Tensor:
    h = (x[:, :, :-1] + x[:, :, 1:]) * 0.5
    return F.pad(torch.cat((h[:, :1], (h[:, :-1] + h[:, 1:]) * 0.5), 1), (0, 0, 1, 0))


def _smooth_tanh(u: torch.Tensor) -> torch.Tensor:
    e = torch.exp(-2.0 * u.abs().clamp_max(10.0))
    mag = (1.0 - e) / (1.0 + e)
    return torch.where(u < 0.0, -mag, mag)


def _sym_sum_576(x: torch.Tensor) -> torch.Tensor:
    v = x.unflatten(-1, (32, 18))
    return ((v.sum(-1) + v.flip(-1).sum(-1)) * 0.5).sum(-1)


def _cap(x: torch.Tensor, mask: torch.Tensor, cap: float) -> torch.Tensor:
    n = mask.sum(-1, keepdim=True).clamp_min(1)
    x = x.masked_fill(~mask, 0.0)
    if x.size(-1) == 576:
        v = x.unflatten(-1, (32, 18))
        mean = ((v.sum(-1) + v.flip(-1).sum(-1)) * 0.5).sum(-1, keepdim=True) / n
    else:
        mean = x.sum(-1, keepdim=True) / n
    u = (x - mean).masked_fill(~mask, 0.0) / cap
    dummy = ~mask.any(-1, keepdim=True) & (torch.arange(x.size(-1), device=x.device) == 0)
    return (cap * _smooth_tanh(u)).masked_fill(~(mask | dummy), -1.0e9)


def _xy(w: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = w & 65535, (w >> 16) & 65535
    ok = valid & (x <= 18000) & (y <= 32000)
    pos = torch.stack((x - 9000, y), -1).float() * 0.001
    return pos.masked_fill(~ok[..., None], -99.0), ok


def _pair(now, future, edge) -> torch.Tensor:
    p, ok = now
    f, ok20 = future
    p = p.masked_fill(~ok[..., None], 0.0)
    f = f.masked_fill(~ok20[..., None], 0.0)
    m = ok[:, :, None] & ok[:, None]
    m20 = m & ok20[:, :, None] & ok20[:, None]
    diff = (p[:, :, None] - p[:, None]) / 32.0
    d2 = diff.square().sum(-1)
    f2 = ((f[:, :, None] - f[:, None]) / 32.0).square().sum(-1)
    d, df = (d2 + 1.0e-6).sqrt(), (f2 + 1.0e-6).sqrt()
    lane = torch.tanh((4.0 / 81.0) * p[:, :, None, 0] * p[:, None, :, 0])
    tgt = (edge[..., None] == torch.arange(p.size(1), device=p.device)) & m
    mm = (p * 1000.0).round().int()
    close = (mm[:, :, None] - mm[:, None]).square().sum(-1) < 16000000
    return torch.stack((
        d * m, df * m20, (d - df) * m20, diff[..., 0].abs() * m, diff[..., 1] * m,
        lane * m, -(16.0 * d2).clamp_max(4.0) * m, -(16.0 * f2).clamp_max(4.0) * m20,
        tgt, tgt.transpose(1, 2), close & m, m,
    ), -1)


def _attention(q, k, v, valid, heads, bias=None) -> torch.Tensor:
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    q, k, v = map(split, (q, k, v))
    logits = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    if bias is not None:
        logits = logits + bias
    a = logits.masked_fill(~valid[:, None, None], -1.0e9).softmax(-1)
    return (a @ v).transpose(1, 2).flatten(2)


def apply_eval_temp_7way(act_logits: np.ndarray | torch.Tensor, legal: np.ndarray, temp_opt: float) -> torch.Tensor:
    """Sharpen conditional option logits by temp_opt while preserving P(WAIT) strictly at T=1."""
    z = (act_logits.to(dtype=torch.float32, device="cpu").clone()
         if isinstance(act_logits, torch.Tensor)
         else torch.tensor(np.array(act_logits, dtype=np.float32, copy=True), device="cpu"))
    if temp_opt == 1.0 or not bool(np.any(legal)):
        return z
    mask = torch.as_tensor(legal, dtype=torch.bool, device="cpu")
    opt_z = z[1:].masked_fill(~mask, -1.0e9)
    lse_1 = torch.logsumexp(opt_z, dim=-1)
    opt_s = (opt_z / float(temp_opt)).masked_fill(~mask, -1.0e9)
    lse_s = torch.logsumexp(opt_s, dim=-1)
    shifted = torch.where(mask, opt_s - lse_s + lse_1, torch.tensor(-1.0e9))
    return torch.cat((z[:1], shifted), dim=0)


def extract_legal_masks(packed_u32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (legal_opt[6], tile_mask[4, 576]) from a single Schema 4.2 uint32[3712] packet."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    if w.shape != (STRIDE_U32,):
        raise ValueError(f"Expected uint32[{STRIDE_U32}], got {w.shape}")
    flags = int(w[176])
    legal = np.array([bool(flags & (1 << i)) for i in range(6)], dtype=bool)
    even = np.array([bool(flags & (1 << (8 + i))) for i in range(4)], dtype=bool)
    valid_hand = (w[1:5] & VALID_BIT) != 0
    cells = np.unpackbits(w[104:176].view(np.uint8), bitorder="little").reshape(4, 576).astype(bool)
    tiles = cells & (legal[:4] & valid_hand)[:, None] & (~even[:, None] | EVEN_OK[None, :])
    return legal, tiles


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_static_table(path: str | Path, expected_sha256: str | None = None) -> np.ndarray:
    p = Path(path)
    arr = np.load(p)
    if arr.shape != (2048, 64) or arr.dtype != np.float32:
        raise ValueError(f"Expected float32[2048,64] static table, got {arr.dtype}{arr.shape}")
    if expected_sha256 is not None:
        digest = hashlib.sha256(np.ascontiguousarray(arr, dtype="<f4").tobytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"static_tab SHA-256 mismatch: {digest} != {expected_sha256}")
    return arr


class Apex18MActor:
    """PyTorch inference actor for CR-Kata-v2 Apex-18M (CPU or CUDA)."""

    @torch.inference_mode()
    def __init__(
        self,
        npz_path: str | Path = ACTOR,
        static_tab: str | Path | np.ndarray | None = None,
        *,
        device: str | torch.device | None = None,
        compensated_bf16: bool | None = None,
    ):
        npz = Path(npz_path)
        manifest_path = npz.with_suffix(".json")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing companion manifest {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != ACTOR_FORMAT:
            raise ValueError(f"Unsupported format {self.manifest.get('format')!r}, expected {ACTOR_FORMAT!r}")
        if (self.manifest.get("schema_major"), self.manifest.get("schema_minor")) != (SCHEMA_MAJOR, SCHEMA_MINOR):
            raise ValueError("Unsupported Schema version")
        verify_files(npz)
        for key, expected in CONTRACT.items():
            if self.manifest.get(key) != expected:
                raise ValueError(f'Incompatible {key}')
        self.card_desc = np.load(WEIGHTS / "card_desc_v4.npy", allow_pickle=False)
        if (self.card_desc.shape != (516, 24) or self.card_desc.dtype != np.float32 or
                hashlib.sha256(self.card_desc).hexdigest() != CONTRACT['card_desc_sha256']):
            raise ValueError('Invalid card descriptor')
        if npz.resolve() != ACTOR and sha256_file(npz) != self.manifest["npz_sha256"]:
            raise ValueError("actor .npz SHA-256 mismatch against manifest")

        profile = self.manifest["profile"]
        ent_layers = 4 if profile == "apex_20m_7way" else 3
        self.cfg = ModelConfig(
            name=profile,
            ent_layers=ent_layers,
            cap_tile=float(self.manifest.get("cap_tile", 10.0)),
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if compensated_bf16 is None:
            compensated_bf16 = self.device.type == "cuda"
        self.bf16 = bool(compensated_bf16) and self.device.type == "cuda"

        from .export import load_actor
        from ..env.engine import Engine
        with Engine() as tables:
            raw_params, embedded_tab, checked = load_actor(
                npz, tables, expected_sha256=self.manifest["npz_sha256"])
        if checked != self.manifest or hashlib.sha256(embedded_tab).hexdigest() != CONTRACT['static_tab_sha256']:
            raise ValueError('Invalid embedded table or changed manifest')
        if static_tab is None:
            st = load_static_table(WEIGHTS / "static_tab_v4.npy")
        elif isinstance(static_tab, np.ndarray):
            st = np.ascontiguousarray(static_tab, dtype="<f4")
        else:
            st = load_static_table(static_tab, expected_sha256=None)

        st_digest = hashlib.sha256(memoryview(np.ascontiguousarray(st, dtype="<f4")).cast("B")).hexdigest()
        if st_digest != self.manifest["static_tab_sha256"]:
            raise ValueError(f"static_tab_sha256 mismatch: {st_digest} != {self.manifest['static_tab_sha256']}")
        self.p: dict[str, torch.Tensor] = {}
        self.low: dict[str, torch.Tensor] = {}
        for name, arr in raw_params.items():
            w = torch.tensor(arr, device=self.device, dtype=torch.float32)
            if name.endswith("_half") and name.startswith("2_grid/"):
                if w.ndim == 1:
                    w = w.repeat(2)
                elif w.ndim == 4:
                    w = torch.cat((w, w.roll(w.size(2) // 2, 2).flip(1)), 3).permute(3, 2, 0, 1)
                elif "_lb_" not in name:
                    w = torch.cat((w, w.roll(w.size(0) // 2, 0)), 1)
            elif name == "4_heads/fine_sym_dw":
                w = torch.cat((w, w[:, :1]), 1).permute(3, 2, 0, 1)
            if self.bf16 and w.ndim == 2 and min(w.shape) >= 64 and name.startswith(("1_entity/", "2_grid/", "3_plan/")):
                high = w.bfloat16()
                self.low[name] = (w - high.float()).bfloat16()
                w = high
            self.p[name] = w

        self.static = torch.tensor(np.clip(st, -4.0, 4.0), device=self.device, dtype=torch.bfloat16).float()
        self.geo = torch.tensor(_geo(), device=self.device, dtype=torch.float32)
        self.xc = torch.arange(18, device=self.device, dtype=torch.float32) - 8.5
        self.yc = torch.arange(16, device=self.device, dtype=torch.float32) * 2.0 + 1.0
        self.even_ok = torch.tensor(EVEN_OK, device=self.device, dtype=torch.bool)

    def _lin(self, x: torch.Tensor, key: str) -> torch.Tensor:
        w = self.p[key]
        if w.dtype == torch.bfloat16:
            shape = x.shape[:-1]
            x2 = x.flatten(0, -2)
            high = x2.bfloat16()
            low = (x2 - high.float()).bfloat16()
            y = torch.mm(high, w, out_dtype=torch.float32)
            y.add_(torch.mm(low, w, out_dtype=torch.float32))
            y.add_(torch.mm(high, self.low[key], out_dtype=torch.float32))
            return y.view(*shape, -1)
        return x @ w

    def _decode(self, packed_i32: torch.Tensor, oracle_i32: torch.Tensor):
        u = packed_i32
        h = u[:, :88]
        ids, valid = (h & 65535).long(), (h & 65536) != 0
        dyn = u[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64).float()
        loc = torch.arange(88, device=h.device)
        idx = torch.where((loc >= 1) & (loc <= 4) & (ids == 124), 229 + (dyn[..., 16] > 0).long(), ids)
        x = torch.cat((dyn, self.static[idx], self.p["0_input/ids"][ids]), -1)
        now = _xy(u[:, 192:240], valid[:, 40:])
        future = _xy(u[:, 240:288], valid[:, 40:] & (dyn[:, 40:, 41] != 0))
        edge = ((h[:, 40:] >> 24) & 255) - 1
        aux = _xy(u[:, 336:366], torch.cat((valid[:, 9:23], valid[:, 24:40]), 1))
        bits = ((u[:, 176:177] >> torch.arange(16, device=h.device)) & 1).bool()
        even, spell = bits[:, 8:12], bits[:, 12:16]
        cells = ((u[:, 104:176, None] >> torch.arange(32, device=h.device)) & 1).bool().reshape(-1, 4, 576)
        mask = cells & (bits[:, :4] & valid[:, 1:5])[..., None] & (~even[..., None] | self.even_ok)
        avail = torch.cat((mask.any(-1), bits[:, 4:6]), -1)
        cf = oracle_i32.view(torch.int8).reshape(-1, 4, 576, 16).float() / 32.0
        return x, dyn, valid, now, future, edge, aux, even, spell, mask, avail, cf * mask[..., None]

    def _splat(self, xy: torch.Tensor, ok: torch.Tensor):
        x, y = xy.unbind(-1)
        on = ok & (x.abs() <= 9.01) & (y >= -0.01) & (y <= 32.01)
        wx = F.relu(1.0 - (x[..., None] - self.xc).abs() / 1.5)
        wy = F.relu(1.0 - (y[..., None] - self.yc).abs() / 2.0)
        w = wy[..., None] * wx[:, :, None] * on[..., None, None]
        w = w / w.sum((2, 3), keepdim=True).clamp_min(1.0e-4)
        return w.reshape(len(x), -1, 144, 2).transpose(1, 2).unbind(-1)

    def _grid(self, b: torch.Tensor, ex: int) -> torch.Tensor:
        p, lin = self.p, self._lin
        k = f"2_grid/ex{ex}"
        for block in range(self.cfg.grid_blocks_per_ex):
            t = k + f"_b{block}/"
            h = _rms(b, p[t + "n1_half"]).permute(0, 3, 1, 2)
            d = 1 + ex
            b = b + 0.5 * F.silu(F.conv2d(h, p[t + "conv_half"], padding=d, dilation=d).permute(0, 2, 3, 1))
            h = _rms(b, p[t + "n2_half"])
            b = b + 0.5 * lin(F.silu(lin(h, t + "gate_half")) * lin(h, t + "up_half"), t + "down_half")
        k += "_lb_"

        def project(x, name):
            both = torch.stack((x, x.roll(x.size(-1) // 2, -1)), -2)
            return lin(both, k + name + "_half").flatten(-2)

        left, right = b.chunk(2, -1)
        m2 = 0.5 * (left.square().mean(-1, keepdim=True) + right.square().mean(-1, keepdim=True))
        h = b * torch.rsqrt(m2 + 1.0e-5) * p[k + "n_half"]
        bands = h.unflatten(1, (4, 4)).mean(2)
        flip = bands.flip(2).roll(bands.size(-1) // 2, -1)

        def mix(x, key):
            return (x[:, :, None] * p[k + key][None, :, :, None, None]).sum(1)

        both = mix(project(bands, "own"), "v4_same") + mix(project(flip, "opp"), "v4_opp")
        row = (0.5 * (h + h.flip(2))).mean(2, keepdim=True)
        return b + 0.30 * (both.repeat_interleave(4, 1) + project(row, "row"))

    @torch.inference_mode()
    def forward_batch(self, packed_u32: np.ndarray, oracle_u32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run unscaled T=1 FP32 forward pass.

        Args:
            packed_u32: uint32[B, 3712] public Schema 4.2 observation packets.
            oracle_u32: uint32[B, 4, 576, 4] public EffectOracle packets.
        Returns:
            act_logits: float32[B, 7] over [WAIT, card0..3, ability0..1].
            tile_logits: float32[B, 4, 576] over 32x18 tiles for each hand slot.
        """
        u_np = np.ascontiguousarray(packed_u32, dtype=np.uint32)
        o_np = np.ascontiguousarray(oracle_u32, dtype=np.uint32)
        if u_np.ndim == 1:
            u_np = u_np[None]
            o_np = o_np[None]
        u_t = torch.from_numpy(u_np.view(np.int32)).to(self.device)
        o_t = torch.from_numpy(o_np.reshape(len(u_np), -1).view(np.int32)).to(self.device)

        p, cfg, lin = self.p, self.cfg, self._lin
        x, dyn, live, now, future, edge, aux, even, spell, mask, avail, cf = self._decode(u_t, o_t)
        B, C = len(x), cfg.grid_c
        dv, rv, ev = live[:, :24], live[:, 24:40], live[:, 40:]
        dec = (lin(x[:, :24], "0_input/dec_in") + p["0_input/dec_slots"]) * dv[..., None]
        rec = lin(x[:, 24:40], "0_input/rec_in") * rv[..., None]
        ent = lin(x[:, 40:], "0_input/ent_in") * ev[..., None]
        board = lin(self.geo, "2_grid/geo_in_half")
        w0, w20, wa = self._splat(*now), self._splat(*future), self._splat(*aux)
        aps = lin(_rms(dec[:, 9:15]), "2_grid/aux_dec_send")
        rs = lin(_rms(rec), "2_grid/aux_rec_send")
        board = board + 0.5 * torch.cat([w[:, :, :6] @ aps + w[:, :, 14:] @ rs for w in wa], -1)
        pb = lin(_pair(now, future, edge), "1_entity/pair_w")
        pb = pb.view(B, 48, 48, cfg.ent_layers, cfg.ent_heads).permute(3, 0, 4, 1, 2)

        def read(weights, normalized):
            l, r = normalized.chunk(2, -1)
            return weights[0].transpose(1, 2) @ l + weights[1].transpose(1, 2) @ r

        norm = board
        for i in range(cfg.ent_layers):
            k = f"1_entity/{i}/"
            qkv = lin(_rms(ent, p[k + "n1"]), k + "qkv").chunk(3, -1)
            ent = ent + 0.5 * lin(_attention(*qkv, ev, cfg.ent_heads, pb[i]), k + "o")
            gate, up = lin(_rms(ent, p[k + "n2"]), k + "gate_up").chunk(2, -1)
            ent = (ent + 0.5 * lin(F.silu(gate) * up, k + "down")) * ev[..., None]
            if i in ((0, 2) if cfg.ent_layers == 3 else (1, 3)):
                ex = i // 2
                key = f"2_grid/ex{ex}_"
                er = _rms(ent)
                s0, s20 = lin(er, key + "send"), lin(er, key + "send20")
                board = board + 0.5 * torch.cat([a @ s0 + b @ s20 for a, b in zip(w0, w20)], -1)
                board = self._grid(board.reshape(B, 16, 9, C), ex).reshape(B, 144, C)
                norm = _rms(board, p["2_grid/final_n_half"])
                ent = (ent + 0.5 * lin(read(w0, norm), key + "get")) * ev[..., None]

        ent = _rms(ent, p["1_entity/final_n"])
        ar = read(wa, norm)
        dec = (dec + 0.5 * F.pad(lin(ar[:, :14], "2_grid/aux_dec_get"), (0, 0, 9, 1))) * dv[..., None]
        rec = (rec + 0.5 * lin(ar[:, 14:], "2_grid/aux_rec_get")) * rv[..., None]
        l, r = norm.reshape(B, 4, 4, 3, 3, 2, C // 2).mean((2, 4)).unbind(3)
        coarse = lin(torch.cat((0.5 * (l + r), (l - r).abs()), -1).reshape(B, 12, C), "2_grid/coarse_proj")
        kv = lin(torch.cat((ent, coarse, rec), 1), "3_plan/mem_kv").chunk(2, -1)
        valid = torch.cat((ev, torch.ones_like(ev[:, :12]), rv), 1)
        for i in range(cfg.plan_layers):
            k = f"3_plan/{i}/"
            qkv = lin(_rms(dec, p[k + "n1"]), k + "sqkv").chunk(3, -1)
            dec = dec + 0.5 * lin(_attention(*qkv, dv, cfg.plan_heads), k + "so")
            q = lin(_rms(dec, p[k + "n2"]), k + "cq")
            dec = dec + 0.5 * lin(_attention(q, *kv, valid, cfg.plan_heads), k + "co")
            gate, up = lin(_rms(dec, p[k + "n3"]), k + "gate_up").chunk(2, -1)
            dec = (dec + 0.5 * lin(F.silu(gate) * up, k + "down")) * dv[..., None]
        dec = _rms(dec, p["3_plan/final_n"])

        # 7-way action + conditional 32x18 tile heads
        ct = cfg.c_tile
        fine = lin(norm, "2_grid/up_half").reshape(B, 16, 9, 2, 2, ct)
        fine = fine.permute(0, 1, 4, 2, 3, 5).reshape(B, 32, 18, ct)
        dw = F.conv2d(fine.permute(0, 3, 1, 2), p["4_heads/fine_sym_dw"], padding=1, groups=ct)
        fine = _rms(fine + 0.5 * F.silu(dw.permute(0, 2, 3, 1)))
        f4 = torch.where(even[..., None, None, None], _pool(fine)[:, None], fine[:, None]).flatten(2, 3)
        family = torch.cat((cf * (~spell[..., None, None]), cf * spell[..., None, None]), -1)
        proj = family @ p["4_heads/cf_proj"].reshape(-1, ct)
        a, b, q = lin(dec[:, 1:5], "4_heads/tile_film").chunk(3, -1)
        a = 0.5 * _smooth_tanh(a)
        u = _rms(F.silu(f4 * (1.0 + a[:, :, None]) + b[:, :, None] + proj))
        local = q @ p["4_heads/tile_local"].T
        local = local * torch.rsqrt(local.square().mean(-1, keepdim=True) + 1.0)
        home = p["4_heads/home_half"]
        home = torch.cat((home, home.flip(1)), 1)[None, ..., None]
        home = torch.where(even[..., None], _pool(home).reshape(1, 1, 576), home.reshape(1, 1, 576))
        phys = (family @ p["4_heads/alpha_phys"].reshape(-1, 1)).squeeze(-1)
        tile_raw = (u @ local[..., None]).squeeze(-1) * (ct ** -0.5) + home + phys
        tile = _cap(tile_raw, mask, cfg.cap_tile)

        weights = (tile.softmax(-1) * mask)[:, :, None]
        ue, ce = (weights @ u.tanh()).squeeze(2), (weights @ cf).squeeze(2)
        cm = cf.masked_fill(~mask[..., None], -1.0e4).amax(2).masked_fill(~avail[:, :4, None], 0.0)
        stats = torch.cat((ce, cm), -1)
        stats = torch.cat((stats * (~spell[..., None]), stats * spell[..., None]), -1)

        has = mask.any(-1)
        n = _sym_sum_576(mask.float()).clamp_min(1.0)
        t_max = torch.where(has, tile_raw.masked_fill(~mask, -1.0e9).amax(-1), 0.0)
        shifted = (tile_raw - t_max[..., None]).masked_fill(~mask, -1.0e9)
        lse = torch.where(has, t_max + torch.log(_sym_sum_576(torch.where(mask, shifted.exp(), 0.0)).clamp_min(1.0e-8)), 0.0)
        t_lse_excess = torch.where(has, lse - n.log(), 0.0)
        t_mean = torch.where(has, _sym_sum_576(torch.where(mask, tile_raw, 0.0)) / n, 0.0)
        l_max = torch.where(has, tile.masked_fill(~mask, -1.0e9).amax(-1), 0.0)
        l_exp = torch.where(mask, (tile - l_max[..., None]).exp(), 0.0)
        l_sum = _sym_sum_576(l_exp).clamp_min(1.0e-8)
        pp = l_exp / l_sum[..., None]
        lp = torch.where(mask, (tile - l_max[..., None]) - l_sum.log()[..., None], 0.0)
        ent_t = -_sym_sum_576(torch.where(mask, pp * lp, 0.0))
        t_ent = torch.where(n > 1.5, ent_t / n.clamp_min(2.0).log(), 0.0)
        tval = torch.stack((
            (t_max / 8.0).clamp(-2.0, 2.0), (t_lse_excess / 8.0).clamp(-2.0, 2.0),
            (t_mean / 8.0).clamp(-2.0, 2.0), t_ent.clamp(0.0, 1.0),
        ), -1)
        tval_gated = torch.cat((tval * (~spell[..., None]), tval * spell[..., None]), -1)

        cards = (
            dec[:, 1:5]
            + lin(ue, "4_heads/opt_u_proj")
            + stats @ p["4_heads/opt_cf_proj"].reshape(-1, cfg.d_plan)
            + tval_gated @ p["4_heads/opt_tval_proj"].reshape(-1, cfg.d_plan)
        )
        c_all = torch.cat((cards, dec[:, 9:11]), 1)

        can_act = avail.any(1)
        c_mean = (c_all * avail[..., None]).sum(1) / avail.sum(1, keepdim=True).float().clamp_min(1.0)
        c_max = torch.where(can_act[:, None], c_all.masked_fill(~avail[..., None], -1.0e4).amax(1), 0.0)

        g, h, hv = dyn[:, 0], dyn[:, 1:5], dv[:, 1:5]
        c_avail = avail[:, :4]
        free_elx = g[:, 5]
        hc = h[:, :, 0]
        min_avail = torch.where(c_avail.any(-1), torch.where(c_avail, hc, 1.0).amin(-1), 0.0)
        max_hand = torch.where(hv.any(-1), torch.where(hv, hc, 0.0).amax(-1), 0.0)
        unaff = hv & (h[:, :, 4] > 0.0)
        has_unaff = unaff.any(-1).float()
        min_def = torch.where(unaff.any(-1), torch.where(unaff, h[:, :, 4], 1.0).amin(-1), 0.0)
        log_n = avail.sum(-1).float().clamp_min(1.0).log() / float(np.log(6.0))
        econ = torch.stack((
            g[:, 4], free_elx, g[:, 6], g[:, 1], g[:, 2], g[:, 3],
            g[:, 8], g[:, 11], g[:, 60], g[:, 61], g[:, 62], g[:, 63],
            free_elx * free_elx,
            F.relu(free_elx - 0.85) / 0.15,
            F.relu(free_elx - 0.95) / 0.05,
            min_avail, max_hand, has_unaff, min_def, log_n,
        ), -1)
        wait_in = torch.cat((dec[:, 0], c_mean, c_max), -1)
        wait_h = F.silu(lin(wait_in, "4_heads/wait_w1") + lin(econ, "4_heads/econ_proj"))
        wait_tok = _rms(dec[:, 0] + 0.5 * lin(wait_h, "4_heads/wait_w2"))

        tok7 = torch.cat((wait_tok[:, None], c_all), 1)
        mask7 = torch.cat((torch.ones_like(avail[:, :1]), avail), 1)
        mean7 = (tok7 * mask7[..., None]).sum(1, keepdim=True) / mask7.sum(1, keepdim=True)[..., None].float()
        h7 = _rms(tok7 + F.silu(lin(torch.cat((tok7, tok7 - mean7), -1), "4_heads/act_compare")))
        act_raw = lin(h7, "4_heads/act_out").squeeze(-1)
        act_raw = torch.cat((act_raw[:, :1] + p["4_heads/wait_bias"][0], act_raw[:, 1:]), 1)
        act = _cap(act_raw, mask7, cfg.cap_act)
        return act.cpu().numpy(), tile.cpu().numpy()

    def sample_action(
        self,
        packed_u32_single: np.ndarray,
        oracle_u32_single: np.ndarray,
        *,
        temps: Sequence[float] = STANDARD,
        rng_state: int = 0,
    ) -> tuple[int, int, int]:
        """Sample (slot in 0..6, tile in 0..575, next_rng_state) for a single observation.

        slot == 0: WAIT
        slot in 1..4: play hand card (slot - 1) at (x = tile % 18, y = tile // 18)
        slot in 5..6: activate champion ability (slot - 5)
        """
        act, tile = self.forward_batch(packed_u32_single[None], oracle_u32_single[None])
        return sample_logits(packed_u32_single, act[0], tile[0], temps, rng_state)


def sample_logits(packet, act, tiles_logits, temps, rng_state):
    temps = temperatures(temps)
    legal, tiles = extract_legal_masks(packet)
    next_state, draw_seed = _splitmix64(int(rng_state) & _U64)
    if temps == GREEDY:
        # Retain the learned WAIT probability. Only conditional choices are greedy.
        if not legal.any() or draw_seed / 2**64 < float(torch.from_numpy(act).softmax(0)[0]):
            return 0, 0, next_state
        i = int(np.where(legal, act[1:], -np.inf).argmax())
        tid = int(np.where(tiles[i], tiles_logits[i], -np.inf).argmax()) if i < 4 else 0
        return i + 1, tid, next_state
    gen = torch.Generator(device="cpu").manual_seed(draw_seed)
    act_t = apply_eval_temp_7way(act, legal, float(temps[1]))
    mask7 = torch.tensor([True, *legal.tolist()], dtype=torch.bool)
    act_t = act_t.masked_fill(~mask7, -torch.inf)
    slot = int(torch.multinomial(torch.softmax(act_t, dim=-1), 1, generator=gen).item())
    if 1 <= slot <= 4:
        opt = slot - 1
        tz = torch.tensor(tiles_logits[opt], dtype=torch.float32)
        tz = tz.masked_fill(~torch.as_tensor(tiles[opt], dtype=torch.bool), -torch.inf)
        chosen_tile = int(torch.multinomial(torch.softmax(tz / float(temps[2]), dim=-1), 1, generator=gen).item())
        return slot, chosen_tile, next_state
    return slot, 0, next_state
