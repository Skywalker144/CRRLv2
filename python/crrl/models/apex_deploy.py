"""Public geometry and evaluation sampling adapted from chen-006 (MIT)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from ..env.schema import STRIDE_U32

VALID_BIT = 1 << 16
EVEN_OK = (np.arange(576) % 18 != 0) & (np.arange(576) >= 18)

STANDARD = (1.0, 0.5, 0.5)  # (T_wait_unused_1.0, T_opt, T_tile)
SHARP = (1.0, 0.25, 0.25)
GREEDY = (1.0, 0., 0.)
TILE_STREAM = 0x632BE59BD9B4E019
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


def _xy(w: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = w & 65535, (w >> 16) & 65535
    ok = valid & (x <= 18000) & (y <= 32000)
    pos = torch.stack((x - 9000, y), -1).float() * 0.001
    return pos.masked_fill(~ok[..., None], -99.0), ok


def _pair(now):
    coords, valid = now
    p = coords.masked_fill(~valid[..., None], 0.)
    m = valid[:, :, None] & valid[:, None]
    diff = (p[:, :, None] - p[:, None]) / 32.
    d2 = diff.square().sum(-1)
    lane = torch.tanh((4. / 81.) * p[:, :, None, 0] * p[:, None, :, 0])
    mm = (p * 1000.).round().int()
    close = (mm[:, :, None] - mm[:, None]).square().sum(-1) < 16000000
    return torch.stack(((d2 + 1.e-6).sqrt() * m, diff[..., 0].abs() * m,
                        diff[..., 1] * m, lane * m, -(16. * d2).clamp_max(4.) * m,
                        close & m, m), -1)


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
    legal[:4] &= tiles.any(-1)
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


def sample_logits(packet, act, tiles_logits, temps, rng_state, *, board=False):
    temps = temperatures(temps)
    legal, tiles = extract_legal_masks(packet)
    legal &= act[1:] > -1e8  # same one-step policy exclusions as GPU sampling
    next_state, draw_seed = _splitmix64(int(rng_state) & _U64)
    if temps == GREEDY:
        # Retain the learned WAIT probability. Only conditional choices are greedy.
        if not legal.any() or draw_seed / 2**64 < float(torch.from_numpy(act).softmax(0)[0]):
            return 0, 0, next_state
        i = int(np.where(legal, act[1:], -np.inf).argmax())
        tid = 0
        if i < 4:
            z = np.where(tiles[i], tiles_logits[i], -np.inf)
            tid = int(z.argmax())
            if board:
                # Mirror averaging can produce multiple exact maxima. Reuse
                # the tile stream without advancing the next decision's RNG.
                tied = np.flatnonzero(tiles[i] & (z == z[tid]))
                u = (_splitmix64(int(rng_state) ^ TILE_STREAM)[1] >> 11) * 2.**-53
                tid = int(tied[int(u * len(tied))])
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
