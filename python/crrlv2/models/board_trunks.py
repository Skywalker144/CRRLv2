"""Per-frame nested bottlenecks for board cells or patches and 16 semantic tokens."""
import torch
from torch import nn
from torch.nn import functional as F


_HEIGHT, _WIDTH = 32, 18
_DIM = 192
_GLOBAL = 8
_CONV = 64
_HEADS, _HEAD_DIM = 3, 32
_TF = _HEADS * _HEAD_DIM
_FF = 256
_EPS = 1e-5


class _InnerNorm(nn.RMSNorm):
    """Keep bottleneck activations in BF16 while native RMSNorm reduces in FP32."""

    def __init__(self, width):
        super().__init__(width, eps=_EPS)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class _ConvUnit(nn.Module):
    """Keep channels contiguous for both per-cell RMSNorm and cuDNN."""

    def __init__(self):
        super().__init__()
        self.norm1 = _InnerNorm(_CONV)
        self.conv1 = nn.Conv2d(_CONV, _CONV, 3, padding=1, bias=False)
        self.norm2 = _InnerNorm(_CONV)
        self.conv2 = nn.Conv2d(_CONV, _CONV, 3, padding=1, bias=False)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)).movedim(-1, 1)).movedim(1, -1)
        h = self.conv2(F.silu(self.norm2(h)).movedim(-1, 1)).movedim(1, -1)
        return torch.add(x, h, alpha=0.5)


class _ConvStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_norm = nn.RMSNorm(_DIM, eps=_EPS)
        self.film = nn.Linear(_DIM, 2 * _DIM, bias=False)
        self.in_norm = nn.RMSNorm(_DIM, eps=_EPS)
        self.reduce = nn.Linear(_DIM, _CONV, bias=False)
        self.units = nn.Sequential(_ConvUnit(), _ConvUnit())
        self.out_norm = _InnerNorm(_CONV)
        self.expand = nn.Linear(_CONV, _DIM, bias=False)
        self.pool_norm = nn.RMSNorm(_DIM, eps=_EPS)
        self.feedback = nn.Linear(_DIM, _DIM, bias=False)

    def forward(self, board, tokens, valid, xy, located):
        # The global token is always present. Pool only within the same frame.
        mean = tokens.sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        context = self.context_norm(tokens[:, _GLOBAL:_GLOBAL + 1] + mean)
        gain, shift = self.film(context).chunk(2, -1)
        h = torch.addcmul(0.5 * shift, self.in_norm(board), 1 + 0.5 * gain.tanh())
        h = self.reduce(F.silu(h)).unflatten(1, (_HEIGHT, _WIDTH))
        h = self.units(h).flatten(1, 2)
        board = torch.add(board, self.expand(F.silu(self.out_norm(h))), alpha=0.5)

        pooled = self.pool_norm(board.mean(1, keepdim=True))
        # Gate per token so linear differences between cards retain board context.
        tokens = torch.addcmul(tokens, tokens.sigmoid(), F.silu(self.feedback(pooled)))
        return board, tokens


class _BoardRoPE(nn.Module):
    """Four adjacent pairs per axis. The remaining 16 channels carry content."""

    def __init__(self, stride=1):
        super().__init__()
        # Across 31 rows the slowest pair rotates by 1.37 radians.
        freq = 64.0 ** (-torch.arange(4, dtype=torch.float32) / 4)
        y, x = torch.meshgrid(torch.arange(_HEIGHT//stride), torch.arange(_WIDTH//stride), indexing="ij")
        centers = (torch.stack((x, y), -1).reshape(-1, 2).float() + 0.5) * stride
        angles = (centers[..., None] * freq).flatten(-2)
        self.register_buffer("freq", freq, persistent=False)
        self.register_buffer("grid_cos", angles.cos(), persistent=False)
        self.register_buffer("grid_sin", angles.sin(), persistent=False)

    def forward(self, xy, positioned, dtype):
        # Mask before trig as coordinates of non-spatial rows can be undefined.
        mask = positioned.unsqueeze(-1)
        coords = xy.masked_fill(~mask, 0).float()
        angles = (coords[..., None] * self.freq).flatten(-2)
        # Zero both coefficients to remove the position subspace entirely.
        cos = torch.cat((self.grid_cos.expand(xy.size(0), -1, -1), angles.cos() * mask), 1)
        sin = torch.cat((self.grid_sin.expand(xy.size(0), -1, -1), angles.sin() * mask), 1)
        return cos.to(dtype)[:, :, None, None, :], sin.to(dtype)[:, :, None, None, :]


def _rotate_qk(qk, cos, sin):
    pos, content = qk.split((16, qk.size(-1) - 16), dim=-1)
    a, b = pos.unflatten(-1, (8, 2)).unbind(-1)
    real = torch.addcmul(a * cos, b, sin, value=-1)
    imag = torch.addcmul(b * cos, a, sin)
    rotated = torch.stack((real, imag), -1)
    return torch.cat((rotated.flatten(-2), content), -1)


class _TransformerUnit(nn.Module):
    def __init__(self, width=_TF, ff=_FF):
        super().__init__()
        self.attn_norm = _InnerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = _InnerNorm(width)
        self.gate_up = nn.Linear(width, 2 * ff, bias=False)
        self.down = nn.Linear(ff, width, bias=False)

    def _attention(self, x, valid, cos, sin):
        qkv = self.qkv(self.attn_norm(x)).unflatten(-1, (3, _HEADS, _HEAD_DIM))
        qk, v = qkv.split((2, 1), dim=2)
        q, k = _rotate_qk(qk, cos, sin).unbind(2)
        h = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.squeeze(2).transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        return self.out(h.transpose(1, 2).flatten(2))

    def forward(self, x, valid, cos, sin, *extra):
        x = torch.add(x, self._attention(x, valid, cos, sin, *extra), alpha=0.5)
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, -1)
        x = torch.add(x, self.down(F.silu(gate) * up), alpha=0.5)
        return x.masked_fill(~valid.unsqueeze(-1), 0)


class _FullUnit(_TransformerUnit):
    def __init__(self):
        super().__init__(width=192, ff=384)

    def _attention(self, x, valid, cos, sin, mask, gain):
        qkv = self.qkv(self.attn_norm(x)).unflatten(-1, (3, 4, 48))
        qk, v = qkv.split((2, 1), dim=2)
        # Non-spatial rows have zero sine AND cosine. Compensate the
        # remaining 32 content channels on Q and K, leaving V untouched.
        q, k = (_rotate_qk(qk, cos, sin) * gain).unbind(2)
        h = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.squeeze(2).transpose(1, 2),
            attn_mask=mask)
        return self.out(h.transpose(1, 2).flatten(2))


class FullBoardStage(nn.Module):
    """Two full-width blocks. Only semantic queries exclude empty terrain."""
    def __init__(self):
        super().__init__()
        self.rope = _BoardRoPE(stride=2)
        self.units = nn.ModuleList([_FullUnit(), _FullUnit()])

    def forward(self, board, tokens, valid, xy, located, active):
        n, m = board.size(1), tokens.size(1)
        x = torch.cat((board, tokens.masked_fill(~valid[..., None], 0)), 1)
        positioned = valid & located
        cos, sin = self.rope(xy, positioned, x.dtype)
        gain = torch.where(F.pad(positioned, (n, 0), value=True), 1., (48/32)**.5)
        gain = gain.to(x.dtype)[:, :, None, None, None]
        # The public global row remains valid even on the WAIT-only reset frame.
        keep = F.pad(valid, (n, 0), value=True)
        semantic = torch.cat((active, valid), 1)
        mask = torch.cat((keep[:, None].expand(-1, n, -1),
                          semantic[:, None].expand(-1, m, -1)), 1)[:, None]
        for unit in self.units:
            x = unit(x, keep, cos, sin, mask, gain)
        return x[:, :n], x[:, n:]


class _HybridStage(nn.Module):
    def __init__(self, stride=1):
        super().__init__()
        self.in_norm = nn.RMSNorm(_DIM, eps=_EPS)
        self.reduce = nn.Linear(_DIM, _TF, bias=False)
        self.rope = _BoardRoPE(stride)
        self.units = nn.ModuleList([_TransformerUnit(), _TransformerUnit()])
        self.out_norm = _InnerNorm(_TF)
        self.expand = nn.Linear(_TF, _DIM, bias=False)

    def forward(self, board, tokens, valid, xy, located):
        full = torch.cat((board, tokens), 1)
        x = self.reduce(self.in_norm(full))
        cos, sin = self.rope(xy, valid & located, x.dtype)
        cells = board.size(1)
        keep = F.pad(valid, (cells, 0), value=True)
        for unit in self.units:
            x = unit(x, keep, cos, sin)
        full = torch.add(full, self.expand(self.out_norm(x)), alpha=0.5)
        return full[:, :cells], full[:, cells:]


class BoardStage(nn.Module):
    """Update a row-major board [N,576 or 144,192] and its tokens [N,16,192].

    valid and located are [N,16] boolean masks. Hybrid attention uses xy in
    board units for located tokens. The CNN uses position-free FiLM pooling.
    """

    def __init__(self, kind: str):
        super().__init__()
        if kind == "cnn":
            self.trunk = _ConvStage()
        elif kind in ("hybrid", "tf"):
            self.trunk = _HybridStage(stride=2 if kind == "tf" else 1)
        else:
            raise ValueError(f"Unknown board stage {kind!r}")

    def forward(self, board, tokens, valid, xy, located):
        invalid = ~valid.unsqueeze(-1)
        board, tokens = self.trunk(board, tokens.masked_fill(invalid, 0), valid, xy, located)
        return board, tokens.masked_fill(invalid, 0)
