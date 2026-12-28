"""Small shared building blocks of claude_v2. No import from other candidates."""
import torch
from torch import nn
from torch.nn import functional as F

D = 192          # semantic rows, planner, decision vector
GRID = 64        # 32x18 lattice channels
MEMORY = 256     # GRU width


def unit_norm(x):
    """Channel-only RMS normalisation with a near-zero floor. No batch or time mixing."""
    return F.rms_norm(x, (x.size(-1),), eps=1e-4).to(x.dtype)


def gather_rows(rows, index):
    return rows.gather(1, index[..., None].expand(-1, -1, rows.size(-1)))


def pool(x, mask):
    """Order-independent sum scaled by 1/sqrt(count), in FP32. Empty sets give zero."""
    count = mask.sum(1, keepdim=True).float().clamp_min(1)
    return x.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32) * count.rsqrt()


def sdpa(q, k, v, keep):
    """q [N,L,H,E], k/v [N,S,H,E], keep [N,S] bool. Every row must keep at least one key."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                         attn_mask=keep[:, None, None, :])
    return out.transpose(1, 2).flatten(2)


class Norm(nn.RMSNorm):
    """Per-position RMSNorm whose weight follows the activation dtype (fused BF16 kernel)."""
    def __init__(self, width):
        super().__init__(width, eps=1e-5)

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.norm = Norm(width)
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(self.norm(x)).chunk(2, -1)
        return self.down(F.silu(gate) * up)


def rope_2d(x, pos, freq):
    """Rotate the first 4*len(freq) channels of each head by tile position (x then y).

    x [N,K,H,E], pos [N,K,2] in tiles. Relative geometry enters q.k without any
    [N,K,K] tensor. Rows without a position use pos = 0 (identity rotation).
    """
    n = freq.numel()
    rot, rest = x.split((4 * n, x.size(-1) - 4 * n), -1)
    angles = torch.cat((pos[..., :1] * freq, pos[..., 1:] * freq), -1)[:, :, None]   # [N,K,1,2n]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = rot.unflatten(-1, (2 * n, 2)).unbind(-1)
    rot = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
    return torch.cat((rot, rest), -1)
