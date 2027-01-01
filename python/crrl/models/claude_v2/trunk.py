"""Entity attention, lattice, recurrent memory and planner of claude_v2."""
import torch
from torch import nn
from torch.nn import functional as F

from .layers import D, GRID, MEMORY, Norm, SwiGLU, rope_2d, sdpa

HEADS = 4


class EntityBlock(nn.Module):
    """Pre-norm self-attention over [sink, units]. Relative geometry via 2-D RoPE, no pair tensor."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.norm = Norm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = SwiGLU(width, 2 * width)

    def forward(self, x, pos, freq, keep):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, HEADS, self.width // HEADS)).unbind(2)
        q, k = rope_2d(q, pos, freq), rope_2d(k, pos, freq)
        x = x + .5 * self.out(sdpa(q, k, v, keep))
        x = x + .5 * self.ff(x)
        return x.masked_fill(~keep[..., None], 0)


class Entities(nn.Module):
    def __init__(self, width, layers=2):
        super().__init__()
        self.sink = nn.Parameter(torch.randn(width) * .02)
        self.blocks = nn.ModuleList([EntityBlock(width) for _ in range(layers)])
        # Head dim 32: 16 rotated channels = 4 frequencies per axis, base 64 per tile.
        self.register_buffer('freq', 64.0 ** (-torch.arange(4, dtype=torch.float32) / 4), persistent=False)

    def forward(self, tokens, pos, live):
        n = len(tokens)
        x = torch.cat((self.sink.to(tokens.dtype).expand(n, 1, -1), tokens), 1)
        # The sink is always present, so blank frames never produce an empty softmax.
        keep = F.pad(live, (1, 0), value=True)
        pos = F.pad(pos.masked_fill(~live[..., None], 0), (0, 0, 1, 0))
        for block in self.blocks:
            x = block(x, pos, self.freq, keep)
        return x[:, 1:]


class GridBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = Norm(GRID)
        self.conv = nn.Conv2d(GRID, GRID // 2, 3, padding=dilation, dilation=dilation, bias=False)
        self.expand = nn.Linear(GRID // 2, GRID, bias=False)

    def forward(self, x):
        h = self.conv(self.norm(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x + .5 * self.expand(F.silu(h))


class Lattice(nn.Module):
    """Units write to and read from the 32x18 field with the same bilinear weights."""
    def __init__(self, width):
        super().__init__()
        self.send = nn.Linear(width, GRID, bias=False)
        self.blocks = nn.Sequential(GridBlock(1), GridBlock(2), GridBlock(4))
        self.final = Norm(GRID)
        self.read = nn.Linear(GRID, width, bias=False)
        self.ff = SwiGLU(width, 2 * width)
        self.ent_norm = Norm(width)
        self.coarse = nn.Linear(GRID, width)
        self.coarse_pos = nn.Parameter(torch.randn(12, width) * .02)

    def forward(self, grid, tokens, weights, live):
        sent = weights.transpose(1, 2) @ self.send(tokens).to(weights.dtype)
        grid = self.final(self.blocks(grid + sent.view_as(grid).to(grid.dtype)))
        read = weights @ grid.flatten(1, 2).to(weights.dtype)
        tokens = tokens + self.read(read.to(tokens.dtype))
        tokens = self.ent_norm(tokens + .5 * self.ff(tokens)).masked_fill(~live[..., None], 0)
        coarse = grid.view(-1, 4, 8, 3, 6, GRID).mean((2, 4)).flatten(1, 2)
        return grid, tokens, self.coarse(coarse) + self.coarse_pos.to(grid.dtype)


class Memory(nn.Module):
    """One FP32 GRU per seat. Object pools project straight to its gates."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.gates = nn.Linear(width, 3 * MEMORY)
        self.recurrent = nn.Linear(MEMORY, 3 * MEMORY, bias=False)
        self.write = nn.Linear(MEMORY, D, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, x, h, reset, visible):
        with torch.autocast(device_type=x.device.type, enabled=False):
            gates = self.gates(self.norm(x.float())).unflatten(0, reset.shape)
            history = []
            for t in range(reset.size(1)):
                h = h.masked_fill(reset[:, t, None], 0)
                ir, iz, i_n = gates[:, t].chunk(3, -1)
                hr, hz, h_n = self.recurrent(h).chunk(3, -1)
                r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
                new = torch.lerp((i_n + r * h_n).tanh(), h, z)
                h = torch.where(visible[:, t, None], new, h)
                history.append(h)
            history = torch.stack(history, 1).flatten(0, 1)
        return history, self.write(history), h


class PlanBlock(nn.Module):
    """Semantic rows talk to each other, then query unit tokens and coarse lattice tokens."""
    def __init__(self):
        super().__init__()
        self.norm1 = Norm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out1 = nn.Linear(D, D, bias=False)
        self.norm2 = Norm(D)
        self.query = nn.Linear(D, D, bias=False)
        self.out2 = nn.Linear(D, D, bias=False)
        self.ff = SwiGLU(D, 480)

    def forward(self, x, valid, key, value, bank_valid):
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, HEADS, D // HEADS)).unbind(2)
        x = x + .5 * self.out1(sdpa(q, k, v, valid))
        q = self.query(self.norm2(x)).unflatten(-1, (HEADS, D // HEADS))
        x = x + .5 * self.out2(sdpa(q, key, value, bank_valid))
        x = x + .5 * self.ff(x)
        return x.masked_fill(~valid[..., None], 0)
