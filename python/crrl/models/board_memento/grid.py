import torch
from torch import nn
from torch.nn import functional as F

from ..board_trunks import _InnerNorm


class GridBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = _InnerNorm(96)
        self.qkv = nn.Linear(96, 288, bias=False)
        self.merge = nn.Linear(96, 96, bias=False)
        self.horizontal = nn.Parameter(torch.zeros(2, 18))
        self.vertical = nn.Parameter(torch.zeros(2, 63))
        x, y = torch.arange(18), torch.arange(32)
        self.register_buffer('dx', (x[None] - x[:, None]).abs(), persistent=False)
        self.register_buffer('dy', y[None] - y[:, None] + 31, persistent=False)
        self.local = nn.Sequential(_InnerNorm(96), nn.Linear(96, 192))
        self.conv = nn.Conv2d(192, 192, 5, padding=2, groups=192)
        self.reduce = nn.Linear(192, 96)
        self.semantic = nn.Sequential(_InnerNorm(96), nn.Linear(96, 192), nn.SiLU(), nn.Linear(192, 96))

    @staticmethod
    def _axis(grid, context, bias, invalid):
        n, _, lines, length = grid.shape[1:5]
        q, k, v = grid.unbind(0)
        _, sk, sv = context.unbind(0)
        keys = torch.cat((k, sk.unsqueeze(2).expand(-1, -1, lines, -1, -1)), 3)
        values = torch.cat((v, sv.unsqueeze(2).expand(-1, -1, lines, -1, -1)), 3)
        logits = (q @ keys.transpose(-1, -2)) * (24 ** -.5)
        pos = bias.to(logits.dtype)[None].expand(n, -1, -1, -1)
        mask = invalid[:, None, None].expand(-1, 2, length, -1)
        logits = logits + torch.cat((pos, mask.to(logits.dtype)), -1).unsqueeze(2)
        weights = logits.softmax(-1, dtype=logits.dtype)
        return (weights @ values).movedim(1, 3)

    def attend(self, nodes, valid):
        n = nodes.shape[0]
        qkv = self.qkv(self.norm(nodes)).view(n, -1, 3, 4, 24)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        grid, semantic = qkv.split((576, 11), 3)
        row, col = grid.unflatten(3, (32, 18)).chunk(2, 2)
        row_context, col_context = semantic.chunk(2, 2)
        invalid = nodes.new_zeros(valid.shape).masked_fill(~valid, -torch.inf)
        rows = self._axis(row, row_context, self.horizontal[:, self.dx], invalid)
        cols = self._axis(col.transpose(3, 4), col_context, self.vertical[:, self.dy], invalid)
        cells = torch.cat((rows, cols.transpose(1, 2)), 3).view(n, 576, 96)
        q = semantic[0]
        _, k, v = qkv.unbind(0)
        logits = (q @ k.transpose(-1, -2)) * (24 ** -.5)
        logits = logits + F.pad(invalid, (576, 0))[:, None, None]
        result = (logits.softmax(-1, dtype=v.dtype) @ v).transpose(1, 2).flatten(-2)
        return self.merge(torch.cat((cells, result), 1))

    def forward(self, grid, semantic, valid):
        nodes = torch.cat((grid, semantic), dim=1)
        z = nodes + self.attend(nodes, valid)
        x, s = z.split((576, 11), 1)
        spatial = self.local(x).unflatten(1, (32, 18)).movedim(-1, 1)
        mixed = self.conv(spatial).movedim(1, -1).flatten(1, 2)
        x = x + self.reduce(F.silu(mixed))
        s = s + self.semantic(s)
        return x, s.masked_fill(~valid[..., None], 0)
