"""PPO-only readout of the current public grid and recurrent plan."""
import torch
from torch import nn
from torch.nn import functional as F

from ..primitives import rms


class Forecast(nn.Module):
    def __init__(self, width, plan_width):
        super().__init__()
        self.local = nn.Linear(width // 2, 64, bias=False)
        self.context = nn.Linear(plan_width, 64, bias=False)
        self.horizon = nn.Linear(3, 64, bias=False)
        self.delta = nn.Linear(64, 16)
        # Start near the copy prediction on the predominantly empty board.
        nn.init.normal_(self.delta.weight, std=.001)
        nn.init.zeros_(self.delta.bias)

    def forward(self, features, index, k):
        grid, plan, orientation = features
        # Average the two directional halves, then undo the *origin's* flip.
        # No future frame or orientation is passed into this computation.
        left, right = grid.index_select(0, index).chunk(2, -1)
        local = self.local(.5 * (left + right))
        times = torch.stack((k == 2, k == 4, k == 5), -1).float()
        bias = self.horizon(times) + self.context(rms(plan.index_select(0, index)))
        delta = self.delta(F.silu(local + bias[:, None, None]))
        side = orientation[index, None, None, None]
        rev = delta.flip(2)
        return torch.where(side == 0, .5 * (delta + rev), torch.where(side < 0, rev, delta))
