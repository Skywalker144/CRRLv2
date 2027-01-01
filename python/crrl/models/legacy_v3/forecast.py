"""Training-only forecast, conditioned on the player's sampled command."""
import torch
from torch import nn
from torch.nn import functional as F

from ..primitives import rms
from ..spatial import coarse_weights


class Forecast(nn.Module):
    def __init__(self, history_width=160):
        super().__init__()
        self.local = nn.Linear(32, 64, bias=False)
        self.context = nn.Linear(history_width + 192 + 2, 64)
        self.command = nn.Linear(192, 64)
        self.delta = nn.Linear(64, 8)
        self.placement = nn.Linear(64, 8, bias=False)
        # Start close to copying the board, including at the placement site.
        nn.init.normal_(self.delta.weight, std=.001)
        nn.init.zeros_(self.delta.bias)
        nn.init.normal_(self.placement.weight, std=.001)

    def forward(self, features, index, k, actions, flags):
        fine, history, plan, slots, orientation = features
        grid = fine.index_select(0, index).reshape(-1, 16, 2, 9, 2, 32).mean((2, 4))
        # The actor canonicalizes the *history*. Restore the original seat before
        # applying the command, even when the history is still symmetric.
        side = orientation[index, None, None, None]
        rev = grid.flip(2)
        grid = torch.where(side == 0, .5 * (grid + rev), torch.where(side < 0, rev, grid))
        times = torch.stack((k == 6, k == 8), -1).float()
        ctx = torch.cat((rms(history.index_select(0, index)),
                         rms(plan.index_select(0, index)), times), -1)

        slot, tile = actions.long().unbind(-1)
        card = (slot >= 1) & (slot <= 4)
        # Slots 1..4 are hand tokens. Skip the preview token before abilities 5..6.
        token = (slot - 1 + (slot > 4).long()).clamp(0, 6)
        choice = slots.index_select(0, index).gather(1, token[:, None, None].expand(-1, 1, 192))
        cmd = self.command(rms(choice[:, 0])).masked_fill((slot == 0)[:, None], 0.)
        even = (flags >> (slot + 7)) & 1
        xy = torch.stack((tile % 18 - 8.5 - .5*even, tile // 18 + .5 - .5*even), -1)
        site = coarse_weights(xy[:, None], card[:, None]).reshape(-1, 16, 9, 1)
        # Abilities have no tile. WAIT contributes neither a token nor a site.
        bias = self.context(ctx) + cmd * (slot > 4)[:, None]
        hidden = self.local(grid) + bias[:, None, None] + site * cmd[:, None, None]
        return self.delta(F.silu(hidden)) + site * self.placement(cmd)[:, None, None]
