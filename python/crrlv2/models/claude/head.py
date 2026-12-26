"""Placement and action comparison head of the claude actor."""
import torch
from torch import nn
from torch.nn import functional as F

from ..board_actor import ComparisonHead, _placement_stats
from ..primitives import even_pool_2d
from .parts import D, FINE, GRID, Norm, gather_rows, unit_norm


class Head(nn.Module):
    """Placement for all four hands first, then WAIT/card/skill comparison.

    The comparison algorithm (detached placement evidence, slot-free canonical
    ordering, public economy and a zero-initialised WAIT bias) follows the
    shared ComparisonHead so that arms differ by their trunks.
    """
    def __init__(self):
        super().__init__()
        self.grid_key = nn.Linear(GRID, 32)
        self.fuse = nn.Linear(32 + FINE, 32)
        self.film = nn.Linear(2 * D, 96)
        self.home_half = nn.Parameter(torch.zeros(32, 9))
        self.evidence = nn.Linear(32, D, bias=False)
        self.quality = nn.Linear(8, D, bias=False)
        nn.init.zeros_(self.quality.weight)
        self.wait_in = nn.Linear(3 * D + 14, D)
        self.compare = nn.Linear(2 * D, D, bias=False)
        self.norm = Norm(D)
        self.out = nn.Linear(D, 1, bias=False)
        self.wait_bias = nn.Parameter(torch.zeros(1))

    def anchors(self, grid, fine):
        """Cell centres read (2y+1, 2x+1); even footprints read intersections (2y, 2x), y,x >= 1."""
        coarse = self.grid_key(grid)
        pairs = coarse[:, :, 1:] + coarse[:, :, :-1]
        adjacent = (pairs[:, 1:] + pairs[:, :-1]) * .25
        centres = torch.cat((unit_norm(coarse), unit_norm(fine[:, 1::2, 1::2])), -1)
        corners = torch.cat((unit_norm(adjacent), unit_norm(fine[:, 2:-1:2, 2:-1:2])), -1)
        corners = F.pad(corners, (0, 0, 1, 0, 1, 0))
        return self.fuse(torch.stack((centres, corners), 1).flatten(2, 3))

    def _prior(self, even):
        home = torch.cat((self.home_half, self.home_half.flip(1)), 1)[None, ..., None]
        return torch.where(even[..., None], even_pool_2d(home).reshape(1, 1, 576), home.reshape(1, 1, 576))

    def forward(self, obs, grid, fine, cards, skills, context):
        hands = gather_rows(cards, obs.hand.clamp_min(0)).masked_fill((obs.hand < 0)[..., None], 0)
        query = torch.cat((hands, context[:, None].expand_as(hands)), -1)
        scale, bias, key = self.film(query).chunk(3, -1)
        cells = self.anchors(grid, fine)
        feat = torch.where(obs.even[..., None, None], cells[:, 1:2], cells[:, 0:1])
        local = unit_norm(F.silu(feat * (1 + .5 * scale.tanh()[:, :, None]) + .5 * bias[:, :, None]))
        key = key * torch.rsqrt(1 + key.square().mean(-1, keepdim=True))
        tiles = (local @ key.unsqueeze(-1)).squeeze(-1).float() * (32 ** -.5) + self._prior(obs.even)

        # Placement evidence is detached from the tile softmax, as in the shared head.
        mask = obs.tile_mask()
        weights = tiles.detach().masked_fill(~mask, -1e9).softmax(-1) * mask
        evidence = (weights[:, :, None].to(local.dtype) @ local).squeeze(2)
        quality = _placement_stats(tiles, mask, obs.even, obs.spell)
        cards4 = query[..., :D] + self.evidence(evidence) + self.quality(quality)

        # Canonical base-card order keeps every reduction independent of display slots.
        order = obs.card_id[:, :8].gather(1, obs.hand.clamp_min(0)).masked_fill(obs.hand < 0, 256)
        order = order.argsort(dim=1, stable=True)
        playable = mask.any(-1)
        avail = torch.cat((playable.gather(1, order), obs.skills & obs.valid[:, 10:12]), 1)
        options = torch.cat((gather_rows(cards4, order), skills.to(cards4.dtype)), 1)
        count = avail.sum(1)
        total = options.masked_fill(~avail[..., None], 0).sum(1)
        mean = total / count[:, None].clamp_min(1)
        maximum = options.masked_fill(~avail[..., None], -torch.inf).amax(1)
        maximum = maximum.masked_fill(count[:, None] == 0, 0)
        econ = ComparisonHead._economy(obs, playable, count)
        with torch.autocast(device_type=context.device.type, enabled=False):
            budget = torch.cat((context, mean, maximum, econ), 1).float()
            wait = context.float() + F.silu(self.wait_in(budget))
        tok7 = torch.cat((wait[:, None].to(options.dtype), options), 1)
        mean7 = (wait.to(options.dtype) + total.to(options.dtype)) / (count[:, None] + 1)
        compared = self.compare(torch.cat((tok7, tok7 - mean7[:, None]), -1))
        scores = self.out(self.norm(tok7 + F.silu(compared))).squeeze(-1).float()
        action = torch.cat((scores[:, :1] + self.wait_bias, scores[:, 1:5].gather(1, order.argsort(1)),
                            scores[:, 5:]), 1)
        return action, tiles
