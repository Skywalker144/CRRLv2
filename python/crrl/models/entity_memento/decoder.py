"""Project current objects to the two legal placement lattices."""
import torch
from torch import nn
from torch.nn import functional as F

from ...board_policy import average_reflections
from ...policy import TILE_CAP, centered_soft_cap
from ..board_memento import intersections
from ..recurrent_state import choose
from .frames import AREA, PROJECTILE, UNIT, gather


def placement_weights(xy, is_area, radius, cells, offsets):
    lower = (xy - 500).div(1000, rounding_mode='floor')
    delta = (xy - 500 - lower*1000) * .001
    corner = lower[:, :, None] + offsets
    index = corner[..., 0].clamp(0, 17) + 18*corner[..., 1].clamp(0, 31)
    mix = torch.where(offsets.bool(), delta[:, :, None], 1-delta[:, :, None]).prod(-1)
    point = mix.new_zeros((*xy.shape[:2], 576)).scatter_add_(2, index.long(), mix)
    dx = (xy[..., 0, None] - cells[0, :, 0]).square()
    dy = (xy[..., 1, None] - cells[:, 0, 1]).square()
    threshold = radius.clamp(0, 40000).square()
    cover = dy[..., None] <= (threshold[..., None] - dx)[..., None, :]
    return torch.where(is_area[..., None], cover.flatten(2), point)


def _score():
    return nn.Sequential(nn.Linear(512, 64, bias=False), nn.SiLU(), nn.Linear(64, 1, bias=False))


class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(32), torch.arange(18), indexing='ij')
        cells = torch.stack((x, y), -1).int()*1000 + 500
        self.register_buffer('cells', cells, persistent=False)
        self.register_buffer('coords', torch.stack((cells[..., 0]/9000-1, cells[..., 1]/16000-1), -1),
                             persistent=False)
        self.register_buffer('offsets', torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int32),
                             persistent=False)
        self.write = nn.Linear(256, 32, bias=False)
        self.fine = nn.Linear(109, 32, bias=False)
        self.coarse = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, dilation=2, padding=2, bias=False))
        self.local = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.key = nn.Sequential(nn.Linear(32, 64, bias=False), nn.RMSNorm(64, eps=1e-6))
        self.query = nn.Sequential(nn.Linear(512, 64, bias=False), nn.RMSNorm(64, eps=1e-6))
        self.summary = nn.Linear(64, 256, bias=False)
        self.option, self.gate = _score(), _score()

    def scatter(self, scene, z):
        n = scene.valid.size(1)
        xy = scene.xy[:, 11:n]
        valid = scene.valid[:, 11:] & scene.located[:, 11:n]
        role = scene.role[:, 11:]
        area = role == AREA
        weights = placement_weights(xy, area, F.pad(scene.radius, (5, 0)), self.cells, self.offsets)
        pending = F.pad(scene.paint, (0, n-16))
        groups = torch.stack(((role == UNIT) | (role == PROJECTILE), role >= AREA, pending), -1)
        vectors = self.write(z[:, 11:n])
        values = (vectors[:, :, None] * groups[..., None]).flatten(2)
        types = torch.stack((~scene.air & (role[:, 5:] == UNIT), scene.air & (role[:, 5:] == UNIT),
                             role[:, 5:] == PROJECTILE, area[:, 5:]), -1)
        density = torch.cat((types & scene.own[..., None], types & ~scene.own[..., None]), -1)
        features = torch.cat((values, F.pad(density, (0, 0, 5, 0)).to(values.dtype)), -1)
        grid = (weights * valid[..., None]).transpose(1, 2) @ features
        return grid.unflatten(1, (32, 18)).split((96, 8), -1)

    def spatial(self, obs, scene, z):
        field, density = self.scatter(scene, z)
        shifts = torch.arange(32, device=z.device, dtype=torch.int32)
        bits = (obs.u[:, 1152:1206, None] >> shifts) & 1
        planes = bits.reshape(len(z), 3, 32, 18).permute(0, 2, 3, 1)
        maps = choose(obs.direction < 0, planes.flip(2), planes)
        xy = self.coords.expand(len(z), -1, -1, -1)
        x = torch.cat((field.float(), maps.float(), xy, density.float().log1p()), -1)
        fine = F.silu(self.fine(x))
        coarse = fine.reshape(len(z), 16, 2, 9, 2, 32).mean((2, 4))
        coarse = coarse + self.coarse(coarse.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        expanded = coarse[:, :, None, :, None].expand(-1, -1, 2, -1, 2, -1)
        up = fine + expanded.reshape_as(fine)
        return (up + self.local(F.silu(up).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)).flatten(1, 2)

    def forward(self, obs, scene, z):
        grid = self.spatial(obs, scene, z)
        centers, corners = self.key(torch.cat((grid, intersections(grid)), 1)).chunk(2, 1)
        hands = gather(z[:, 1:9], scene.hand)
        g = z[:, 0]
        q = self.query(torch.cat((hands, g[:, None].expand_as(hands)), -1))
        even = obs.even[..., None]
        tile = torch.where(even, q @ corners.transpose(1, 2), q @ centers.transpose(1, 2)).float() * .125
        capped, _ = centered_soft_cap(tile.detach(), obs.legal, TILE_CAP, penalty=False, even=obs.even)
        mixed = average_reflections(capped, obs.legal, obs.even, obs.direction == 0)
        weights = mixed.softmax(-1) * obs.legal
        summary = torch.where(even, weights @ corners, weights @ centers)
        options = torch.cat((hands + self.summary(summary), z[:, 9:11]), 1)
        valid = obs.options
        pooled = options.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        wait = self.gate(torch.cat((g, pooled), -1))
        score = self.option(torch.cat((g[:, None].expand_as(options), options), -1))
        return torch.cat((wait, score.squeeze(-1)), -1).float(), tile
