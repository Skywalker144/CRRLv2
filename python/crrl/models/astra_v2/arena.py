"""Public objects feed a short event summary and a continuous-position grid."""
import torch
from torch import nn
from torch.nn import functional as F

from ..board_input import BoardFrames


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-5).to(x.dtype)


def _position(site, offset):
    # For a displaced unit the residual is relative to its *assigned* site.
    return torch.stack((site % 37, site // 37), -1) * .5 + offset


def _splat(xy, values):
    """Bilinear mass at cell centres. At an edge both contributions stay in bounds."""
    xy = xy - .5
    lo = xy.floor()
    fx, fy = (xy - lo).unbind(-1)
    weights = torch.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy), -1)
    x, y = lo.long().unbind(-1)
    x0, x1 = x.clamp(0, 17), (x+1).clamp(0, 17)
    y0, y1 = 18*y.clamp(0, 31), 18*(y+1).clamp(0, 31)
    index = torch.stack((x0+y0, x1+y0, x0+y1, x1+y1), -1).flatten(1)
    # One row index per contribution, instead of a separate scatter index per
    # channel. Keep coincident records additive and accumulate in FP32.
    index = index + 576 * torch.arange(len(xy), device=xy.device)[:, None]
    contrib = (values.float()[:, :, None] * weights[..., None]).flatten(0, 2)
    grid = contrib.new_zeros(len(xy)*576, values.shape[-1])
    grid.index_add_(0, index.flatten(), contrib)
    return grid.view(len(xy), 32, 18, -1)


class Objects(nn.Module):
    """Group by visible side and age, without assigning a source card to a mark."""

    def __init__(self):
        super().__init__()
        self.kind = nn.Embedding(1536, 24, padding_idx=0)
        self.encode = nn.Sequential(nn.Linear(72, 64, bias=False), nn.SiLU(),
                                    nn.Linear(64, 64, bias=False))
        self.send = nn.Linear(64, 24, bias=False)
        self.intent = nn.Linear(192, 24, bias=False)
        self.register_buffer('layers', torch.eye(5), persistent=False)

    def forward(self, obs: BoardFrames, semantic):
        u, m, a, t = obs.units, obs.effects, obs.areas, obs.traces
        xy = torch.cat((_position(u.site // 2, u.features[..., 1:3]),
                        _position(m.site, m.features[..., 3:5]),
                        _position(t.site, t.features[..., 1:3])), 1)
        # Areas carry normalized centres, unlike the residuals of point records.
        px = torch.cat((xy[..., 0] / 9 - 1, a.features[..., 3]), 1)
        py = torch.cat((xy[..., 1] / 16 - 1, a.features[..., 4]), 1)
        layer = torch.cat((u.site % 2, torch.full_like(m.site, 2),
                           torch.full_like(t.site, 3), torch.full_like(a.site, 4)), 1)
        kind = torch.cat((u.kind, m.kind, t.kind, a.kind), 1)
        valid = kind != 0
        friendly = torch.cat((u.features[..., 3], m.features[..., 0],
                              t.features[..., 0], a.features[..., 0]), 1) > .5
        short = torch.cat((m.features, t.features, a.features), 1)
        attrs = torch.cat((u.features, F.pad(short, (0, 24))), 1)
        position = torch.stack((px, py, 2*friendly.float()-1), -1)
        inputs = torch.cat((self.kind(kind), attrs, self.layers[layer], position), -1)
        z = norm(self.encode(inputs.masked_fill(~valid[..., None], 0)))

        # The public unit age is quantized. "Recent" is a subset of live
        # records, never interpreted as a confirmed play or an elixir debit.
        def recent(mark):
            return (mark.features[..., 2] > .5) & (mark.features[..., 1] < .05)

        fresh = torch.cat(((u.features[..., 33] > .5) & (u.features[..., 32] <= 5/600),
                           recent(m), torch.zeros_like(t.kind, dtype=torch.bool), recent(a)), 1)
        ended = layer == 3
        groups = torch.stack((~ended, fresh, ended), 1) & valid[:, None]
        groups = torch.cat((groups & ~friendly[:, None], groups & friendly[:, None]), 1)
        weights = groups.float() * groups.sum(-1, keepdim=True).float().clamp_min(1).rsqrt()
        summary = weights @ z

        # Write the click, abilities and pending orders only at public anchors.
        # Area identity is spread over its exact public footprint, once per cell.
        points, areas = self.send(z).split((xy.size(1), a.kind.size(1)), 1)
        located = (obs.valid & obs.located)[:, 9:, None]
        orders = self.intent(semantic[:, 9:]).masked_fill(~located, 0)
        xy = xy.masked_fill(~valid[:, :xy.size(1), None], 0)
        places = torch.cat((xy, obs.xy[:, 9:].masked_fill(~located, 0)), 1)
        field = _splat(places, torch.cat((points, orders), 1))
        cover = obs.cover.unflatten(1, (65, 37))[:, 1::2, 1::2].flatten(1, 2)
        field = field.to(z.dtype) + (cover.to(z.dtype) @ areas).unflatten(1, (32, 18))
        return field, summary, z[:, :u.kind.size(1)]


class Arena(nn.Module):
    """One fine skip, a 16x9 residual path, and two different anchor lattices."""

    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(48, 32, 3, padding=1)
        self.down = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.block = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(64, 64, 3, padding=1))
        self.up = nn.Conv2d(64, 32, 1)
        self.refine = nn.Conv2d(32, 32, 3, padding=1)
        self.corner = nn.Conv2d(32, 32, 2, bias=False)

    def forward(self, obs, field, delta):
        # 24 object channels, 8 densities, 8 first differences and 8 map features.
        terrain = obs.maps[:, 1::2, 1::2]
        coords = terrain[..., 3:]
        geometry = torch.cat((terrain, coords.abs(), torch.ones_like(coords[..., :1])), -1)
        x = torch.cat((field, obs.occupancy.to(field.dtype), delta.to(field.dtype),
                       geometry.to(field.dtype)), -1)
        fine = F.silu(self.local(x.permute(0, 3, 1, 2)))
        coarse = F.silu(self.down(fine))
        coarse = coarse + self.block(coarse)
        fine = fine + F.interpolate(self.up(coarse), scale_factor=2, mode='nearest')
        fine = fine + self.refine(F.silu(fine))

        # Intersection (y,x) touches cells [y-1:y+1, x-1:x+1]. Row/column
        # zero are absent and are excluded by BoardFrames.tile_mask().
        corners = F.pad(self.corner(fine), (1, 0, 1, 0))
        anchors = torch.cat((fine.flatten(2), corners.flatten(2)), 2).transpose(1, 2)
        return norm(coarse.flatten(2).transpose(1, 2)), norm(anchors)
