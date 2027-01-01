"""Astra's three views of the same delayed packet: records, type counts and geometry."""
import torch
from torch import nn
from torch.nn import functional as F

from ..board_input import _paint


def linear(a, b):
    return nn.Linear(a, b, bias=False)


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-5).to(x.dtype)


def rows(x, indices):
    return x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))


def mean(x, mask):
    count = mask.sum(1, keepdim=True).clamp_min(1)
    return (x.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32) / count).to(x.dtype)


def attention(q, k, v, valid):
    def split(x):
        return x.unflatten(2, (4, 32)).transpose(1, 2)
    y = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=valid[:, None, None])
    return y.transpose(1, 2).flatten(2)


class Records(nn.Module):
    """All 364 native rows survive until both individual attention and rasterization."""
    def __init__(self):
        super().__init__()
        self.identity = nn.Embedding(1536, 32, padding_idx=0)
        self.type_code = nn.Embedding(1536, 16, padding_idx=0)
        self.encode = nn.Sequential(linear(80, 96), nn.SiLU(), linear(96, 96), nn.SiLU())
        self.unit = linear(96, 16)
        self.effect = linear(96, 8)
        self.register_buffer('category', torch.eye(5), persistent=False)
        y, x = torch.meshgrid(torch.arange(65), torch.arange(37), indexing='ij')
        self.register_buffer('phase', torch.stack((x % 2, y % 2, torch.ones_like(y)), -1).float(),
                             persistent=False)

    def forward(self, obs):
        u, m, a, tr = obs.units, obs.effects, obs.areas, obs.traces
        def coord(site, offset):
            x, y = (site % 37) * .5, (site // 37) * .5
            return torch.stack(((x + offset[..., 0])/9 - 1, (y + offset[..., 1])/16 - 1), -1)

        xy = torch.cat((coord(u.site // 2, u.features[..., 1:3]),
                        coord(m.site, m.features[..., 3:5]), a.features[..., 3:5],
                        coord(tr.site, tr.features[..., 1:3])), 1)
        group = torch.cat((u.site % 2, torch.full_like(m.site, 2),
                           torch.full_like(a.site, 3), torch.full_like(tr.site, 4)), 1)
        kind = torch.cat((u.kind, m.kind, a.kind, tr.kind), 1)
        attrs = torch.cat((u.features, *(F.pad(obj.features, (0, 24)) for obj in (m, a, tr))), 1)
        own = torch.cat((u.features[..., 3], *(obj.features[..., 0] for obj in (m, a, tr))), 1)
        valid = kind != 0
        inp = torch.cat((self.identity(kind), attrs, xy, self.category[group], valid[..., None]), -1)
        z = self.encode(inp.masked_fill(~valid[..., None], 0))
        # Previous raw IDs are re-embedded under the current weights after PPO updates.
        codes = (kind + 1536 * (group + 5 * (own > .5))).masked_fill(~valid, 0).int()
        return z, valid, codes

    def types(self, codes):
        # Type, side and layer only. Translation and HP changes cannot trigger a delta.
        # Identical multisets must cancel exactly. Atomic floating-point adds
        # can differ across launches and create spurious changes on quiet frames.
        c = codes.sort(-1).values.long()
        group = torch.arange(10, device=c.device)[:, None]
        with torch.autocast(device_type=c.device.type, enabled=False):
            value = self.type_code(c % 1536).float()
            membership = ((group == (c // 1536).unsqueeze(-2)) & (c.unsqueeze(-2) != 0)).float()
            return (membership @ value).flatten(-2)

    def raster(self, obs, z):
        u, m, a, tr = obs.units, obs.effects, obs.areas, obs.traces
        body = _paint(u, self.unit(z[:, :96]))
        moving, area, trace = self.effect(z[:, 96:]).split((96, 32, 140), 1)
        cover = obs.cover.to(area.dtype) @ area
        return torch.cat((body, _paint(m, moving, 1), cover.view(-1, 65, 37, 8),
                          _paint(tr, trace, 1), obs.maps.to(body.dtype),
                          self.phase.to(body.dtype).expand(len(z), -1, -1, -1)), -1)


class Semantics(nn.Module):
    """Sort only by base identity for deterministic permutation-independent reductions."""
    def __init__(self):
        super().__init__()
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.role = nn.Embedding(8, 128)
        nn.init.normal_(self.role.weight, std=.1)
        self.register_buffer('roles', torch.tensor([0]*8 + [1, 2, 3, 3, 4, 5, 6, 7]), persistent=False)
        self.main = linear(128, 128)
        self.status = linear(5, 128)
        self.parts = nn.Sequential(linear(33, 64), nn.SiLU(), linear(64, 128))

    def forward(self, obs):
        held, preview = obs.visible_cards()
        located = obs.located & obs.valid
        flags = F.pad(torch.stack((held, preview), -1), (0, 0, 0, 8))
        status = torch.cat((flags, located[..., None], obs.xy[..., :1]/9, obs.xy[..., 1:]/16), -1)
        attrs = obs.attributes.clone()
        attrs[:, 9, 6] = 0  # no assumption about the server accepting the previous click
        x = self.main(torch.cat((self.card(obs.card_id), self.card(obs.copy_id), attrs), -1))
        x = x + self.status(status) + self.role(self.roles).to(x.dtype)
        x = x + F.pad(self.parts(obs.components).sum(2), (0, 0, 0, 8))
        x = F.silu(x).masked_fill(~obs.valid[..., None], 0)
        order = obs.card_id[:, :8].argsort(1)
        def sort(y):
            return y.gather(1, order)
        semantic = torch.cat((rows(x[:, :8], order), x[:, 8:]), 1)
        valid = torch.cat((sort(obs.valid[:, :8]), obs.valid[:, 8:]), 1)
        return semantic, valid, sort(held), sort(preview), order.argsort(1)


class AttendRecords(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(.1 * torch.randn(8, 128))
        self.q, self.kv, self.out = linear(128, 128), linear(96, 256), linear(128, 128)

    def forward(self, semantic, valid, records, mask):
        x = torch.cat((semantic, self.queries.to(semantic.dtype).expand(len(records), -1, -1)), 1)
        valid = F.pad(valid, (0, 8), value=True)
        # Zero null row lets a query disregard all records, including on blank frames.
        kv = F.pad(self.kv(norm(records)), (0, 0, 0, 1))
        k, v = kv.chunk(2, -1)
        y = attention(self.q(norm(x)), k, v, F.pad(mask, (0, 1), value=True))
        return norm(x + self.out(y)).masked_fill(~valid[..., None], 0), valid


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(64, 32, 3, stride=2, bias=False)
        self.merge = linear(96, 64)
        self.dw = nn.Conv2d(64, 64, 5, padding=2, groups=64, bias=False)
        self.pw = linear(64, 64)
        self.patch = nn.Conv2d(64, 128, 2, stride=2, bias=False)

    def forward(self, raster, movement):
        x = raster.permute(0, 3, 1, 2)
        odd = F.silu(self.local(x))
        even = F.silu(self.local(x[:, :, 1:-1, 1:-1]))
        # Bring the four adjacent building intersections back to each cell.
        around = F.avg_pool2d(even, 2, stride=1, padding=1, count_include_pad=False)
        odd, even, around = [a.permute(0, 2, 3, 1) for a in (odd, even, around)]
        grid = F.silu(self.merge(torch.cat((odd, around, movement.to(odd.dtype)), -1)))
        local = self.dw(grid.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        grid = grid + self.pw(F.silu(local))
        patches = self.patch(grid.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        return norm(patches), (odd, even, grid)
