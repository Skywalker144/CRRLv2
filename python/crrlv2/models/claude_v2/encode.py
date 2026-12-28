"""Public Board records to semantic rows, unit tokens and a 32x18 canvas."""
import torch
from torch import nn
from torch.nn import functional as F

from .layers import D, GRID

COLS = 37         # half-grid columns of the Board site index
CELLS = 576       # 32 x 18 action cells


class SemanticRows(nn.Module):
    """Eight deck rows without slot numbers, global, last click, two skills, four pending commands."""
    def __init__(self):
        super().__init__()
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.copy = nn.Linear(32, 32, bias=False)
        self.member = nn.Sequential(nn.Linear(33, 32, bias=False), nn.SiLU(), nn.Linear(32, 64, bias=False))
        self.token = nn.Linear(96, D)
        self.component = nn.Linear(64, D, bias=False)
        self.status = nn.Linear(2, D, bias=False)
        self.position = nn.Linear(3, D, bias=False)
        self.role = nn.Embedding(8, D)
        nn.init.normal_(self.role.weight, std=.12)
        nn.init.normal_(self.status.weight, std=.15)
        self.register_buffer('roles', torch.tensor([0]*8 + [1, 2, 3, 3, 4, 5, 6, 7]), persistent=False)

    def forward(self, obs):
        identity = self.card(obs.card_id) + self.copy(self.card(obs.copy_id))
        attrs = obs.attributes.masked_fill(~obs.valid[..., None], 0)
        rows = self.token(torch.cat((identity, attrs), -1))
        members = self.member(obs.components.masked_fill(~obs.valid[:, :8, None, None], 0)).sum(2)
        rows = rows + F.pad(self.component(members), (0, 0, 0, 8))
        status = torch.stack(obs.visible_cards(), -1).to(rows.dtype)
        rows = rows + F.pad(self.status(status), (0, 0, 0, 8)) + self.role(self.roles).to(rows.dtype)
        located = (obs.valid & obs.located)[..., None]
        xy = obs.xy.masked_fill(~located, 0)
        pos = torch.cat((xy[..., :1] / 9, xy[..., 1:] / 16, located.float()), -1)
        return F.silu(rows + self.position(pos)).masked_fill(~obs.valid[..., None], 0)


def record_position(marks, dx, dy, *, unit=False):
    """True canonical position in tiles: rounded half-grid site plus the public offset."""
    cell = marks.site // 2 if unit else marks.site
    f = marks.features
    x = (cell % COLS).float() * .5 + f[..., dx]
    y = (cell // COLS).float() * .5 + f[..., dy]
    return torch.stack((x, y), -1)


def splat(pos, live, dtype):
    """Bilinear weights [N,K,576] onto action-cell centres (x+0.5, y+0.5).

    The four corners of a row are always distinct cells, so scatter_ is
    deterministic. Geometry is a constant: no gradient flows into positions.
    """
    pos = pos.detach()
    u = (pos[..., 0] - .5).clamp(0, 17)
    v = (pos[..., 1] - .5).clamp(0, 31)
    x0 = u.floor().clamp(max=16)
    y0 = v.floor().clamp(max=30)
    fx, fy = u - x0, v - y0
    base = (y0 * 18 + x0).long()
    index = torch.stack((base, base + 1, base + 18, base + 19), -1)
    weight = torch.stack(((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx), -1)
    weight = weight * live[..., None]
    out = torch.zeros((*pos.shape[:2], CELLS), dtype=dtype, device=pos.device)
    return out.scatter_(2, index, weight.to(dtype))


class Records(nn.Module):
    """Units become tokens. Processes, areas, traces, terrain and motion become one 32x18 canvas."""
    def __init__(self, width):
        super().__init__()
        self.entity = nn.Embedding(1536, 32, padding_idx=0)
        self.unit = nn.Sequential(nn.Linear(76, width), nn.SiLU(), nn.Linear(width, width))
        self.effect = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 16))
        self.trace = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 8))
        # process 16, area 16, trace 8, terrain and both deploy zones 3, motion 8, coordinates 2
        self.canvas = nn.Linear(53, GRID)
        y, x = torch.meshgrid(torch.arange(32), torch.arange(18), indexing='ij')
        self.register_buffer('coords', torch.stack((x / 8.5 - 1, y / 15.5 - 1), -1).float(), persistent=False)

    def _encode(self, marks, net):
        live = marks.kind != 0
        x = torch.cat((self.entity(marks.kind), marks.features.masked_fill(~live[..., None], 0)), -1)
        return net(x).masked_fill(~live[..., None], 0), live

    def forward(self, obs, motion):
        units = obs.units
        live = units.kind != 0
        pos = record_position(units, 1, 2, unit=True)
        layer = units.site % 2
        geo = torch.stack((pos[..., 0] / 9 - 1, pos[..., 1] / 16 - 1, (layer == 0).float(),
                           (layer == 1).float()), -1)
        x = torch.cat((self.entity(units.kind), units.features, geo), -1).masked_fill(~live[..., None], 0)
        tokens = self.unit(x).masked_fill(~live[..., None], 0)

        moving, moving_live = self._encode(obs.effects, self.effect)
        area, area_live = self._encode(obs.areas, self.effect)
        trace, trace_live = self._encode(obs.traces, self.trace)
        dtype = moving.dtype
        # Processes and traces: bilinear by true position. Areas: public cover at cell centres.
        w_moving = splat(record_position(obs.effects, 3, 4), moving_live, dtype)
        w_trace = splat(record_position(obs.traces, 1, 2), trace_live, dtype)
        n = len(live)
        centres = obs.cover.view(n, 65, COLS, -1)[:, 1::2, 1::2].flatten(1, 2).to(dtype)
        planes = torch.cat((w_moving.transpose(1, 2) @ moving, centres @ area,
                            w_trace.transpose(1, 2) @ trace,
                            obs.maps[:, 1::2, 1::2, :3].flatten(1, 2).to(dtype),
                            motion.flatten(1, 2).to(dtype),
                            self.coords.flatten(0, 1).expand(n, -1, -1).to(dtype)), -1)
        grid = self.canvas(planes).view(n, 32, 18, GRID)
        side = dict(moving=moving, moving_live=moving_live, area=area, area_live=area_live,
                    trace=trace, trace_live=trace_live)
        return tokens, pos, layer, grid, side
