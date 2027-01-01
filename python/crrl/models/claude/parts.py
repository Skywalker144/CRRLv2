"""Building blocks of the claude actor: records, lattice, entity attention, memory, planner."""
import torch
from torch import nn
from torch.nn import functional as F

D = 192          # token width, as rs_3m_gru
HEADS = 4
GRID = 64        # 32x18 lattice channels
FINE = 48        # half-grid placement features
MEMORY = 256     # GRU width
ROWS, COLS = 65, 37


def unit_norm(x):
    """Channel-only RMS normalisation with a near-zero floor. No batch or time mixing."""
    return F.rms_norm(x, (x.size(-1),), eps=1e-4).to(x.dtype)


def gather_rows(rows, index):
    return rows.gather(1, index[..., None].expand(-1, -1, rows.size(-1)))


def pool(x, mask):
    """Order-independent sum scaled by 1/sqrt(count), in FP32. Empty sets give zero."""
    count = mask.sum(1, keepdim=True).float().clamp_min(1)
    return x.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32) * count.rsqrt()


def sdpa(q, k, v, mask):
    """q [N,L,H,E], k/v [N,S,H,E]. mask is bool (True = attend) or an additive bias."""
    if mask.dtype != torch.bool:
        mask = mask.to(q.dtype)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                         attn_mask=mask)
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


# --------------------------------------------------------------------------- records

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


def unit_geometry(units):
    """True canonical position in tiles, from the borrowed half-grid site and its offset."""
    f = units.features
    cell = units.site // 2
    x = (cell % COLS).float() * .5 + f[..., 1]
    y = (cell // COLS).float() * .5 + f[..., 2]
    return torch.stack((x, y), -1), units.site % 2


class Records(nn.Module):
    """Encode every public record once. Units become tokens, effects and traces become planes."""
    def __init__(self):
        super().__init__()
        self.entity = nn.Embedding(1536, 32, padding_idx=0)
        self.unit = nn.Sequential(nn.Linear(76, D), nn.SiLU(), nn.Linear(D, D))
        self.effect = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 32))
        self.effect_skip = nn.Linear(32, 8, bias=False)
        self.trace = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 16))
        self.unit_paint = nn.Linear(D, 16, bias=False)
        self.stem = nn.Linear(2*16 + 32 + 32 + 16 + 5, 32)
        self.down = nn.Conv2d(FINE, GRID, 3, stride=2)

    def _encode(self, marks, net):
        live = marks.kind != 0
        x = torch.cat((self.entity(marks.kind), marks.features.masked_fill(~live[..., None], 0)), -1)
        return net(x).masked_fill(~live[..., None], 0)

    @staticmethod
    def _paint(site, values, live, cells):
        index = site.masked_fill(~live, 0)[..., None].expand_as(values)
        out = values.new_zeros(len(values), cells, values.size(-1))
        return out.scatter_add_(1, index, values.masked_fill(~live[..., None], 0))

    def forward(self, obs):
        units = obs.units
        live = units.kind != 0
        pos, layer = unit_geometry(units)
        geo = torch.stack((pos[..., 0] / 9 - 1, pos[..., 1] / 16 - 1, (layer == 0).float(),
                           (layer == 1).float()), -1)
        x = torch.cat((self.entity(units.kind), units.features, geo), -1).masked_fill(~live[..., None], 0)
        tokens = self.unit(x).masked_fill(~live[..., None], 0)

        moving = self._encode(obs.effects, self.effect)
        area = self._encode(obs.areas, self.effect)
        trace = self._encode(obs.traces, self.trace)
        cells = ROWS * COLS
        # Borrowed unit sites are unique within a layer; one site per unit.
        unit_plane = self._paint(units.site, self.unit_paint(tokens), live, 2*cells).view(-1, cells, 32)
        moving_plane = self._paint(obs.effects.site, moving, obs.effects.kind != 0, cells)
        area_plane = obs.cover.to(area.dtype) @ area
        trace_plane = self._paint(obs.traces.site, trace, obs.traces.kind != 0, cells)
        dtype = moving.dtype
        canvas = torch.cat((unit_plane.to(dtype), moving_plane, area_plane.to(dtype), trace_plane,
                            obs.maps.flatten(1, 2).to(dtype)), -1)
        # Effects keep 8 channels each past the shared projection (see BOARD.md).
        skip = torch.cat((self.effect_skip(moving_plane), self.effect_skip(area_plane.to(dtype))), -1)
        fine = torch.cat((F.silu(self.stem(canvas)), skip), -1).view(-1, ROWS, COLS, FINE)
        # 3x3 stride 2 without padding: output (y,x) is centred on half-grid (2y+1, 2x+1).
        grid = self.down(fine.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        side = dict(moving=moving, area=area, trace=trace)
        return tokens, pos, layer, grid, fine, side


def splat_matrix(pos, live):
    """Bilinear weights [N,K,576] from tile positions to the 32x18 action-cell centres."""
    u = (pos[..., 0] - .5).clamp(0, 17)
    v = (pos[..., 1] - .5).clamp(0, 31)
    x0 = u.floor().clamp(max=16)
    y0 = v.floor().clamp(max=30)
    fx, fy = u - x0, v - y0
    x0, y0 = x0.long(), y0.long()
    weights = 0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            cell = (y0 + dy) * 18 + x0 + dx
            weights = weights + F.one_hot(cell, 576).float() * (wy * wx)[..., None]
    return weights * live[..., None]


# --------------------------------------------------------------------------- entity stream

class PairBias(nn.Module):
    """Relative geometry between units, one additive bias per layer and head."""
    def __init__(self, layers):
        super().__init__()
        self.layers = layers
        self.proj = nn.Linear(5, layers * HEADS, bias=False)

    def forward(self, pos, layer, team, live):
        d = pos[:, :, None] - pos[:, None]
        dist = d.square().sum(-1).add(1e-6).sqrt()
        same_team = (team[:, :, None] == team[:, None]).float()
        same_layer = (layer[:, :, None] == layer[:, None]).float()
        f = torch.stack((d[..., 0] / 9, d[..., 1] / 16, dist / 18, same_team, same_layer), -1)
        bias = self.proj(f).float().permute(0, 3, 1, 2)            # [N, L*H, K, K]
        k = live.size(1)
        # Padding rows attend to themselves only, so no row is ever empty.
        allowed = live[:, None, None, :] | torch.eye(k, dtype=torch.bool, device=live.device)
        bias = bias.masked_fill(~allowed, -torch.inf)
        return bias.unflatten(1, (self.layers, HEADS)).unbind(1)


class EntityBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = Norm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.ff = SwiGLU(D, 384)

    def forward(self, x, bias, live):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, HEADS, D // HEADS)).unbind(2)
        x = x + .5 * self.out(sdpa(q, k, v, bias))
        x = x + .5 * self.ff(x)
        return x.masked_fill(~live[..., None], 0)


# --------------------------------------------------------------------------- lattice

class GridBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.dilation = dilation
        self.norm = Norm(GRID)
        self.conv = nn.Conv2d(GRID, GRID // 2, 3, padding=dilation, dilation=dilation, bias=False)
        self.expand = nn.Linear(GRID // 2, GRID, bias=False)
        self.ff = SwiGLU(GRID, GRID)

    def forward(self, x):
        h = self.conv(self.norm(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x + .5 * self.expand(F.silu(h))
        return x + .5 * self.ff(x)


class Lattice(nn.Module):
    """32x18 field fed by the stride-2 stem, entity splats and motion, read back by entities."""
    def __init__(self):
        super().__init__()
        self.send = nn.Linear(D, GRID, bias=False)
        self.motion = nn.Linear(8, GRID, bias=False)
        self.blocks = nn.Sequential(GridBlock(1), GridBlock(2), GridBlock(4))
        self.final = Norm(GRID)
        self.read = nn.Linear(GRID, D, bias=False)
        self.ff = SwiGLU(D, 384)
        self.ent_norm = Norm(D)
        self.coarse = nn.Linear(GRID, D)
        self.coarse_pos = nn.Parameter(torch.randn(12, D) * .02)

    def forward(self, grid, tokens, weights, motion, live):
        sent = weights.transpose(1, 2).to(tokens.dtype) @ self.send(tokens)
        grid = grid + sent.view_as(grid) + self.motion(motion.to(grid.dtype))
        grid = self.final(self.blocks(grid))
        read = weights.to(grid.dtype) @ grid.flatten(1, 2)
        tokens = tokens + self.read(read)
        tokens = self.ent_norm(tokens + .5 * self.ff(tokens)).masked_fill(~live[..., None], 0)
        coarse = grid.view(-1, 4, 8, 3, 6, GRID).mean((2, 4)).flatten(1, 2)
        return grid, tokens, self.coarse(coarse) + self.coarse_pos.to(grid.dtype)


# --------------------------------------------------------------------------- memory and planner

class Memory(nn.Module):
    """One FP32 GRU per seat. Inputs project straight to its gates; no intermediate bottleneck."""
    def __init__(self, width):
        super().__init__()
        self.norm = Norm(width)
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
    """Semantic rows talk to each other, then query entities and coarse lattice tokens."""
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
        x = x + .5 * self.out1(sdpa(q, k, v, valid[:, None, None, :]))
        q = self.query(self.norm2(x)).unflatten(-1, (HEADS, D // HEADS))
        x = x + .5 * self.out2(sdpa(q, key, value, bank_valid[:, None, None, :]))
        x = x + .5 * self.ff(x)
        return x.masked_fill(~valid[..., None], 0)
