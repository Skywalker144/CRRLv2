"""Continuous bilinear spatial frontend, Z2-symmetric ConvNeXt pyramid, and U-Net decoder."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames, Marks


class RMSNorm(nn.Module):
    """Fused-friendly RMSNorm keeping FP32 master weights while matching BF16 autocast activations."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class ChannelRMSNorm(nn.Module):
    """Per-pixel RMSNorm over the channel axis of a [N, C, H, W] feature map."""
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(1, keepdim=True) + self.eps)
        return (y * self.weight.view(1, -1, 1, 1)).to(x.dtype)


class ConvNeXtBlock(nn.Module):
    """Exact-symmetry depthwise 5x5 ConvNeXt residual block."""
    def __init__(self, channels: int, expand: int = 2):
        super().__init__()
        hidden = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.norm = ChannelRMSNorm(channels)
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1)
        with torch.no_grad():
            self.pw2.weight.mul_(0.5)
            self.pw2.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.silu(self.pw1(h))
        return x + self.pw2(h)


def _bilinear_splat(
    x_half: Tensor,
    y_half: Tensor,
    values: Tensor,
    active: Tensor,
    *,
    layers: int = 1,
    layer_idx: Tensor | None = None,
) -> Tensor:
    """Bilinearly scatter continuous half-grid records onto a [N, 65, 37, layers*C] canvas.

    Uses FP32 accumulation so overlapping entities sum cleanly without cell-borrowing jitter.
    """
    n, k, c = values.shape
    x0 = x_half.floor().long().clamp(0, 35)
    y0 = y_half.floor().long().clamp(0, 63)
    fx = (x_half - x0.float()).clamp(0.0, 1.0)
    fy = (y_half - y0.float()).clamp(0.0, 1.0)

    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    weights = torch.cat((w00, w01, w10, w11), dim=1)
    mask = active.repeat(1, 4)
    weights = weights.masked_fill(~mask, 0.0)

    i00 = y0 * 37 + x0
    i01 = i00 + 1
    i10 = i00 + 37
    i11 = i10 + 1
    cell = torch.cat((i00, i01, i10, i11), dim=1)
    if layers > 1:
        assert layer_idx is not None
        cell = cell * layers + layer_idx.repeat(1, 4)
    cell = cell.masked_fill(~mask, 0)

    src = values.float().repeat(1, 4, 1) * weights.unsqueeze(-1)
    canvas = src.new_zeros((n, 65 * 37 * layers, c))
    canvas.scatter_add_(1, cell.unsqueeze(-1).expand_as(src), src)
    return canvas.view(n, 65, 37, layers * c)


def recover_unit_xy(units: Marks) -> tuple[Tensor, Tensor, Tensor]:
    """Recover exact continuous half-grid (x_half, y_half) and ground/air layer for units."""
    layer = units.site % 2
    col = (units.site // 2) % 37
    row = units.site // 74
    x_half = (col.float() + 2.0 * units.features[..., 1].float()).clamp(0.0, 36.0)
    y_half = (row.float() + 2.0 * units.features[..., 2].float()).clamp(0.0, 64.0)
    return x_half, y_half, layer


def recover_mark_xy(marks: Marks, *, dx_col: int, two_layer_site: bool = False) -> tuple[Tensor, Tensor]:
    """Recover exact continuous half-grid (x_half, y_half) for moving effects or traces."""
    site = marks.site // 2 if two_layer_site else marks.site
    col = site % 37
    row = site // 37
    x_half = (col.float() + 2.0 * marks.features[..., dx_col].float()).clamp(0.0, 36.0)
    y_half = (row.float() + 2.0 * marks.features[..., dx_col + 1].float()).clamp(0.0, 64.0)
    return x_half, y_half


class SpatialFrontend(nn.Module):
    """Continuous 65x37 splatting, multi-scale EMA spatial diff, and Z2-symmetric ConvNeXt pyramid."""
    def __init__(self):
        super().__init__()

        self.unit_mlp = nn.Sequential(nn.Linear(32 + 40, 48), nn.SiLU(), nn.Linear(48, 12))
        self.effect_mlp = nn.Sequential(nn.Linear(32 + 16, 32), nn.SiLU(), nn.Linear(32, 6))
        self.area_mlp = nn.Sequential(nn.Linear(32 + 16, 32), nn.SiLU(), nn.Linear(32, 6))
        self.trace_mlp = nn.Sequential(nn.Linear(32 + 16, 24), nn.SiLU(), nn.Linear(24, 4))

        # 65x37 -> 33x19 (exact Z2 symmetry: k=3, s=2, p=1)
        self.stem = nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1)
        self.stem_norm = ChannelRMSNorm(48)

        # Multi-scale spatial EMA motion tracker at 33x19 (24 channels)
        self.ema_proj = nn.Conv2d(48, 24, kernel_size=1)
        self.ema_norm = ChannelRMSNorm(72)
        self.ema_fuse = nn.Conv2d(72, 48, kernel_size=1, bias=False)
        with torch.no_grad():
            self.ema_fuse.weight.mul_(0.25)

        self.stage33 = ConvNeXtBlock(48, expand=2)

        # 33x19 -> 17x10 (exact Z2 symmetry: k=3, s=2, p=1)
        self.down17 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1)
        self.norm17 = ChannelRMSNorm(96)
        self.stage17_a = ConvNeXtBlock(96, expand=2)
        self.stage17_b = ConvNeXtBlock(96, expand=2)

        # 17x10 -> 9x5 (exact Z2 symmetry: k=(3,2), s=2, p=(1,0))
        self.down9 = nn.Conv2d(96, 192, kernel_size=(3, 2), stride=2, padding=(1, 0))
        self.norm9 = ChannelRMSNorm(192)
        self.board_pos = nn.Parameter(torch.randn(45, 192) * 0.02)

    def _build_canvas(self, obs: BoardFrames, entity_emb: nn.Embedding) -> Tensor:
        # Keep the small per-record MLPs independent of BF16 GEMM batch shape.
        # The subsequent EMA difference can amplify rounding on quiet frames.
        # Dense coverage, convolutions and attention retain their regular autocast.
        def encode(mlp, kind, features):
            with torch.autocast(device_type=features.device.type, enabled=False):
                return mlp(torch.cat((entity_emb(kind), features.float()), dim=-1))

        u = obs.units
        u_active = u.kind != 0
        u_feat = u.features.clone()
        # Zero raw borrowing offsets (dx, dy) before MLP; continuous coords are preserved via bilinear splat.
        u_feat[..., 1:3] = 0.0
        u_feat = u_feat.masked_fill(~u_active.unsqueeze(-1), 0.0)
        u_val = encode(self.unit_mlp, u.kind, u_feat)
        ux, uy, ulayer = recover_unit_xy(u)
        u_grid = _bilinear_splat(ux, uy, u_val, u_active, layers=2, layer_idx=ulayer)

        e = obs.effects
        e_active = e.kind != 0
        e_feat = e.features.clone()
        e_feat[..., 3:5] = 0.0
        e_feat = e_feat.masked_fill(~e_active.unsqueeze(-1), 0.0)
        e_val = encode(self.effect_mlp, e.kind, e_feat)
        ex, ey = recover_mark_xy(e, dx_col=3, two_layer_site=obs.areas is None)
        e_grid = _bilinear_splat(ex, ey, e_val, e_active)

        if obs.areas is not None and obs.cover is not None:
            a = obs.areas
            a_active = a.kind != 0
            a_feat = a.features.masked_fill(~a_active.unsqueeze(-1), 0.0)
            a_val = encode(self.area_mlp, a.kind, a_feat)
            a_val = a_val.masked_fill(~a_active.unsqueeze(-1), 0.0)
            a_grid = (obs.cover.float() @ a_val.float()).unflatten(1, (65, 37))
        else:
            a_grid = u_grid.new_zeros((len(obs.maps), 65, 37, 6))

        tr = obs.traces
        tr_active = tr.kind != 0
        tr_feat = tr.features.clone()
        tr_feat[..., 1:3] = 0.0
        tr_feat = tr_feat.masked_fill(~tr_active.unsqueeze(-1), 0.0)
        tr_val = encode(self.trace_mlp, tr.kind, tr_feat)
        trx, try_ = recover_mark_xy(tr, dx_col=1, two_layer_site=False)
        tr_grid = _bilinear_splat(trx, try_, tr_val, tr_active)

        # Public located anchors: last click (row 9), skills (rows 10:12), pending commands (rows 12:16).
        loc = obs.valid & obs.located
        sem_xy = (obs.xy.float() * 2.0)
        sem_x = sem_xy[..., 0].clamp(0.0, 36.0)
        sem_y = sem_xy[..., 1].clamp(0.0, 64.0)
        ones = obs.maps.new_ones((len(obs.maps), 7, 1), dtype=torch.float32)
        click_grid = _bilinear_splat(sem_x[:, 9:10], sem_y[:, 9:10], ones[:, :1], loc[:, 9:10])
        skill_grid = _bilinear_splat(sem_x[:, 10:12], sem_y[:, 10:12], ones[:, :2], loc[:, 10:12])
        pend_grid = _bilinear_splat(sem_x[:, 12:16], sem_y[:, 12:16], ones[:, :4], loc[:, 12:16])

        canvas = torch.cat(
            (u_grid, e_grid, a_grid, tr_grid, obs.maps.float(), click_grid, skill_grid, pend_grid),
            dim=-1,
        )
        return canvas.permute(0, 3, 1, 2).contiguous()

    def _ema_scan(
        self,
        ema_in: Tensor,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, t = reset_before.shape
        x = ema_in.float().unflatten(0, (b, t))
        prev = state['ema_prev']
        fast = state['ema_fast']
        slow = state['ema_slow']
        ready = state['ready']

        diffs = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            for step in range(t):
                clear = reset_before[:, step]
                clear4 = clear[:, None, None, None]
                prev = prev.masked_fill(clear4, 0.0)
                fast = fast.masked_fill(clear4, 0.0)
                slow = slow.masked_fill(clear4, 0.0)
                ready = ready & ~clear

                vis = visible[:, step]
                vis4 = vis[:, None, None, None]
                has_prev4 = (vis & ready)[:, None, None, None]
                cur = x[:, step]
                prev_f = prev.float()
                fast_f = fast.float()
                slow_f = slow.float()

                d_prev = (cur - prev_f).masked_fill(~has_prev4, 0.0)
                d_fast = (cur - fast_f).masked_fill(~has_prev4, 0.0)
                d_slow = (cur - slow_f).masked_fill(~has_prev4, 0.0)
                diffs.append(torch.cat((d_prev, d_fast, d_slow), dim=1))

                ready4 = ready[:, None, None, None]
                new_fast = torch.where(ready4, 0.65 * fast_f + 0.35 * cur, cur)
                new_slow = torch.where(ready4, 0.92 * slow_f + 0.08 * cur, cur)

                # Quantize state inside the scan so T=1 stepped and T=32 chunked match identically.
                prev = torch.where(vis4, cur.to(torch.bfloat16), prev)
                fast = torch.where(vis4, new_fast.to(torch.bfloat16), fast)
                slow = torch.where(vis4, new_slow.to(torch.bfloat16), slow)
                ready = ready | vis

        diff_feat = torch.stack(diffs, dim=1).flatten(0, 1)
        return diff_feat, prev.clone(), fast.clone(), slow.clone()

    def forward(
        self,
        obs: BoardFrames,
        entity_emb: nn.Embedding,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        canvas = self._build_canvas(obs, entity_emb)
        f33 = F.silu(self.stem_norm(self.stem(canvas)))

        ema_in = self.ema_proj(f33)
        diff_feat, ema_prev, ema_fast, ema_slow = self._ema_scan(ema_in, state, reset_before, visible)
        f33 = f33 + self.ema_fuse(self.ema_norm(diff_feat.to(f33.dtype)))
        s33 = self.stage33(f33)

        f17 = F.silu(self.norm17(self.down17(s33)))
        s17 = self.stage17_b(self.stage17_a(f17))

        f9 = F.silu(self.norm9(self.down9(s17)))
        board = f9.flatten(2).transpose(1, 2) + self.board_pos.to(f9.dtype)
        return board, s17, s33, dict(ema_prev=ema_prev, ema_fast=ema_fast, ema_slow=ema_slow)


class SpatialDecoder(nn.Module):
    """FiLM-conditioned symmetric U-Net decoder with dual-phase odd/even placement readouts."""
    def __init__(self):
        super().__init__()
        self.up17 = nn.ConvTranspose2d(192, 96, kernel_size=(3, 2), stride=2, padding=(1, 0))
        self.fuse17 = nn.Conv2d(192, 96, kernel_size=1)
        self.norm17 = ChannelRMSNorm(96)
        self.film17 = nn.Linear(192, 192)
        self.refine17 = nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96)

        self.up33 = nn.ConvTranspose2d(96, 48, kernel_size=3, stride=2, padding=1)
        self.fuse33 = nn.Conv2d(96, 48, kernel_size=1)
        self.norm33 = ChannelRMSNorm(48)
        self.film33 = nn.Linear(192, 96)
        self.refine33 = nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48)

        # Dual-phase readouts from 33x19 half-grid centers:
        # odd cells (2y+1, 2x+1) via exact 2x2 straddle; even intersections (2y, 2x) via interior 1x1.
        self.odd_read = nn.Conv2d(48, 32, kernel_size=2, stride=1, padding=0)
        self.even_read = nn.Conv2d(48, 32, kernel_size=1, stride=1, padding=0)

    def forward(self, board: Tensor, s17: Tensor, s33: Tensor, context: Tensor) -> Tensor:
        f9 = board.transpose(1, 2).unflatten(2, (9, 5))

        d17 = self.norm17(self.fuse17(torch.cat((self.up17(f9), s17), dim=1)))
        g17, b17 = self.film17(context).chunk(2, dim=-1)
        d17 = F.silu(d17 * (1.0 + 0.5 * g17.tanh()[:, :, None, None]) + 0.5 * b17[:, :, None, None])
        d17 = d17 + F.silu(self.refine17(d17))

        d33 = self.norm33(self.fuse33(torch.cat((self.up33(d17), s33), dim=1)))
        g33, b33 = self.film33(context).chunk(2, dim=-1)
        d33 = F.silu(d33 * (1.0 + 0.5 * g33.tanh()[:, :, None, None]) + 0.5 * b33[:, :, None, None])
        d33 = d33 + F.silu(self.refine33(d33))

        odd = self.odd_read(d33).permute(0, 2, 3, 1).flatten(1, 2)
        even = self.even_read(d33[:, :, 1:32, 1:18])
        even = F.pad(even, (1, 0, 1, 0)).permute(0, 2, 3, 1).flatten(1, 2)
        return torch.stack((odd, even), dim=1)
