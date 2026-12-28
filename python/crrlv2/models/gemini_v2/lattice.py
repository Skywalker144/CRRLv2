"""Zero-loop vectorized 32x18 occupancy motion, bilinear splatting, dilated DW-ConvNeXt, and read-back."""
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames
from ..primitives import even_pool_2d
from .objects import RMSNorm


def _static_arena_geo() -> Tensor:
    """12-channel Z2-symmetric static arena geometry at 32x18 resolution."""
    row, col = np.mgrid[:32, :18].astype(np.float32)
    x, y = col - 8.5, (row + 0.5) / 32.0
    ax = np.abs(x) / 9.0
    river = ((row == 15) | (row == 16)).astype(np.float32)
    bridge = ((col == 3) | (col == 14)).astype(np.float32)

    def dist(dx, target):
        return np.sqrt((dx / 32.0) ** 2 + ((row + 0.5 - target) / 32.0) ** 2)

    geo = np.stack(
        (
            y,
            1.0 - y,
            ax,
            ax * ax,
            dist(np.abs(x) - 5.5, 6.5),
            dist(np.abs(x) - 5.5, 25.5),
            dist(x, 3.0),
            dist(x, 29.0),
            river * (1.0 - bridge),
            river * bridge,
            (row < 15).astype(np.float32),
            (row > 16).astype(np.float32),
        ),
        axis=0,
    )
    return torch.from_numpy(geo).unsqueeze(0)


def splat_weights_32x18(xy: Tensor, valid: Tensor) -> Tensor:
    """Separable bilinear splat weights [N, 576, K] mapping x in [-9,9], y in [0,32] to 32x18."""
    x, y = xy.float().unbind(dim=-1)
    col = torch.arange(18, device=x.device, dtype=torch.float32) - 8.5
    row = torch.arange(32, device=x.device, dtype=torch.float32) + 0.5
    wx = (1.0 - (x.unsqueeze(-1) - col).abs()).relu()
    wy = (1.0 - (y.unsqueeze(-1) - row).abs()).relu()
    on = valid & (x.abs() <= 9.001) & (y >= 0.0) & (y <= 32.001)
    wx = wx / wx.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    wy = wy / wy.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return ((wy * on.unsqueeze(-1)).unsqueeze(-1) * wx.unsqueeze(-2)).flatten(2).transpose(1, 2)


def causal_ema_scan(
    x: Tensor,
    prev_init: Tensor,
    fast_init: Tensor,
    slow_init: Tensor,
    ready_init: Tensor,
    reset_before: Tensor,
    visible: Tensor,
    *,
    alpha_fast: float = 0.5,
    alpha_slow: float = 0.875,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Zero-loop exact causal multi-scale EMA scan over [B, T, D] in FP32.

    Matches step-by-step T=1 recurrence across mid-chunk resets and blank (~visible) frames.
    Returns (d_prev, d_fast, d_slow, prev_next, fast_next, slow_next).
    """
    b, t = reset_before.shape
    xf = x.float().view(b, t, -1)
    d = xf.size(-1)
    p0 = prev_init.float().view(b, d)
    f0 = fast_init.float().view(b, d)
    s0 = slow_init.float().view(b, d)

    if t == 1:
        clear = reset_before[:, 0]
        vis = visible[:, 0]
        ready = ready_init & ~clear
        p = p0.masked_fill(clear[:, None], 0.0)
        f = f0.masked_fill(clear[:, None], 0.0)
        s = s0.masked_fill(clear[:, None], 0.0)
        cur = xf[:, 0]
        has_prev = (vis & ready)[:, None]
        dp = (cur - p).masked_fill(~has_prev, 0.0)
        df = (cur - f).masked_fill(~has_prev, 0.0)
        ds = (cur - s).masked_fill(~has_prev, 0.0)
        r1 = ready[:, None]
        nf = torch.where(r1, alpha_fast * f + (1.0 - alpha_fast) * cur, cur)
        ns = torch.where(r1, alpha_slow * s + (1.0 - alpha_slow) * cur, cur)
        p_next = torch.where(vis[:, None], cur, p)
        f_next = torch.where(vis[:, None], nf, f)
        s_next = torch.where(vis[:, None], ns, s)
        return (
            dp.view_as(x),
            df.view_as(x),
            ds.view_as(x),
            p_next.view_as(prev_init).clone(),
            f_next.view_as(fast_init).clone(),
            s_next.view_as(slow_init).clone(),
        )

    device = xf.device
    seg = reset_before.to(torch.int32).cumsum(dim=1)
    v_inc = visible.to(torch.int32)
    cum_v = v_inc.cumsum(dim=1)
    base = torch.where(reset_before, cum_v - v_inc, torch.zeros_like(cum_v)).cummax(dim=1).values
    ep_v = cum_v - base
    prev_v = ep_v - v_inc

    # Append a virtual query slot at index T to compute the final post-chunk state in the same bmm.
    seg_q = torch.cat((seg, seg[:, -1:]), dim=1)          # [B, T+1]
    prev_v_q = torch.cat((prev_v, ep_v[:, -1:]), dim=1)   # [B, T+1]
    use_init_q = ready_init[:, None] & (seg_q == 0)       # [B, T+1]

    q_idx = torch.arange(t + 1, device=device)[None, :, None]
    s_idx = torch.arange(t, device=device)[None, None, :]
    valid_pair = (s_idx < q_idx) & (seg_q[:, :, None] == seg[:, None, :]) & visible[:, None, :]
    gap = (prev_v_q[:, :, None] - ep_v[:, None, :]).clamp_min(0)
    use_init_s = ready_init[:, None] & (seg == 0)
    is_seed = visible & (ep_v == 1) & ~use_init_s

    def run_alpha(init_vec: Tensor, alpha: float) -> tuple[Tensor, Tensor]:
        if alpha == 0.0:
            w_init = (use_init_q & (prev_v_q == 0)).float()
            w_mat = (valid_pair & (gap == 0)).float()
        else:
            w_init = torch.where(use_init_q, alpha ** prev_v_q.float(), 0.0)
            decay = alpha ** gap.float()
            coeff = torch.where(is_seed[:, None, :], decay, (1.0 - alpha) * decay)
            w_mat = coeff.masked_fill(~valid_pair, 0.0)
        # The single-step path subtracts FP32 densities. Autocasting only the
        # history would make even a stationary object appear to move.
        with torch.autocast(device_type=xf.device.type, enabled=False):
            states = torch.bmm(w_mat, xf) + w_init[:, :, None] * init_vec[:, None, :]
        return states[:, :t], states[:, t]

    p_before, p_next = run_alpha(p0, 0.0)
    f_before, f_next = run_alpha(f0, alpha_fast)
    s_before, s_next = run_alpha(s0, alpha_slow)

    has_prev = (visible & (use_init_q[:, :t] | (prev_v > 0)))[:, :, None]
    dp = (xf - p_before).masked_fill(~has_prev, 0.0)
    df = (xf - f_before).masked_fill(~has_prev, 0.0)
    ds = (xf - s_before).masked_fill(~has_prev, 0.0)
    return (
        dp.reshape_as(x),
        df.reshape_as(x),
        ds.reshape_as(x),
        p_next.view_as(prev_init).clone(),
        f_next.view_as(fast_init).clone(),
        s_next.view_as(slow_init).clone(),
    )


class ChannelRMSNorm(nn.Module):
    """Per-pixel RMSNorm over channels of [N, C, H, W]."""
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=1, keepdim=True) + self.eps)
        return (y * self.weight.view(1, -1, 1, 1)).to(x.dtype)


class DilatedDWBlock(nn.Module):
    """Lightweight dilated depthwise 3x3 + 1x1 channel-mixing residual block on 32x18."""
    def __init__(self, channels: int = 64, dilation: int = 1, expand: int = 2):
        super().__init__()
        hidden = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, groups=channels)
        self.norm = ChannelRMSNorm(channels)
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1)
        with torch.no_grad():
            self.pw2.weight.mul_(0.5)
            self.pw2.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(self.dw(x))
        return x + self.pw2(F.silu(self.pw1(h)))


class SpatialLattice(nn.Module):
    """32x18 spatial bridge: no-grad occupancy motion + deterministic splat + dilated DW blocks + read-back."""
    def __init__(self, d_obj: int = 192, c_grid: int = 48, c_tile: int = 32):
        super().__init__()
        self.register_buffer('static_geo', _static_arena_geo(), persistent=False)

        self.obj_send = nn.Linear(d_obj, 24, bias=False)
        self.sem_send = nn.Linear(d_obj, 12, bias=False)
        self.trace_send = nn.Linear(32, 8, bias=False)

        # 24 (obj) + 12 (sem cmds) + 8 (traces) + 32 (occ + 3 diffs) + 15 (maps + static_geo) = 91
        self.grid_in = nn.Conv2d(91, c_grid, kernel_size=1)
        self.in_norm = ChannelRMSNorm(c_grid)
        self.blocks = nn.ModuleList([DilatedDWBlock(c_grid, dilation=d, expand=2) for d in (1, 2, 4)])
        self.out_norm = ChannelRMSNorm(c_grid)

        self.obj_read = nn.Sequential(
            nn.Linear(c_grid, d_obj),
            nn.SiLU(),
            nn.Linear(d_obj, d_obj, bias=False),
        )
        self.obj_post_norm = RMSNorm(d_obj)

        self.coarse_proj = nn.Linear(c_grid, d_obj)
        self.odd_tile = nn.Conv2d(c_grid, c_tile, kernel_size=1)
        self.even_tile = nn.Conv2d(c_grid, c_tile, kernel_size=1)
        with torch.no_grad():
            self.obj_read[2].weight.mul_(0.5)

    def forward(
        self,
        obs: BoardFrames,
        obj: Tensor,
        obj_xy: Tensor,
        obj_valid: Tensor,
        tr32: Tensor,
        tr32_xy: Tensor,
        tr32_valid: Tensor,
        sem_cmds: Tensor,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        n = len(obs.maps)
        dtype = obj.dtype

        # 1. No-grad vectorized multi-scale motion on exact pre-assignment 32x18 occupancy.
        with torch.no_grad():
            occ = obs.occupancy.float()
            dp, df, ds, occ_prev, occ_fast, occ_slow = causal_ema_scan(
                occ,
                state['occ_prev'],
                state['occ_fast'],
                state['occ_slow'],
                state['ready'],
                reset_before,
                visible,
            )
            motion = torch.cat((occ, dp, df, ds), dim=-1).permute(0, 3, 1, 2)  # [N, 32, 32, 18]

        # 2. Deterministic dense-bmm bilinear splat onto 32x18 (zero scatter_add_ atomics).
        w_obj = splat_weights_32x18(obj_xy, obj_valid).to(dtype)  # [N, 576, 64]
        obj_grid = torch.bmm(w_obj, self.obj_send(obj)).transpose(1, 2).unflatten(2, (32, 18))

        cmd_loc = obs.valid[:, 9:] & obs.located[:, 9:]
        cmd_xy = torch.stack((obs.xy[:, 9:, 0].float() - 9.0, obs.xy[:, 9:, 1].float()), dim=-1)
        w_cmd = splat_weights_32x18(cmd_xy, cmd_loc).to(dtype)  # [N, 576, 7]
        cmd_grid = torch.bmm(w_cmd, self.sem_send(sem_cmds)).transpose(1, 2).unflatten(2, (32, 18))

        w_tr = splat_weights_32x18(tr32_xy, tr32_valid).to(dtype)  # [N, 576, 32]
        tr_grid = torch.bmm(w_tr, self.trace_send(tr32.to(dtype))).transpose(1, 2).unflatten(2, (32, 18))

        maps_32 = obs.maps[:, 1::2, 1::2, :3].permute(0, 3, 1, 2).to(dtype)
        geo = self.static_geo.to(dtype).expand(n, -1, -1, -1)

        grid = torch.cat((obj_grid, cmd_grid, tr_grid, motion.to(dtype), maps_32, geo), dim=1)
        grid = F.silu(self.in_norm(self.grid_in(grid)))
        for block in self.blocks:
            grid = block(grid)
        grid = self.out_norm(grid)

        # 3. Read enriched spatial context back into every battlefield object.
        grid_seq = grid.flatten(2).transpose(1, 2)  # [N, 576, C]
        read = torch.bmm(w_obj.transpose(1, 2), grid_seq)  # [N, M, C]
        obj_out = self.obj_post_norm(obj + self.obj_read(read))
        obj_out = obj_out.masked_fill(~obj_valid.unsqueeze(-1), 0.0)

        # 4. Coarse 4x3 arena tokens and dual-phase odd/even placement maps.
        coarse = self.coarse_proj(F.avg_pool2d(grid, kernel_size=(8, 6)).flatten(2).transpose(1, 2))
        odd_map = self.odd_tile(grid).permute(0, 2, 3, 1).flatten(1, 2)
        even_raw = self.even_tile(grid).permute(0, 2, 3, 1)
        even_map = even_pool_2d(even_raw).flatten(1, 2)
        cells = torch.stack((odd_map, even_map), dim=1)  # [N, 2, 576, 32]

        occ_next = dict(occ_prev=occ_prev, occ_fast=occ_fast, occ_slow=occ_slow)
        return obj_out, coarse, cells, occ_next
