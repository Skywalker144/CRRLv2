"""Native NHWC lattice. Directional channel halves exchange under reflection."""
import torch
from torch.nn import functional as F

from .primitives import BF16, project, rms, z2_weight_conv3x3, z2_weight_linear
from .recurrent_state import choose, mirror_grid


def splat_weights(xy, valid):
    """Coordinates use Apex units (centered x and bottom-origin y), mass one per valid point."""
    x, y = xy.unbind(-1)
    col = torch.arange(18, device=x.device)-8.5
    row = torch.arange(32, device=y.device)+.5
    return _splat(x, y, valid, x[...,None]-col, y[...,None]-row)


def coarse_weights(xy, valid):
    """Two-tile cells. Use the same interpolation for placements and public targets."""
    x, y = xy.unbind(-1)
    col = torch.arange(9, device=x.device)-4.
    row = torch.arange(16, device=y.device)+.5
    return _splat(x, y, valid, .5*x[...,None]-col, .5*y[...,None]-row)


def _splat(x, y, valid, dx, dy):
    wx = (1-dx.abs()).relu()
    wy = (1-dy.abs()).relu()
    on = valid & (x.abs() <= 9.001) & (y >= 0) & (y <= 32.001)
    # Normalize separably, including the four edges of the arena.
    wx = wx/wx.sum(-1,True).clamp_min(1.e-6)
    wy = wy/wy.sum(-1,True).clamp_min(1.e-6)
    return ((wy*on[...,None])[...,None]*wx[...,None,:]).flatten(-2).transpose(1,2)


def echo_location(echo):
    slot, tile, _, _, _, even, _ = echo.unbind(-1)
    xy = torch.stack((tile%18-8.5-.5*even, tile//18+.5-.5*even), -1)
    return xy, (slot >= 1) & (slot <= 4)


def native_terrain(geo):
    # Undo the 2x2 packing of apex_deploy._geo, preserving all twelve features.
    geo = geo.view(16,9,2,2,12).permute(0,3,1,2,4).reshape(32,18,12)
    side = (torch.arange(18,device=geo.device)-8.5)/9
    return torch.cat((geo, side[None,:,None].expand(32,-1,1)), -1)


def expand_spatial(name, w):
    if name.endswith('/conv'):
        return z2_weight_conv3x3(w).permute(3,2,0,1)
    if name.endswith('/pair'):
        return z2_weight_linear(w)
    return w


def blocks(grid, p, mode):
    """No explicit patches. Autograd uses the native convolution backward too."""
    if grid.is_cuda and not torch.compiler.is_compiling() and not torch.are_deterministic_algorithms_enabled():
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            return _residuals(grid,p,mode)
    return _residuals(grid,p,mode)


def _residuals(x, p, mode):
    for dilation in (1,2,4):
        key = f'grid32/d{dilation}/'
        h, w = rms(x).permute(0,3,1,2), p[key+'conv']
        if mode == BF16 and x.is_cuda:
            h, w = h.bfloat16(), w.bfloat16()
        h = F.conv2d(h, w, padding=dilation, dilation=dilation).permute(0,2,3,1).float()
        x = x + .5*F.silu(h)
        x = x + .5*project(F.silu(project(rms(x), p[key+'up/pair'], mode)), p[key+'down/pair'], mode)
    return rms(x)


def differences(grid, valid, reset, state, ties=None):
    """Linear scan of only the 24-channel field. Blank delay frames do not seed motion."""
    prev, fast, slow, ready = state['g_prev'], state['g_ema_fast'], state['g_ema_slow'], state['g_init']
    history = []
    for t, current in enumerate(grid.unbind(1)):
        if ties is not None:
            current = choose(ties[:,t], .5*(current+mirror_grid(current)), current)
        active = valid[:,t]
        reuse = ready & ~reset[:,t] & active
        delta = torch.cat((current-prev,current-fast,current-slow), -1)
        delta = choose(reuse, delta, torch.zeros_like(delta))
        history.append(torch.cat((current,delta), -1))
        # Empty packets are protocol blanks, not zero-valued arena observations.
        prev = choose(active, current, torch.zeros_like(current))
        fast = choose(reuse, fast+.5*(current-fast), prev)
        slow = choose(reuse, slow+.125*(current-slow), prev)
        ready = active
    # Concatenate the left features of all four fields before the right ones.
    features = torch.stack(history,1).unflatten(-1,(4,2,-1)).transpose(-3,-2).flatten(-3)
    return features, dict(g_prev=prev, g_ema_fast=fast, g_ema_slow=slow, g_init=ready)
