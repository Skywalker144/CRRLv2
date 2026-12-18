"""Differentiable CR-Clean operations, FP32 master weights and reductions."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .apex_deploy import (_rms as rms, _pool as even_pool_2d, _sym_sum_576 as sym_sum_576,
                          _smooth_tanh as _tanh_forward)

FP32 = 'fp32_reference'
BF16 = 'bf16_train'
COMPENSATED = 'bf16_compensated'


@contextmanager
def precision(mode):
    # Compiled cores and their AOT backward run inside the caller's precision scope.
    if torch.compiler.is_compiling():
        yield
        return
    if mode not in (FP32, BF16, COMPENSATED):
        raise ValueError(mode)
    if mode == COMPENSATED:
        # Follow the deployment runtime (including its cuDNN precision settings).
        with torch.autocast("cuda", enabled=False):
            yield
        return
    # Out-of-place BF16 matmul must not truncate partial sums or the output.
    backend = torch.backends.cuda.matmul
    old = backend.allow_tf32, torch.backends.cudnn.allow_tf32, backend.allow_bf16_reduced_precision_reduction
    try:
        backend.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        backend.allow_bf16_reduced_precision_reduction = False
        with torch.autocast('cuda', enabled=False):
            yield
    finally:
        backend.allow_tf32, torch.backends.cudnn.allow_tf32, backend.allow_bf16_reduced_precision_reduction = old


def _product(a, b):
    if not a.is_cuda:
        return a.float() @ b.float()
    if a.ndim == 2:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.bmm(a, b, out_dtype=torch.float32)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        a, b = x.bfloat16(), w.bfloat16()
        ctx.save_for_backward(a, b)
        return _product(a, b)

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        g = dy.bfloat16()
        with precision(BF16):
            return _product(g, b.mT), _product(a.mT, g)


def project(x, w, mode, *, compensate=False):
    if mode == FP32 or (mode == COMPENSATED and not compensate):
        # Match deployment matmul dispatch even when w.requires_grad enables the fold optimization.
        if x.ndim == 3 and w.ndim == 2 and x.stride(0) != x.size(1)*x.stride(1):
            return torch.bmm(x, w.expand(len(x), -1, -1))
        return x @ w
    if w.ndim == 2:
        a = x.reshape(-1, x.shape[-1])
        b = w
    else:
        a = x.flatten(0, -3)
        b = w.flatten(0, -3)
    if mode == COMPENSATED:
        ah, bh = a.bfloat16(), b.bfloat16()
        out = _product(ah, bh) + _product((a-ah.float()).bfloat16(), bh)
        out = out + _product(ah, (b-bh.float()).bfloat16())
    else:
        out = _Project.apply(a, b)
    return out.reshape(*x.shape[:-1], w.shape[-1])


def z2_weight_linear(w):
    return torch.cat((w, w.roll(w.shape[0]//2, 0)), 1)


def z2_weight_conv3x3(w):
    return torch.cat((w, w.roll(w.shape[2]//2, 2).flip(1)), 3)


def sym_weight_dw3x3(w):
    return torch.cat((w, w[:, :1]), 1)


def z2_rms(x, scale_half):
    return rms(x, scale_half.repeat(2))


def z2_linear(x, weight_half, mode=BF16):
    return project(x, z2_weight_linear(weight_half), mode)


def expand(key, w):
    if key == '4_heads/fine_sym_dw':
        return sym_weight_dw3x3(w).permute(3, 2, 0, 1)
    if key.startswith('2_grid/') and key.endswith('_half') and key != '2_grid/aux_spatial_half':
        if w.ndim == 1:
            return w.repeat(2)
        if w.ndim == 4:
            return z2_weight_conv3x3(w).permute(3, 2, 0, 1)
        if '_lb_' not in key:
            return z2_weight_linear(w)
    return w


class _RoundedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, dilation, groups):
        a, b = x.bfloat16(), w.bfloat16()
        ctx.save_for_backward(a, b)
        ctx.options = dict(padding=dilation, dilation=dilation, groups=groups)
        return F.conv2d(a.float(), b.float(), **ctx.options)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        g = dy.bfloat16().float()
        with precision(BF16):
            dx = torch.nn.grad.conv2d_input(x.shape, w.float(), g, **ctx.options)
            dw = torch.nn.grad.conv2d_weight(x.float(), w.shape, g, **ctx.options)
        return dx, dw, None, None


def conv(x, weight, mode, dilation=1, groups=1):
    if mode != BF16:
        return F.conv2d(x, weight, padding=dilation, dilation=dilation, groups=groups)
    if groups != 1:
        return _RoundedConv.apply(x, weight, dilation, groups)
    # im2col gives FP32 output and the same rounded backward as the matrix primitive.
    patch = F.unfold(x, 3, dilation=dilation, padding=dilation).transpose(1, 2)
    y = project(patch, weight.flatten(1).T, mode)
    return y.transpose(1, 2).reshape(len(x), -1, *x.shape[-2:])


class _SmoothTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _tanh_forward(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, g):
        y, = ctx.saved_tensors
        return g*(1-y*y).clamp_min(0)


smooth_tanh = _SmoothTanh.apply


def centered_soft_cap(logits, legal, cap, *, zloss_quad=True, zloss_thresh=4., penalty=True):
    def reduce(x):
        return sym_sum_576(x) if x.size(-1) == 576 else x.sum(-1)

    n = legal.sum(-1).clamp_min(1)
    x = logits.masked_fill(~legal, 0.)
    centered = (x - (reduce(x)/n)[..., None]).masked_fill(~legal, 0.)
    dummy = ~legal.any(-1, keepdim=True) & (torch.arange(x.size(-1), device=x.device) == 0)
    capped = (cap*smooth_tanh(centered/cap)).masked_fill(~(legal | dummy), -1e9)
    loss = None
    if penalty:
        z = 20 * F.relu(centered.abs()-zloss_thresh).square()
        if zloss_quad:
            z = z + centered.square()
        loss = reduce(z)/n
    return capped, loss


def attention(q, k, v, valid, heads, mode, bias=None):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)
    q, k, v = map(split, (q, k, v))
    logits = project(q, k.mT, mode) * (q.size(-1)**-.5)
    if bias is not None:
        logits = logits + bias
    prob = logits.masked_fill(~valid[:, None, None], -1.e9).softmax(-1)
    return project(prob, v, mode).transpose(1, 2).flatten(2)


def grid_block(b, p, lin, mode, ex):
    prefix = f'2_grid/ex{ex}_b0/'
    h = rms(b, p[prefix+'n1_half']).permute(0, 3, 1, 2)
    spatial = conv(h, p[prefix+'conv_half'], mode, dilation=1+ex)
    b = b + .5*F.silu(spatial.permute(0, 2, 3, 1))
    h = rms(b, p[prefix+'n2_half'])
    b = b + .5*lin(F.silu(lin(h, prefix+'gate_half'))*lin(h, prefix+'up_half'), prefix+'down_half')
    return lane_broadcast(b, p, lin, f'2_grid/ex{ex}_lb_')


def lane_broadcast(b, p, lin, k):
    def project(x, name):
        both = torch.stack((x, x.roll(x.size(-1) // 2, -1)), -2)
        return lin(both, k + name + "_half").flatten(-2)

    left, right = b.chunk(2, -1)
    m2 = 0.5 * (left.square().mean(-1, keepdim=True) + right.square().mean(-1, keepdim=True))
    h = b * torch.rsqrt(m2 + 1.0e-5) * p[k + "n_half"]
    bands = h.unflatten(1, (4, 4)).mean(2)
    flip = bands.flip(2).roll(bands.size(-1) // 2, -1)

    def mix(x, key):
        return (x[:, :, None] * p[k + key][None, :, :, None, None]).sum(1)

    both = mix(project(bands, "own"), "v4_same") + mix(project(flip, "opp"), "v4_opp")
    row = (0.5 * (h + h.flip(2))).mean(2, keepdim=True)
    return b + 0.30 * (both.repeat_interleave(4, 1) + project(row, "row"))
