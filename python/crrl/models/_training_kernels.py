"""FP32 pointwise operations for the CUDA training loop."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _row_sum(x, rows: tl.constexpr, width: tl.constexpr):
    # ATen reduces four adjacent values per lane for widths >= 128.
    if width >= 128:
        ac, bd = tl.split(tl.reshape(x, (rows, 32, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        return tl.sum(a + b + c + d, 1)
    else:
        return tl.sum(x, 1)


@triton.jit
def _rms(X, Y, R, DY, DX2, width: tl.constexpr, rows: tl.constexpr):
    block: tl.constexpr = 32 if width == 64 else min(128, width)
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, block)[None, :]
    offsets = i[:, None] * width + j
    x = tl.load(X + offsets)
    if width > block:
        tail = tl.load(X + offsets + block, j + block < width, 0.)
    if DY is None:
        squares = x * x
        if width > block:
            squares += tail * tail
        r = libdevice.rsqrt(_row_sum(squares, rows, width) * (1. / width) + 1.e-5)
        if R is not None:
            tl.store(R + i, r)
        tl.store(Y + offsets, x * r[:, None])
        if width > block:
            tl.store(Y + offsets + block, tail * r[:, None], j + block < width)
    else:
        r = tl.load(R + i)
        g = tl.load(DY + offsets)
        products = g * x
        if width > block:
            g_tail = tl.load(DY + offsets + block, j + block < width, 0.)
            products += g_tail * tail
        dr = _row_sum(products, rows, width)
        t = dr * (-.5) * (r * r * r) * (1. / width)
        tl.store(Y + offsets, g * r[:, None])
        tl.store(DX2 + offsets, (2. * x) * t[:, None])
        if width > block:
            tl.store(Y + offsets + block, g_tail * r[:, None], j + block < width)
            tl.store(DX2 + offsets + block, (2. * tail) * t[:, None], j + block < width)


def _normalize(x, r, g=None, second=None):
    width = x.size(-1)
    rows = 8 if width == 16 else 4
    y = torch.empty_like(x)
    _rms[(x.numel() // width // rows,)](x, y, r, g, second, width, rows, enable_fp_fusion=False)
    return y


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, squared_input):
        r = x.new_empty(x.numel() // x.size(-1))
        ctx.save_for_backward(x, r)
        return _normalize(x, r)

    @staticmethod
    def backward(ctx, g):
        x, r = ctx.saved_tensors
        second = torch.empty_like(x)
        return _normalize(x, r, g.contiguous(), second), second


def normalize(x):
    if torch.is_grad_enabled() and x.requires_grad:
        # Keep the two additions to an existing residual gradient in ATen order.
        return _RMS.apply(x, x)
    return _normalize(x, None)


@triton.jit
def _even_pool(X, Y, backward: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = (i // 576) % 32
    col = (i // 32) % 18
    if backward:
        a = tl.load(X + i, col > 0, 0.)
        b = tl.load(X + i + 32, col < 17, 0.)
        c = tl.load(X + i + 576, (row < 31) & (col > 0), 0.)
        d = tl.load(X + i + 608, (row < 31) & (col < 17), 0.)
        k = tl.where(row == 0, 1., .5)
        y = (a * k + c * .5) * .5 + (b * k + d * .5) * .5
    else:
        a = tl.load(X + i)
        b = tl.load(X + i - 32, col > 0, 0.)
        prev = i - tl.where(row == 0, 0, 576)
        c = tl.load(X + prev)
        d = tl.load(X + prev - 32, col > 0, 0.)
        u = (a + b) * .5
        v = (c + d) * .5
        y = tl.where(col == 0, 0., tl.where(row == 0, u, (u + v) * .5))
    tl.store(Y + i, y)


def _pool(x, backward):
    y = torch.empty_like(x)
    _even_pool[(x.numel() // 256,)](x, y, backward, enable_fp_fusion=False)
    return y


class EvenPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _pool(x, False)

    @staticmethod
    def backward(ctx, g):
        return _pool(g.contiguous(), True)


@triton.jit
def _swiglu(X, Y, G, width: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    offsets = i + (i // width) * width
    x = tl.load(X + offsets)
    up = tl.load(X + offsets + width)
    den = libdevice.exp(-x) + 1.
    v = tl.div_rn(x, den)
    if G is None:
        tl.store(Y + i, v * up)
    else:
        g = tl.load(G + i)
        s = tl.div_rn(tl.full((1024,), 1., tl.float32), den)
        tl.store(Y + offsets, g * up * s * tl.fma(x, 1. - s, 1.))
        tl.store(Y + offsets + width, g * v)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        width = x.size(-1) // 2
        y = x.new_empty((*x.shape[:-1], width))
        _swiglu[(y.numel() // 1024,)](x, y, None, width, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _swiglu[(g.numel() // 1024,)](x, dx, g.contiguous(), x.size(-1) // 2, enable_fp_fusion=False)
        return dx
