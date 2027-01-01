"""Differentiable CR-Clean operations, FP32 master weights and reductions."""
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.util import find_spec

import torch
from torch.nn import functional as F

_kernels = ContextVar('training_kernels', default=None)


@contextmanager
def training_kernels(enabled):
    """Other toolchains retain native reduction and activation semantics."""
    kernels = None
    if (enabled and torch.__version__.startswith('2.12.') and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (12, 0) and find_spec('triton') is not None):
        import triton
        if triton.__version__.startswith('3.7.'):
            from . import _training_kernels as kernels
    token = _kernels.set(kernels)
    try:
        yield kernels
    finally:
        _kernels.reset(token)


def _fused(x):
    if not torch.compiler.is_compiling() and x.is_cuda and x.dtype == torch.float32 and x.is_contiguous():
        return _kernels.get()


def rms(x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    kernels = _fused(x)
    if (kernels is not None and x.size(-1) in (16, 32, 64, 128, 192, 256)
            and x.numel() >= 65536 and x.numel() % (8 * x.size(-1)) == 0):
        y = kernels.normalize(x)
    else:
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-5)
    return y if scale is None else y * scale


def swiglu(x):
    kernels = _fused(x)
    if kernels is not None and x.size(-1) % 2 == 0 and x.numel() >= 65536 and x.numel() % 2048 == 0:
        return kernels.SwiGLU.apply(x)
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


def even_pool_2d(x: torch.Tensor) -> torch.Tensor:
    kernels = _fused(x)
    if kernels is not None and x.shape[1:] == (32, 18, 32) and len(x):
        return kernels.EvenPool.apply(x)
    h = (x[:, :, :-1] + x[:, :, 1:]) * 0.5
    return F.pad(torch.cat((h[:, :1], (h[:, :-1] + h[:, 1:]) * 0.5), 1), (0, 0, 1, 0))


def _tanh_forward(u: torch.Tensor) -> torch.Tensor:
    e = torch.exp(-2.0 * u.abs().clamp_max(10.0))
    mag = (1.0 - e) / (1.0 + e)
    return torch.where(u < 0.0, -mag, mag)


def sym_sum_576(x: torch.Tensor) -> torch.Tensor:
    v = x.unflatten(-1, (32, 18))
    return ((v.sum(-1) + v.flip(-1).sum(-1)) * 0.5).sum(-1)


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


def attention(q, k, v, valid, heads, mode, bias=None):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)
    q, k, v = map(split, (q, k, v))
    logits = project(q, k.mT, mode) * (q.size(-1)**-.5)
    if bias is not None:
        logits = logits + bias
    prob = logits.masked_fill(~valid[:, None, None], -1.e9).softmax(-1)
    return project(prob, v, mode).transpose(1, 2).flatten(2)
