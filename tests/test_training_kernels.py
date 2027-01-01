"""Compare the exact training expressions, including residual accumulation."""
import pytest
import torch

from crrl.models.primitives import even_pool_2d, rms, swiglu, training_kernels


def _compare(x, fn, scale=None):
    def run(enabled):
        with training_kernels(enabled) as kernels:
            if enabled and kernels is None:
                pytest.skip('CUDA training kernels unavailable on this build')
            inputs = (x,) if scale is None else (x, scale)
            y = fn(*inputs)
            with torch.no_grad():
                assert torch.equal(y, fn(*inputs))
            return y, *torch.autograd.grad(y, inputs, torch.cos(y))

    expected = run(False)
    got = run(True)
    if scale is None:
        assert type(expected[0].grad_fn) is not type(got[0].grad_fn)
    for a, b in zip(expected, got, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize('width', [16, 32, 64, 128, 192, 256])
def test_rms_with_residual(width):
    x = torch.randn(4096, width, device='cuda')
    x[::19] = 0.
    scale = torch.randn(width, device='cuda', requires_grad=True)

    def residual(t, weight):
        h = t * 1.25
        return h + rms(h, weight)

    _compare(x.requires_grad_(), rms)
    _compare(x, residual, scale)


@pytest.mark.parametrize('width', [256, 384, 768])
def test_swiglu(width):
    _compare(torch.randn(512, 2 * width, device='cuda', requires_grad=True), swiglu)


def test_even_pool_edges():
    _compare(torch.randn(32, 32, 18, 32, device='cuda', requires_grad=True), even_pool_2d)


def test_native_for_unsupported_layouts():
    for x in (torch.randn(512, 160, device='cuda'), torch.randn(128, 1024, device='cuda').T,
              torch.randn(17, 32), torch.randn(512, 256, device='cuda', dtype=torch.float64)):
        with training_kernels(True):
            got = rms(x)
        assert torch.equal(got, rms(x))
