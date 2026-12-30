"""Check odd edges and gradients against the explicit right/bottom pad."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_experiments.downsample_conv import downsample


def reference(x, conv):
    return conv(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))))


@pytest.mark.parametrize("shape", [(1, 16, 30, 8), (2, 17, 15, 8), (1, 2, 3, 8)])
@pytest.mark.parametrize("padding,bias", [(0, True), (1, False)])
def test_asymmetric_vjp(shape, padding, bias):
    conv = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=padding, bias=bias)
    x = mx.random.normal(shape, key=mx.random.key(7))
    cot = mx.random.normal(reference(x, conv).shape, key=mx.random.key(9))

    def run(fn):
        def f(a, w):
            conv.weight = w
            return fn(a, conv)

        weight = conv.weight
        try:
            y, (dx, dw) = mx.vjp(f, [x, weight], [cot])
            return y[0], dx, dw
        finally:
            conv.weight = weight

    for got, ref in zip(run(downsample), run(reference), strict=True):
        assert got.shape == ref.shape
        assert mx.allclose(got, ref, rtol=1e-5, atol=2e-5).item(), mx.max(mx.abs(got - ref)).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_cast_preserves_weights_and_edge_pixels(dtype):
    conv = nn.Conv2d(16, 16, kernel_size=3, stride=2)
    x = mx.arange(16 * 14 * 16).reshape(1, 16, 14, 16).transpose(0, 2, 1, 3).astype(dtype) / 4096
    expected = mx.conv2d(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))), conv.weight.astype(dtype), stride=2)
    y = downsample(x, conv, cast_weights=True)
    assert y.dtype == dtype
    assert mx.array_equal(y, expected + conv.bias.astype(dtype)).item()
    assert conv.weight.dtype == conv.bias.dtype == mx.float32


def test_custom_module_forward():
    class Wrapped(nn.Conv2d):
        def __call__(self, x):
            return super().__call__(x) * 2

    conv = Wrapped(4, 4, kernel_size=3, stride=2)
    x = mx.ones((1, 8, 8, 4))
    assert mx.array_equal(downsample(x, conv), reference(x, conv)).item()
    with pytest.raises(ValueError, match="custom"):
        downsample(x, conv, cast_weights=True)
