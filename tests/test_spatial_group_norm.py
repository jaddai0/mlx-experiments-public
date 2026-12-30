from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_experiments import spatial_group_norm as spatial


@pytest.fixture(autouse=True)
def _cpu(request):
    device = mx.default_device()
    if "metal" not in request.fixturenames:
        mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _strip_reference(x):
    grouped = x.reshape(x.shape[0], -1, 64, 32, x.shape[-1] // 32)
    mean = mx.mean(grouped, axis=(2, 4))
    centered = grouped - mean[:, :, None, :, None]
    return mean, mx.mean(mx.square(centered), axis=(2, 4))


@pytest.mark.parametrize("channels", (96, 128, 192, 256, 384, 512))
def test_combines_within_and_between_strip_variance_without_mixing_batch_or_groups(monkeypatch, channels):
    monkeypatch.setattr(spatial, "_strip_stats", _strip_reference)
    offsets = mx.arange(8, dtype=mx.float32).reshape(2, 4, 1, 1) * 12
    x = mx.random.normal((2, 4, 64, channels), key=mx.random.key(channels)) + offsets
    expected = nn.GroupNorm(32, channels, affine=False, pytorch_compatible=True)(x)
    assert mx.allclose(spatial._normalize(x, 1e-5), expected, atol=2e-5).item()


def test_cpu_and_irregular_shapes_retain_original_affine_behavior():
    layer = spatial.SpatialGroupNorm(32, 128, pytorch_compatible=True)
    layer.weight = mx.arange(128, dtype=mx.float32) / 128
    layer.bias = layer.weight[::-1]
    for width in (7, 8):
        x = mx.random.normal((2, 8, width, 128))
        expected = nn.GroupNorm._pytorch_compatible_group_norm(layer, x) * layer.weight + layer.bias
        assert mx.array_equal(layer(x), expected).item()


def test_local_and_reversible_conversion_preserves_parameters_and_freeze(monkeypatch):
    chosen = nn.GroupNorm(32, 128, pytorch_compatible=True)
    other = nn.GroupNorm(32, 128)
    model = nn.Sequential(chosen, other)
    model.freeze()
    weight = chosen.weight
    with monkeypatch.context() as patch:
        patch.setattr(mx, "default_device", lambda: mx.gpu)
        patch.setattr(mx.metal, "is_available", lambda: True)
        patch.setattr(spatial, "_probe_metal", lambda *_: (True, None))
        assert spatial.configure(model, True) == (1, None)
        assert type(chosen) is spatial.SpatialGroupNorm
        assert type(other) is nn.GroupNorm
        assert chosen.weight is weight and not chosen.trainable_parameters()
        patch.setattr(spatial, "_probe_metal", lambda *_: (False, "probe failed"))
        assert spatial.configure(model, True) == (0, "probe failed")
        assert type(chosen) is nn.GroupNorm
    assert spatial.configure(model, True) == (0, "Metal GPU required")
    assert chosen.weight is weight and not chosen.trainable_parameters()


def test_strip_vjp_matches_native_autodiff():
    x = mx.random.normal((2, 192, 128), key=mx.random.key(22))
    outputs = _strip_reference(x)
    cotangents = [mx.random.normal(y.shape, key=mx.random.key(i)) for i, y in enumerate(outputs)]
    _, expected = mx.vjp(_strip_reference, [x], cotangents)
    got = spatial._strip_stats_vjp([x], cotangents, outputs)
    assert mx.allclose(got, expected[0], atol=1e-6).item()


def test_irregular_shape_falls_back_on_gpu(monkeypatch):
    layer = spatial.SpatialGroupNorm(32, 128, affine=False, pytorch_compatible=True)
    x = mx.random.normal((1, 8, 7, 128))
    expected = nn.GroupNorm._pytorch_compatible_group_norm(layer, x)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(spatial, "_normalize", lambda *args: pytest.fail("invalid Metal shape"))
    assert mx.array_equal(layer(x), expected).item()
    assert (layer.metal_traces, layer.native_traces) == (0, 1)


@pytest.fixture
def metal():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires a leased Metal device")


@pytest.mark.parametrize("channels", (96, 128, 192, 256, 384, 512))
def test_compiled_metal_gradient(metal, channels):
    shape = (2, 16, 32, channels)
    x = mx.random.normal(shape, key=mx.random.key(20))
    dy = mx.random.normal(shape, key=mx.random.key(21))
    ref = nn.GroupNorm(32, channels, pytorch_compatible=True)
    opt = spatial.SpatialGroupNorm(32, channels, pytorch_compatible=True)
    expected, dref = mx.vjp(lambda z: ref(z), [x], [dy])
    actual, dopt = mx.vjp(mx.compile(lambda z: opt(z)), [x], [dy])
    assert mx.allclose(actual[0], expected[0], atol=1e-4).item()
    assert mx.allclose(dopt[0], dref[0], atol=1e-4).item()
    assert opt.metal_traces and not opt.native_traces


def test_metal_large_constant(metal):
    opt = spatial.SpatialGroupNorm(32, 128, pytorch_compatible=True, eps=1e-6)
    assert mx.max(mx.abs(opt(mx.full((1, 1024, 1024, 128), 10.1)))).item() == 0
    assert opt.metal_traces == 1


@pytest.mark.parametrize("offset,sigma", ((10, 1e-4), (100, 1e-3), (1000, 1e-2)))
def test_metal_low_contrast_and_outlier_against_float64(metal, offset, sigma):
    x = np.random.default_rng(5).normal(offset, sigma, (2, 32, 64, 128)).astype(np.float32)
    x[1] -= 2 * offset
    x[1, 0, 0, 0] += 100
    z = x.astype(np.float64).reshape(2, -1, 32, 4)
    z -= z.mean(axis=(1, 3), keepdims=True)
    ref = (z / np.sqrt((z * z).mean(axis=(1, 3), keepdims=True) + 1e-6)).reshape(x.shape)
    layer = spatial.SpatialGroupNorm(32, 128, affine=False, pytorch_compatible=True, eps=1e-6)
    actual = np.array(layer(mx.array(x)))
    np.testing.assert_allclose(actual, ref, atol=0.002, rtol=1e-4)
    assert layer.metal_traces == 1


def test_probe_only_needed_widths_and_reset_fusion(monkeypatch):
    seen = []
    layers = [nn.GroupNorm(32, c, pytorch_compatible=True) for c in (192, 96, 96, 384, 64)]
    model = nn.Sequential(*layers)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(spatial, "_probe_metal", lambda *args: (seen.append(args) is None, None))
    assert spatial.configure(model, True, fuse_silu=True) == (4, None)
    assert seen == [((96, 192, 384), True, mx.bfloat16)]
    assert all(layer.fuse_silu for layer in layers[:-1])
    assert type(layers[-1]) is nn.GroupNorm
    assert spatial.configure(model, True) == (4, None)
    assert not any(layer.fuse_silu for layer in layers[:-1])
    assert spatial.configure(model, False) == (0, None)
    assert all(type(layer) is nn.GroupNorm for layer in layers)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_silu_native_fallback_cpu_and_odd_shapes(dtype, monkeypatch):
    x = mx.random.normal((2, 8, 7, 96)).astype(dtype)
    layer = spatial.SpatialGroupNorm(32, 96, pytorch_compatible=True)
    layer._fuse_silu = True
    expected = nn.silu(layer(x.astype(mx.float32)).astype(dtype))
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(spatial, "_apply_silu", lambda *args: pytest.fail("unsupported layout"))
    assert mx.array_equal(spatial.norm_silu(layer, x, dtype), expected)
    assert layer.silu_traces == 0


@pytest.mark.parametrize("channels", [96, 128, 192, 256, 384, 512])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_silu_metal_strided_forward_and_gradients(metal, channels, dtype):
    layer = spatial.SpatialGroupNorm(32, channels, eps=1e-6, pytorch_compatible=True)
    layer._fuse_silu = True
    layer._activation_dtype_name = str(dtype)
    layer.weight = mx.random.uniform(low=0.5, high=1.5, shape=(channels,), key=mx.random.key(6)).astype(dtype)
    layer.bias = mx.random.normal((channels,), key=mx.random.key(7)).astype(dtype)
    x = mx.random.normal((2, channels, 8, 16), key=mx.random.key(8)).astype(dtype).transpose(0, 2, 3, 1)
    dy = mx.random.normal(x.shape, key=mx.random.key(9)).astype(x.dtype)

    def ref(x):
        return nn.silu(layer(x.astype(mx.float32)).astype(x.dtype))

    expected, gradients = mx.vjp(ref, [x], [dy])
    actual, fused_grads = mx.vjp(mx.compile(lambda x: spatial.norm_silu(layer, x, x.dtype)), [x], [dy])
    assert layer.silu_traces
    for left, right in ((expected[0], actual[0]), (gradients[0], fused_grads[0])):
        assert right.dtype == left.dtype and right.shape == left.shape
        assert mx.all(mx.isfinite(right))
        delta = (right.astype(mx.float32) - left) ** 2
        assert mx.mean(delta).sqrt().item() < 0.01


def test_silu_metal_handles_high_offsets_and_constants(metal):
    layer = spatial.SpatialGroupNorm(32, 96, eps=1e-6, pytorch_compatible=True)
    layer._fuse_silu = True
    layer.weight = mx.linspace(0.1, 2.1, 96)
    layer.bias = mx.linspace(-1.0, 2.0, 96)
    x = mx.full((2, 24, 16, 96), 1e5, dtype=mx.bfloat16)
    expected = nn.silu(layer.bias.astype(x.dtype))
    assert mx.array_equal(spatial.norm_silu(layer, x, x.dtype), mx.broadcast_to(expected, x.shape))
    assert layer.silu_traces == 1






def test_configured_module_remains_copyable(monkeypatch):
    from copy import deepcopy

    model = nn.Sequential(nn.GroupNorm(32, 128, pytorch_compatible=True))
    with monkeypatch.context() as patch:
        patch.setattr(mx, "default_device", lambda: mx.gpu)
        patch.setattr(mx.metal, "is_available", lambda: True)
        patch.setattr(spatial, "_probe_metal", lambda *_: (True, None))
        assert spatial.configure(model, True, fuse_silu=True, activation_dtype=mx.float16) == (1, None)
    duplicate = deepcopy(model)
    assert duplicate.layers[0].fuse_silu
    assert spatial.configure(duplicate, False) == (0, None)
    assert type(deepcopy(duplicate).layers[0]) is nn.GroupNorm
    assert model.layers[0].fuse_silu


@pytest.mark.parametrize("shape", [(2, 8, 7, 128), (2, 8, 16, 1024), (2, 2, 32, 128)])
def test_reflected_activation_cpu(shape):
    layer = nn.GroupNorm(32, shape[-1], pytorch_compatible=True)
    x = mx.random.normal(shape, key=mx.random.key(42))
    expected = np.pad(np.array(nn.silu(layer(x))), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    np.testing.assert_array_equal(np.array(spatial.norm_silu(layer, x, x.dtype, reflect=True)), expected)


@pytest.mark.parametrize("channels", [128, 256, 512, 1024])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_reflected_activation_and_backward_metal(metal, channels, dtype):
    layer = nn.GroupNorm(32, channels, eps=1e-6, pytorch_compatible=True)
    assert spatial.configure(layer, True, fuse_silu=True, activation_dtype=dtype) == (1, None)
    x = mx.random.normal((2, channels, 8, 16), key=mx.random.key(18)).astype(dtype).transpose(0, 2, 3, 1)
    dy = mx.random.normal((2, 10, 18, channels), key=mx.random.key(19)).astype(dtype)

    def separate(x):
        a = spatial.norm_silu(layer, x, dtype)
        a = mx.concatenate((a[:, 1:2], a, a[:, -2:-1]), axis=1)
        return mx.concatenate((a[:, :, 1:2], a, a[:, :, -2:-1]), axis=2)

    ref, grads = mx.vjp(separate, [x], [dy])
    out, fused = mx.vjp(mx.compile(lambda x: spatial.norm_silu(layer, x, dtype, reflect=True)), [x], [dy])
    assert layer.silu_traces == 2
    assert mx.array_equal(ref[0], out[0])
    assert mx.allclose(grads[0], fused[0], rtol=0.02, atol=0.01)


@pytest.mark.parametrize("reflect", [False, True])
def test_a_16_megapixel_image_fits_the_metal_grid(reflect):
    x = mx.zeros((1, 2304, 4096, 256), mx.float16)  # lazy: builds the dispatch, 2.4e9 elements, runs nothing
    stats = mx.zeros((1, 1, 32))
    y = spatial._activate(x, stats, stats, stats, mx.zeros((256,)), mx.zeros((256,)), reflect=reflect)
    assert y.shape == (1, 2304 + 2 * reflect, 4096 + 2 * reflect, 256)
