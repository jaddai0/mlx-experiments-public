from __future__ import annotations

import os

import mlx.core as mx
import pytest

from mlx_experiments import frozen_gemm, gelu_projection, mixed_backward, paired_gradient


@pytest.mark.parametrize(("grid", "expected"), [((4, 16), 1), ((64, 45), 45), ((4, 1), 1), ((1, 8), 1)])
def test_paired_derivatives_stay_in_the_image(grid, expected):
    h, w = grid
    x = mx.zeros((2, 1, h * w, 2048), dtype=mx.bfloat16)
    assert paired_gradient.stride(x, grid) == expected


@pytest.mark.parametrize(
    ("shape", "grid", "dtype"),
    [
        ((4, 16, 2048), (4, 4), mx.float32),
        ((4, 16, 1024), (4, 4), mx.bfloat16),
        ((4, 15, 2048), (3, 5), mx.bfloat16),
        ((4, 32, 2048), (4, 4), mx.bfloat16),
        ((4, 0, 8192), (0, 4), mx.bfloat16),
        ((0, 16, 8192), (4, 4), mx.bfloat16),
        ((16, 2048), (4, 4), mx.bfloat16),
        ((4, 16, 2048), (4.0, 4), mx.bfloat16),
        ((4, 16, 2048), (True, 16), mx.bfloat16),
    ],
)
def test_reject_incompatible_pairs_before_dispatch(shape, grid, dtype):
    with pytest.raises(ValueError):
        paired_gradient.pack(mx.zeros(shape, dtype=dtype), grid)


def test_reject_incompatible_weight_and_replay_before_dispatch():
    x = mx.zeros((2, 8, 2048), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        paired_gradient.input_gradient(x, mx.zeros((8192, 2048), dtype=mx.bfloat16), (2, 4))
    with pytest.raises(ValueError):
        gelu_projection.project(x, mx.zeros((2048, 8192), dtype=mx.bfloat16), pair_grid=(2, 4))


@pytest.fixture
def metal(monkeypatch):
    if os.getenv("MFLUX_ATTENTION_GPU_TEST") != "1":
        pytest.skip("requires a leased Metal device")
    previous = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        if not mixed_backward.m3_tiles_available():
            pytest.skip("requires the measured M3 Ultra build")
        monkeypatch.setattr(frozen_gemm, "NN_ENABLED", True)
        yield
    finally:
        mx.set_default_device(previous)


def _indices(grid):
    h, w = grid
    if w % 2 == 0:
        return mx.arange(h * w)
    return mx.arange(h * w).reshape(-1, 2, w).transpose(0, 2, 1).reshape(-1)


@pytest.mark.parametrize("grid", [(1, 34), (8, 16), (6, 9), (64, 45)])
def test_paired_gelu_preserves_each_hidden_value(metal, grid):
    h, w = grid
    k = iter(mx.random.split(mx.random.key(633), 4))
    order = mx.argsort(_indices(grid))
    # A different sign per adjacent row exercises both scale factors and the inverse permutation.
    a = mx.random.normal((2, h * w // 2, 2048), key=next(k)) * 1.0e-6
    x = mx.stack((a, -a), axis=2).reshape(2, h * w, 2048)[:, order].astype(mx.bfloat16)
    weight = (mx.random.normal((2048, 8192), key=next(k)) * 0.01).astype(mx.bfloat16)
    hidden = mx.random.normal((2, h * w, 8192), key=next(k))
    actual, activation = mx.compile(lambda a, b, c: gelu_projection.project(a, b, c, pair_grid=grid))(x, weight, hidden)
    expected, ref = gelu_projection.project(x, weight, hidden)
    assert mx.array_equal(activation, ref).item()
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("grid", [(8, 16), (6, 9), (2, 1)])
def test_paired_input_gradient_handles_opposition_and_zero(metal, grid):
    h, w = grid
    k1, k2 = mx.random.split(mx.random.key(634))
    a = mx.random.normal((2, h * w // 2, 8192), key=k1) * 1.0e-6
    b = mx.stack((a, -a), axis=2).reshape(2, h * w, 8192)[:, mx.argsort(_indices(grid))]
    x = mx.concatenate([b, mx.zeros_like(b)]).astype(mx.bfloat16)
    weight = (mx.random.normal((8192, 2048), key=k2) * 0.01).astype(mx.bfloat16)
    got = mx.compile(lambda u, v: paired_gradient.input_gradient(u, v, grid))(x, weight)
    assert got.shape == (4, h * w, 2048) and got.dtype == mx.float32
    expected = frozen_gemm.nn(x, weight, frozen_gemm.NN_TUNED, fp32=True)
    assert mx.allclose(got, expected, atol=2.0e-10, rtol=2.0e-5).item()


@pytest.mark.parametrize(("grid", "width"), [((4, 7), 2048), ((3, 8), 8192)])
def test_leading_direction_matches_independent_eigendecomposition(metal, grid, width):
    import numpy as np

    h, w = grid
    x = mx.random.normal((2, h * w, width), key=mx.random.key(814))
    # Use strided inputs and different row scales, including gradients small enough
    # for a naive discriminant in FP32 to underflow.
    scales = mx.linspace(0.15, 1.0, h * w)[:, None] * mx.array([1.0, 1.0e-16])[:, None, None]
    x = (x * scales).astype(mx.bfloat16)[:, ::-1]
    reduced, coeff, _ = paired_gradient.pack(x, grid)
    source = np.array(x.astype(mx.float32))[:, np.array(_indices(grid))].reshape(-1, 2, width).astype(np.float64)
    _, vectors = np.linalg.eigh(source @ source.transpose(0, 2, 1))
    vec = vectors[:, :, -1:]
    expected = vec @ (vec.transpose(0, 2, 1) @ source)
    actual = np.array(coeff)[:, :, None] * np.array(reduced.astype(mx.float32))[:, None, :]
    error = np.linalg.norm(actual - expected, axis=(1, 2)) / np.linalg.norm(expected, axis=(1, 2))
    assert np.all(error < 0.003)
