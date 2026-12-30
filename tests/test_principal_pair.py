from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments import frozen_gemm, mixed_backward, ordered_embedding, principal_pair


def _step(fn, *args, **kwargs):
    return mixed_backward.gradient_step(fn, *args, m3_tiles=True, m3_extended=True, m3_principal=True, **kwargs)


def test_principal_scope_is_local_and_requires_extended_kernels(monkeypatch):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    with pytest.raises(ValueError, match="extended"):
        mixed_backward.gradient_step(lambda: None, m3_tiles=True, m3_principal=True)

    def check():
        assert mixed_backward.use_m3_extended()
        assert mixed_backward.use_m3_principal()
        assert not mixed_backward.gradient_step(mixed_backward.use_m3_principal, m3_tiles=True, m3_extended=True)
        assert mixed_backward.use_m3_principal()
        raise LookupError

    with pytest.raises(LookupError):
        _step(check)
    assert not mixed_backward.active() and not mixed_backward.use_m3_principal()


def test_principal_probe_failure_cannot_silently_downgrade(monkeypatch):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an M3"):
        mixed_backward.verify_m3_principal()

    def corrupt():
        raise ValueError("wrong gradient")

    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    monkeypatch.setattr(mixed_backward, "_probe_m3_principal", corrupt)
    with pytest.raises(RuntimeError, match="m3-principal.*wrong gradient"):
        mixed_backward.verify_m3_principal()


@pytest.mark.parametrize("shape", [(4, 1024, 2048), (4, 1, 48, 64, 8192), (4, 64, 64, 2048)])
def test_principal_dispatch_keeps_batch_axes(monkeypatch, shape):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    sentinel = object()
    monkeypatch.setattr(principal_pair, "weight_gradient", lambda a, b: sentinel)
    x = mx.broadcast_to(mx.array(0, mx.bfloat16), shape)
    h = mx.broadcast_to(mx.array(1, mx.bfloat16), (*shape[:-1], 2048))
    assert _step(frozen_gemm.mixed_weight_gradient, x, h) is sentinel


@pytest.mark.parametrize("shape", [(4, 7, 1024), (4, 8, 1023), (4, 0, 1024), (2, 1024)])
def test_principal_does_not_cross_an_image_boundary_or_read_short_vectors(shape):
    x = mx.zeros(shape, mx.bfloat16)
    with pytest.raises(ValueError, match="aligned"):
        principal_pair.operands(x, x)


def test_principal_falls_back_on_unmeasured_shapes_and_other_profiles(monkeypatch):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    monkeypatch.setattr(principal_pair, "weight_gradient", lambda *_: pytest.fail("unexpected approximation"))
    for shape in [(4, 15, 8), (2, 4, 8), (4, 4, 8)]:
        x = mx.arange(np.prod(shape).item(), dtype=mx.float32).reshape(shape).astype(mx.bfloat16)
        dy = mx.ones((*shape[:-1], 16), mx.bfloat16)
        result = _step(frozen_gemm.mixed_weight_gradient, x, dy)
        assert mx.array_equal(result, dy.reshape(-1, 16).T @ x.reshape(-1, 8)).item()
    x = mx.broadcast_to(mx.array(0, mx.bfloat16), (4, 1024, 2048))
    # Construct the lazy attention gradient without materializing a large CPU matmul.
    dense = mixed_backward.gradient_step(frozen_gemm.mixed_weight_gradient, x, x, m3_tiles=True, m3_extended=True)
    assert dense.shape == (2048, 2048)


def test_ordered_training_scope_is_local_and_requires_supported_hardware(monkeypatch):
    from mlx import nn

    layer = nn.Embedding(32128, 32)
    ids = mx.array([[0, 1, 0]], dtype=mx.int32)
    calls = []

    def probe(w, i):
        calls.append(w.shape)
        return w[i]

    monkeypatch.setattr(ordered_embedding, "_lookup", lambda: probe)

    @ordered_embedding.with_ordered_gradients
    def train():
        return ordered_embedding.lookup(layer, ids)

    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: False)
    assert mx.array_equal(train(), layer(ids)).item()
    assert not calls
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    train()
    assert calls == [(32128, 32)]

    @ordered_embedding.with_ordered_gradients
    def fail():
        train()
        ordered_embedding.lookup(layer, ids)
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        fail()
    assert len(calls) == 3
    ordered_embedding.lookup(layer, ids)
    assert len(calls) == 3


def test_ordered_lookup_preserves_embedding_overrides_and_other_widths(monkeypatch):
    from mlx import nn

    class Offset(nn.Embedding):
        def __call__(self, ids):
            return super().__call__(ids) + 1

    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    lookup = ordered_embedding.with_ordered_gradients(ordered_embedding.lookup)
    monkeypatch.setattr(ordered_embedding, "_lookup", lambda: pytest.fail("unexpected ordered lookup"))
    ids = mx.array([[0, 1, 0]], dtype=mx.int32)
    for cls in (nn.Embedding, Offset):
        layer = cls(9, 3)
        assert mx.array_equal(lookup(layer, ids), layer(ids)).item()
    offset = Offset(9, 3)
    offset.weight = mx.broadcast_to(mx.array(1.0), (32128, 1024))
    assert mx.all(lookup(offset, ids) == 2).item()


@pytest.fixture
def metal(monkeypatch):
    if os.getenv("MFLUX_ATTENTION_GPU_TEST") != "1":
        pytest.skip("requires a leased Metal device")
    previous = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        if not mixed_backward.m3_tiles_available():
            pytest.skip("requires the measured M3 Ultra build")
        monkeypatch.setattr(frozen_gemm, "ENABLED", True)
        yield
    finally:
        mx.set_default_device(previous)


def test_principal_probe_does_not_advance_noise(metal):
    state = [np.asarray(v).copy() for v in mx.random.state]
    mixed_backward.verify_m3_principal()
    assert not mixed_backward.active()
    for old, new in zip(state, mx.random.state, strict=True):
        np.testing.assert_array_equal(old, np.asarray(new))


@pytest.mark.parametrize(("k", "n"), [(2048, 2048), (2048, 6144), (8192, 2048), (2048, 8192)])
def test_principal_approximation_against_independent_svd(metal, k, n):
    rng = np.random.default_rng(44)
    x, h = [rng.normal(size=(4, 4, width)).astype(np.float32) for width in (k, n)]
    x[0, 0] = 0
    h[1, 1] = 0
    x[2, 1] *= 1e-4
    h[2, 1] *= 1e4
    x[3, 0] = x[3, 1]
    h[3, 0] = -h[3, 1]
    a, b = [mx.array(z).astype(mx.bfloat16) for z in (x, h)]
    reduced = mx.compile(principal_pair.operands)(a, b)
    u, v, p, q = [np.asarray(z.astype(mx.float32)).astype(np.float64) for z in (a, b, *reduced)]
    for left, right, approx_x, approx_h in zip(u.reshape(-1, 2, k), v.reshape(-1, 2, n), p, q, strict=True):
        # QR compresses this exact error calculation to a 3 by 3 matrix.
        x_basis = np.linalg.qr(np.vstack((left, approx_x)).T, mode="r")
        h_basis = np.linalg.qr(np.vstack((right, approx_h)).T, mode="r")
        target = h_basis[:, :2] @ x_basis[:, :2].T
        actual = np.outer(h_basis[:, 2], x_basis[:, 2])
        best_error = np.linalg.svd(target, compute_uv=False)[1]
        bound = best_error + 0.01 * np.linalg.norm(target) + 1e-7
        assert np.linalg.norm(target - actual) <= bound


@pytest.mark.parametrize("width", [32, 1024])
def test_ordered_lookup_changes_ids_inside_one_graph(metal, width):
    from mlx import nn

    layer = nn.Embedding(2, width)
    layer.weight = mx.broadcast_to(mx.array(1.0), (32128, width))
    ids = mx.array([3, -1, 0, 3, 5, -1, 3, 3, 3, 3, 3, 3, 3, 3], dtype=mx.int32)
    dy = mx.broadcast_to(mx.arange(ids.size, dtype=mx.float32)[:, None], (ids.size, width))

    @mx.compile
    def run(tokens, grad):
        return mx.vjp(lambda w: ordered_embedding._lookup()(w, tokens), [layer.weight], [grad])[1][0]

    for tokens in [ids, ids[::-1], ids]:
        result = run(tokens, dy)
        expected = np.zeros(32128)
        np.add.at(expected, np.asarray(tokens), np.arange(ids.size))
        assert mx.all(result == mx.array(expected.astype(np.float32))[:, None]).item()


def test_spatial_context_is_scoped_and_requires_the_principal_profile(monkeypatch):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    with pytest.raises(ValueError, match="principal"):
        mixed_backward.gradient_step(lambda: None, image_grid=(16, 64))
    for invalid in ((0, 32), (-32, 32), (1.5, 32), (True, 4), (4,)):
        with pytest.raises(ValueError, match="image_grid"):
            _step(lambda: None, image_grid=invalid)

    def nested():
        assert mixed_backward.spatial_grid() == (16, 64)
        assert _step(mixed_backward.spatial_grid) is None
        assert mixed_backward.spatial_grid() == (16, 64)
        raise LookupError

    with pytest.raises(LookupError):
        _step(nested, image_grid=(16, 64))
    assert mixed_backward.spatial_grid() is None and not mixed_backward.active()


@pytest.mark.parametrize("height,width", [(2, 6), (4, 7), (3, 8), (28, 64), (64, 49), (27, 64), (64, 64)])
def test_spatial_indices_match_the_image_layout(height, width):
    from mlx_experiments import spatial_projection

    across, rows, depth = spatial_projection._layout(height, width)
    assert depth == (2 if height % 2 == width % 2 == 0 else 1 if height % 2 else 4)
    first = np.arange(rows * depth)[:, None] * (4 * across) + np.arange(across) * (4 // depth)
    stride = across if depth == 4 else 1
    second = 2 if depth == 1 else 2 * across
    groups = first.ravel()[:, None] + [0, stride, second, second + stride]
    data = np.arange(4 * height * width).reshape(4, height // depth, depth, across, 4 // depth)
    np.testing.assert_array_equal(groups, data.swapaxes(2, 3).reshape(-1, 4))


def test_spatial_rejects_crossing_images_or_using_the_wrong_aspect():
    from mlx_experiments import spatial_projection

    def view(shape, dtype=mx.bfloat16):
        return mx.broadcast_to(mx.array(0, dtype=dtype), shape)

    for grid in ((0, 4), (3, 3), (3, 6), (-4, 4)):
        with pytest.raises(ValueError, match="whole four-token"):
            spatial_projection._layout(*grid)
    for shape in ((4, 2, 4, 1024), (3, 8, 1024), (4, 1, 2, 4, 1024), (4, 8, 996), (4, 12, 2048)):
        with pytest.raises(ValueError, match="four matching"):
            spatial_projection.operands(view(shape), view(shape), (4, 2))
    a = view((4, 8, 1024))
    for b in (view((4, 8, 1024), mx.float32), view((4, 1, 8, 1024))):
        with pytest.raises(ValueError, match="four matching"):
            spatial_projection.operands(a, b, (4, 2))


def test_spatial_probe_and_derivative_dispatch(metal):
    from mlx_experiments import spatial_projection

    state = [np.asarray(v).copy() for v in mx.random.state]
    mixed_backward.verify_m3_principal(spatial=True)
    for old, new in zip(state, mx.random.state, strict=True):
        np.testing.assert_array_equal(old, np.asarray(new))
    for height, width in [(32, 32), (16, 65), (17, 64)]:
        # Strided views exercise row-contiguous packing on all three orientations.
        x = mx.random.normal((4, width, height, 2048), key=mx.random.key(19)).astype(mx.bfloat16).swapaxes(1, 2)
        h = x[:, ::-1]
        grid = (height, width)
        eager = spatial_projection.operands(x, h, grid)
        compiled = mx.compile(lambda a, b: spatial_projection.operands(a, b, grid))(x, h)
        assert all(mx.array_equal(a, b).item() for a, b in zip(eager, compiled, strict=True))
        events = {}
        result = _step(frozen_gemm.mixed_weight_gradient, x, h, routes=events, image_grid=grid)
        if height * width % 64:
            assert not events
            expected = h.reshape(-1, 2048).T @ x.reshape(-1, 2048)
        else:
            assert events == {"principal_attention": 1, "spatial_projection": 1}
            expected = eager[1].T @ eager[0]
        assert mx.array_equal(result, expected).item()
