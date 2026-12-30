from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments import query_gradient


@pytest.fixture
def metal():
    if os.getenv("MFLUX_ATTENTION_GPU_TEST") != "1" or not mx.metal.is_available():
        pytest.skip("requires a leased Metal device")
    with mx.stream(mx.gpu):
        yield


@pytest.mark.parametrize("grid", [(0, 64), (64, -1), (True, 64), (1, 63), (4, 17), (4, 4, 4)])
def test_rejects_invalid_grid(grid):
    q = mx.zeros((2, 3, 64, 128))
    o = q.transpose(0, 2, 1, 3)
    with pytest.raises(ValueError):
        query_gradient.pack(q, o, q[..., 0], o, grid, paired=True)


@pytest.mark.parametrize("arg", range(4))
@pytest.mark.parametrize("change", ["channels", "dtype"])
def test_rejects_invalid_layout(arg, change):
    q = mx.zeros((2, 3, 64, 128))
    o = q.transpose(0, 2, 1, 3)
    args = [q, o, q[..., 0], o]
    args[arg] = args[arg][..., :16] if change == "channels" else args[arg].astype(mx.bfloat16)
    with pytest.raises(ValueError):
        query_gradient.pack(*args, (4, 16), paired=False)


def _sample(grid):
    rng = np.random.default_rng(704)
    rows = grid[0] * grid[1]
    return [rng.standard_normal((2, 3, rows, 128), dtype=np.float32) for _ in range(4)]


def _pack(inputs, grid, paired):
    q, o, lse, g = [mx.array(x) for x in inputs]
    return query_gradient.pack(q, o.swapaxes(1, 2), lse[..., 0], g.swapaxes(1, 2), grid, paired=paired)


def _gather(data, ids):
    return np.take_along_axis(data, ids[..., None], axis=2)


def _check_rows(rows, inputs, ids):
    q, o, lse, _ = inputs
    np.testing.assert_array_equal(np.asarray(rows.q), _gather(q, ids))
    np.testing.assert_array_equal(np.asarray(rows.output.swapaxes(1, 2)), _gather(o, ids))
    np.testing.assert_array_equal(np.asarray(rows.lse), _gather(lse, ids)[..., 0])


@pytest.mark.parametrize("grid", [(1, 64), (64, 3), (64, 52)])
def test_energy_preserves_order_and_zero_fills_omitted_queries(metal, grid):
    inputs = _sample(grid)
    q, _, _, g = inputs
    # Ensure distinct energies independent of summation order, with a
    # different subset of important positions for each image and head.
    order = np.random.default_rng(73).random(g.shape[:3]).argsort(axis=2).astype(np.float32)
    g.fill(0)
    g[..., 3] = order
    rows = _pack(inputs, grid, False)
    ids = np.sort(np.argsort(order, axis=2)[..., q.shape[2] // 2 :], axis=2)
    _check_rows(rows, inputs, ids)
    assert rows.key_operand is None and rows.value_operand is None
    np.testing.assert_array_equal(np.asarray(rows.grad.swapaxes(1, 2)), _gather(g, ids))
    dq = rows.expand(rows.q)
    np.testing.assert_array_equal(np.asarray(dq), np.where(order[..., None] < q.shape[2] // 2, 0, q))
    with pytest.raises(ValueError):
        rows.expand(rows.q.astype(mx.bfloat16))


@pytest.mark.parametrize("grid", [(1, 64), (64, 3), (64, 1), (64, 52)])
@pytest.mark.parametrize("factor", [1.0, 1e-13])
def test_pairs_match_independent_eigendecomposition(metal, grid, factor):
    inputs = _sample(grid)
    q, _, _, g = inputs
    g *= factor
    rows = _pack(inputs, grid, True)
    h, w = grid
    pairs = np.arange(h * w).reshape(h, w)
    if w % 2:
        pairs = pairs.reshape(h // 2, 2, w).swapaxes(1, 2)
    a, b = pairs.reshape(-1, 2).T
    values = np.stack((g[:, :, a], g[:, :, b]), axis=-2).astype(np.float64)
    gram = values @ values.swapaxes(-2, -1)
    ids = np.where(gram[..., 0, 0] >= gram[..., 1, 1], a, b)
    _check_rows(rows, inputs, ids)
    _, basis = np.linalg.eigh(gram)
    axis = basis[..., -1:]
    reference = (axis @ axis.swapaxes(-2, -1)) @ values
    # Use the lifted packed dO as a direct observation of the projection.
    expanded = np.asarray(rows.expand(rows.grad.swapaxes(1, 2)))
    actual = np.stack((expanded[:, :, a], expanded[:, :, b]), axis=-2)
    np.testing.assert_allclose(actual / factor, reference / factor, rtol=3e-4, atol=2e-4)
    assert rows.value_operand.dtype == rows.key_operand.dtype == mx.bfloat16
    exact_sum = mx.array(g[:, :, a] + g[:, :, b]).astype(mx.bfloat16)
    assert mx.array_equal(rows.value_operand.swapaxes(1, 2), exact_sum).item()
    coeff = np.asarray(rows.index)
    expected = mx.array(_gather(q, ids) * coeff.sum(axis=-1, keepdims=True)).astype(mx.bfloat16)
    assert mx.array_equal(rows.key_operand, expected).item()


@pytest.mark.parametrize("scale", [0.0, -1.0, 1.0, 2.0])
def test_zero_opposed_and_parallel_rows(metal, scale):
    inputs = _sample((1, 64))
    g = inputs[3]
    g.fill(0)
    g[:, :, 0::2, 0] = 1.0 if scale else 0.0
    g[:, :, 1::2, 0] = scale
    rows = _pack(inputs, (1, 64), True)
    lifted = rows.expand(rows.grad.swapaxes(1, 2))
    np.testing.assert_allclose(np.asarray(lifted), g, atol=1e-6)
    if scale in (-1.0, 0.0):
        assert mx.all(rows.value_operand == 0).item()
        assert mx.all(rows.key_operand == 0).item()


@pytest.mark.parametrize("grid, paired", [((4, 12), True), ((8, 0), False), ((1, 64), 1), ([8, 8], True)])
def test_reduction_validation(grid, paired):
    with pytest.raises(ValueError):
        query_gradient.Reduction(grid, paired)


def test_reduction_is_explicit_and_requires_the_fitted_device(monkeypatch):
    from mlx_experiments import attention, mixed_backward

    monkeypatch.setattr(mixed_backward, "use_m3_extended", lambda: False)
    q = mx.zeros((1, 1, 64, 128))
    spec = query_gradient.Reduction((1, 64), True)
    for mixed, heads in [(False, 0), (True, 1), (True, 0)]:
        with pytest.raises(ValueError, match="query reduction"):
            attention.fit_sdpa(q, q, q, 0.1, backward_heads=heads, mixed=mixed, query_reduction=spec)
    with pytest.raises(ValueError, match="masked"):
        attention.attention_backward_seq(q, q, q, q, q, q, 0.1, valid_keys=mx.array([4]), query_reduction=spec)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("grid", [(32, 32), (64, 17)])
def test_exact_subspace_and_cache_isolation(metal, paired, grid):
    """Identical pairs, or one nonzero gradient per pair, admit lossless row reduction."""
    from mlx_experiments import attention, mixed_backward

    if not mixed_backward.m3_tiles_available():
        pytest.skip("requires fitted M3 Ultra kernels")
    h, w = grid
    n = h * w
    keys = iter(mx.random.split(mx.random.key(432), 4))

    def random_rows(height, width):
        return mx.random.normal((4, 16, height, width, 128), key=next(keys))

    def repeat(x):
        return mx.repeat(x, 2, axis=3 if w % 2 == 0 else 2).reshape(4, 16, n, 128)

    half = (h, w // 2) if w % 2 == 0 else (h // 2, w)
    q = repeat(random_rows(*half))
    k, v = [random_rows(h, w).reshape(q.shape) for _ in range(2)]
    g = repeat(random_rows(*half))
    if not paired:
        g = mx.where((mx.arange(n) % 2 == 0)[None, None, :, None], g, 0)
    mx.eval(q, k, v, g)

    def evaluate(spec):
        def op(q, k, v):
            return attention.fit_sdpa(q, k, v, 128**-0.5, mixed=True, query_reduction=spec)

        routes = {}
        result = mixed_backward.gradient_step(
            lambda: mx.vjp(op, [q, k, v], [g]), m3_tiles=True, m3_extended=True, routes=routes,
        )
        mx.eval(result)
        assert routes.get("query_pairs", 0) == int(spec is not None and paired)
        assert routes.get("query_energy", 0) == int(spec is not None and not paired)
        return result

    (ref,), expected = evaluate(None)
    (got,), reduced = evaluate(query_gradient.Reduction(grid, paired))
    (again,), control = evaluate(None)
    assert mx.array_equal(got, ref).item() and mx.array_equal(again, ref).item()
    for dx, baseline, repeated in zip(reduced, expected, control, strict=True):
        assert dx.shape == q.shape and dx.dtype == mx.float32
        assert mx.array_equal(repeated, baseline).item()
        # K and V accumulate in a different order. Q retains the original row sum.
        relative = mx.sqrt(mx.sum(mx.square(dx - baseline)) / mx.sum(mx.square(baseline)))
        assert relative.item() < 2e-5
