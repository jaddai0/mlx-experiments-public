"""Isolation, eligibility and safe fallback of the full-weight training VJP."""

from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments import attention, frozen_gemm, mixed_backward


@pytest.fixture(autouse=True)
def _cpu():
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(before)


def test_scope_is_local_nested_and_recovers_after_an_exception():
    assert not mixed_backward.active()

    def inner():
        assert mixed_backward.active()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(mixed_backward.active).result()
        raise LookupError("broken trace")

    def outer():
        assert mixed_backward.active()
        with pytest.raises(LookupError, match="broken trace"):
            mixed_backward.gradient_step(inner)
        assert mixed_backward.active()
        return 42

    assert mixed_backward.gradient_step(outer) == 42
    assert not mixed_backward.active()


def test_cpu_keeps_original_operators_and_cannot_pass_the_metal_probe(monkeypatch):
    monkeypatch.setattr(frozen_gemm, "ENABLED", True)
    x = mx.ones((12, 64), dtype=mx.float32)
    w = mx.ones((128, 64), dtype=mx.bfloat16)
    q = mx.ones((1, 2, 12, 128), dtype=mx.float32)
    with pytest.raises(RuntimeError, match="Metal"):
        mixed_backward.verify()
    actual = mixed_backward.gradient_step(frozen_gemm.linear, x, w)
    assert mx.array_equal(actual, x @ w.T).item()
    native = mx.fast.scaled_dot_product_attention(q, q, q, scale=0.1)
    result = mixed_backward.gradient_step(lambda: attention.scaled_dot_product_attention(q, q, q, scale=0.1))
    assert mx.array_equal(native, result).item()


@pytest.mark.parametrize("reason", ["mask", "dtype", "tiny", "one-key", "width", "heads", "batch"])
def test_ineligible_calls_never_reach_the_new_attention_kernel(monkeypatch, reason):
    monkeypatch.setattr(attention, "fit_sdpa", lambda *a, **kw: pytest.fail("unexpected fast path"))
    q = mx.zeros((1, 2, 8 if reason == "tiny" else 16, 64 if reason == "width" else 128))
    k = mx.zeros((2 if reason == "batch" else 1, 1 if reason == "heads" else 2, 1 if reason == "one-key" else 16, q.shape[-1]))
    v = k.astype(mx.bfloat16) if reason == "dtype" else k
    mask = mx.ones((16, 16), dtype=mx.bool_) if reason == "mask" else None
    assert mixed_backward.attention_group(q, k, v, mask) is None


def test_projection_forward_stays_in_fp32_and_vjp_returns_primal_dtypes():
    keys = mx.random.split(mx.random.key(52), 3)
    x, w, dy = [mx.random.normal(shape, key=key) for shape, key in zip(((2, 3, 8), (16, 8), (2, 3, 16)), keys)]
    w = w.astype(mx.bfloat16)
    y, (dx, dw) = mx.vjp(frozen_gemm._linear_fn(mixed=True), [x, w], [dy])
    assert mx.array_equal(y[0], x @ w.T).item()
    assert dx.dtype == x.dtype and dw.dtype == w.dtype
    h = dy.astype(mx.bfloat16)
    assert mx.array_equal(dx, h.astype(mx.float32) @ w).item()
    expected = h.reshape(-1, 16).T @ x.astype(mx.bfloat16).reshape(-1, 8)
    assert mx.array_equal(dw, expected).item()

@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("shape", [(1, 2, 9, 1), (1, 3, 64, 65), (2, 2, 1025, 519), (1, 4, 3264, 3264)])
def test_metal_compiled_forward_and_all_three_gradients(shape, monkeypatch):
    mx.set_default_device(mx.gpu)
    batch, heads, queries, keys = shape
    state = list(mx.random.state)
    mixed_backward.verify()
    assert all(mx.array_equal(x, y).item() for x, y in zip(state, mx.random.state, strict=True))
    seeds = mx.random.split(mx.random.key(141), 4)
    q, k, v, g = [
        mx.random.normal((batch, n, heads, 128), key=seed).transpose(0, 2, 1, 3)
        for seed, n in zip(seeds, [queries, keys, keys, queries], strict=True)
    ]
    calls = []
    fit = attention.fit_sdpa

    def trace(*args, **kwargs):
        calls.append(kwargs["mixed"])
        return fit(*args, **kwargs)

    monkeypatch.setattr(attention, "fit_sdpa", trace)

    def vjp(q, k, v, g):
        def op(a, b, c):
            return attention.scaled_dot_product_attention(a, b, c, scale=128**-0.5)

        out, grads = mx.vjp(op, [q, k, v], [g])
        return [*out, *grads]

    ref = vjp(q, k, v, g)
    assert not calls
    routes = {}
    actual = mixed_backward.gradient_step(mx.compile(vjp), q, k, v, g, routes=routes)
    mx.eval(ref, actual)
    assert calls == ([True] if keys > 8 else [])
    assert routes == {("attention_mixed" if keys > 8 else "attention_native"): 1}
    assert mx.array_equal(ref[0], actual[0]).item()
    for x, y in zip(ref[1:], actual[1:], strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype == mx.float32
        relative = mx.sqrt(mx.sum((x - y) ** 2, axis=(2, 3)) / mx.maximum(mx.sum(x**2, axis=(2, 3)), 1e-15))
        assert mx.max(relative).item() < 0.01
    assert not mixed_backward.active()


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
def test_metal_mixed_gradient_gemms_retain_fp32_results(monkeypatch):
    mx.set_default_device(mx.gpu)
    monkeypatch.setattr(frozen_gemm, "ENABLED", True)
    monkeypatch.setattr(frozen_gemm, "NN_ENABLED", True)
    keys = mx.random.split(mx.random.key(152), 3)
    x = mx.random.normal((2, 129, 256), key=keys[0])
    w = mx.random.normal((512, 256), key=keys[1]).astype(mx.bfloat16)
    dy = mx.random.normal((2, 129, 512), key=keys[2])
    # The second half cancels most of the first. A BF16 result loses the
    # low bits of the remaining sum even when both inputs were exact.
    w = mx.concatenate([w[:256], -w[:256]], axis=0)
    dy = mx.concatenate([dy[..., :256], dy[..., :256] * 0.9921875], axis=-1)
    routes = {}
    fwd, (dx, _) = mixed_backward.gradient_step(mx.vjp, frozen_gemm.linear, [x, w], [dy], routes=routes)
    assert routes == {"projection_mixed": 1}
    assert mx.array_equal(fwd[0], x @ w.T).item()
    # Different Metal tiles sum partial products in a different order.
    # Use FP64 on the same rounded inputs as an independent reference.
    h = dy.astype(mx.bfloat16)
    expected = np.asarray(h.astype(mx.float32)).astype(np.float64) @ np.asarray(w.astype(mx.float32)).astype(np.float64)
    baseline = np.asarray(h.astype(mx.float32) @ w.astype(mx.float32))
    narrow = np.asarray((h @ w).astype(mx.float32))
    error = np.linalg.norm(np.asarray(dx) - expected)
    assert error <= 1.1 * np.linalg.norm(baseline - expected)
    assert error < 0.05 * np.linalg.norm(narrow - expected)
    assert not mx.array_equal(dx, dx.astype(mx.bfloat16).astype(mx.float32)).item()


def test_m3_training_tiles_require_measured_device_and_shapes(monkeypatch):
    assert not mixed_backward.use_m3_tiles()
    assert not mixed_backward.m3_tiles_available()
    assert not attention._large_mixed_tile(4, 16, 3264, 3264, 128)
    monkeypatch.setattr(mixed_backward, "use_m3_tiles", lambda: True)
    assert attention._large_mixed_tile(4, 16, 2304, 2304, 128)
    for length in (512, 589, 1024, 3264):
        assert attention._large_mixed_tile(4, 16, 3264, length, 128)
    for shape in ((1, 16, 3264, 512, 128), (4, 8, 3264, 512, 128), (4, 16, 3264, 512, 256),
                  (4, 16, 3264, 511, 128), (4, 16, 3264, 1025, 128), (4, 16, 3263, 512, 128)):
        assert not attention._large_mixed_tile(*shape)


def test_register_tile_requires_matching_wrapper_and_steel_scratch_layout(monkeypatch):
    # Simulate a wheel with a changed Steel header, even on a CPU-only runner.
    sources = attention._register_sources.__wrapped__
    monkeypatch.setattr(attention, "forward_header", lambda: "unchanged upstream header")
    assert sources() is None
    monkeypatch.setattr(attention, "forward_header", lambda: "bool reg = " + attention._REGISTER_GUARD)
    header, body = sources()
    assert header == "bool reg = true" and "bool q_in_registers = true;" in body
    monkeypatch.setattr(attention, "FWD_BODY", "new wrapper")
    assert sources() is None


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("length,keys", [(3264, 3264), (3264, 589), (2304, 703), (2304, 2304), (2304, 512), (2304, 1023), (2304, 1024)])
def test_metal_mixed_tiles_keep_forward_lse_and_all_gradients(length, keys):
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    assert attention._register_sources() is not None
    seeds = mx.random.split(mx.random.key(246), 4)
    q, k, v, g = [
        mx.random.normal(shape, key=seed)
        for seed, shape in zip(seeds, [(4, 16, length, 128), (4, 16, keys, 128),
                                      (4, keys, 16, 128), (4, length, 16, 128)], strict=True)
    ]

    def compare(enabled):
        routes = {}

        def step(q, k, v, g):
            scale = 128**-0.5
            out, lse = attention.attention_forward_seq(q, k, v, scale, mixed=True)
            return [out, lse, *attention.attention_backward_seq(q, k, v, out, lse, g, scale)]

        results = mixed_backward.gradient_step(mx.compile(step), q, k, v, g, routes=routes, m3_tiles=enabled)
        mx.eval(results)
        expected = {"attention_register_q": 1, "attention_wide_vjp": 1} if enabled else {}
        assert routes == expected
        return results

    for ref, result in zip(compare(False), compare(True), strict=True):
        assert ref.dtype == result.dtype == mx.float32
        assert mx.array_equal(ref, result).item()


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("length,k,n", [(3264, 2048, 8192), (3264, 8192, 2048), (2304, 2048, 8192)])
def test_metal_tiled_projection_weight_grad_matches_mlx(length, k, n):
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    seeds = mx.random.split(mx.random.key(247), 3)
    x = mx.random.normal((4, length, k), key=seeds[0])
    w = mx.zeros((n, k), dtype=mx.bfloat16)
    dy = mx.random.normal((4, length, n), key=seeds[1])
    routes = {}
    _, (_, dw) = mixed_backward.gradient_step(
        mx.vjp, frozen_gemm._linear_fn(mixed=True), [x, w], [dy], routes=routes, m3_tiles=True
    )
    baseline = dy.astype(mx.bfloat16).reshape(-1, n).T @ x.astype(mx.bfloat16).reshape(-1, k)
    assert routes == ({"projection_tiled_dw": 1} if length == 3264 else {})
    assert dw.dtype == w.dtype
    assert mx.array_equal(dw, baseline).item()


def test_m3_tiles_require_explicit_opt_in_and_survive_nested_calls(monkeypatch):
    with pytest.raises(RuntimeError, match="M3 Ultra"):
        mixed_backward.verify_m3_tiles()
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)

    def check():
        assert mixed_backward.use_m3_tiles()
        assert not mixed_backward.gradient_step(mixed_backward.use_m3_tiles)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(mixed_backward.use_m3_tiles).result()
        assert mixed_backward.use_m3_tiles()
        raise LookupError("test")

    with pytest.raises(LookupError):
        mixed_backward.gradient_step(check, m3_tiles=True)
    assert not mixed_backward.use_m3_tiles()
    assert not mixed_backward.gradient_step(mixed_backward.use_m3_tiles)


def test_m3_tiles_report_kernel_build_failure_at_setup(monkeypatch):
    def fail():
        raise RuntimeError("Metal compile error")

    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    monkeypatch.setattr(mixed_backward, "_probe_m3_tiles", fail)
    with pytest.raises(RuntimeError, match="--full-ft-m3-tiles.*Metal compile error"):
        mixed_backward.verify_m3_tiles()


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
def test_metal_specialized_startup_probes_preserve_rng():
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    state = list(mx.random.state)
    mixed_backward.verify_m3_tiles()
    assert all(mx.array_equal(x, y).item() for x, y in zip(state, mx.random.state, strict=True))
    assert not mixed_backward.use_m3_tiles()


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("mode", ["grouped", "implicit_zeros"])
@pytest.mark.parametrize("extended", [False, True])
def test_metal_m3_compiled_partial_routes_and_cache_hits(mode, extended):
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    length = 2688 if extended else 2304
    seeds = mx.random.split(mx.random.key(321), 4)
    q, k, v, g = [
        mx.random.normal((4, 16, width, 128), key=seed)
        for seed, width in zip(seeds, [length, 512, 512, length], strict=True)
    ]

    def run(q, k, v, g):
        def op(q, k, v):
            if mode == "grouped":
                return attention.fit_sdpa(q, k, v, 128**-0.5, backward_heads=8, mixed=True)
            return attention.zero_padded_sdpa(q, k, v, scale=128**-0.5, full_width=576)

        out, grads = mx.vjp(op, [q, k, v], [g])
        return [*out, *grads]

    compiled = mx.compile(run)
    for first, grad in ((True, g), (False, -g)):
        expected = mixed_backward.gradient_step(run, q, k, v, grad)
        routes = {}
        got = mixed_backward.gradient_step(compiled, q, k, v, grad, m3_tiles=True, m3_extended=extended, routes=routes)
        assert all(mx.array_equal(x, y).item() for x, y in zip(expected, got, strict=True))
        if not first:
            assert not routes
        elif mode == "grouped":
            assert routes == {"attention_register_q": 1}
        else:
            assert routes == {"attention_mixed": 1, "attention_mixed_zero_tail": 1, "attention_wide_vjp": 1}


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("extended", [False, True])
def test_metal_m3_weight_grad_cancellation_and_bf16_ties(extended):
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    # A cancellation followed by values just below, on and above a BF16 tie.
    x = mx.ones((13056, 2048))
    step = mx.tile(mx.array([127.0, 128.0, 129.0, 130.0]) / 32768, 2048)
    dy = mx.stack([mx.full((8192,), 64.0), mx.full((8192,), -64.0), mx.ones((8192,)), step])
    dy = mx.pad(dy, ((0, 13056 - 4), (0, 0)))
    w = mx.zeros((8192, 2048), dtype=mx.bfloat16)
    routes = {}
    _, (_, dw) = mixed_backward.gradient_step(
        mx.vjp, frozen_gemm._linear_fn(mixed=True), [x.reshape(4, 3264, -1), w], [dy.reshape(4, 3264, -1)],
        m3_tiles=True, m3_extended=extended, routes=routes,
    )
    assert routes == ({"projection_tw": 1, "projection_direct_dw": 1} if extended else {"projection_tiled_dw": 1})
    assert mx.array_equal(dw, dy.astype(mx.bfloat16).T @ x.astype(mx.bfloat16)).item()
    assert mx.array_equal(dw[:, 0], (1.0 + step).astype(mx.bfloat16)).item()


def test_extended_m3_schedule_is_scoped_and_limits_attention_to_aligned_shapes(monkeypatch):
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)

    def check():
        assert mixed_backward.use_m3_extended()
        assert mixed_backward.use_m3_tiles()
        assert not mixed_backward.gradient_step(mixed_backward.use_m3_extended, m3_tiles=True)
        assert mixed_backward.use_m3_extended()
        for n in range(1024, 4097, 64):
            assert attention._large_mixed_tile(4, 16, n, n, 128)
        for n in (960, 1025, 2047, 4097, 4160):
            assert not attention._large_mixed_tile(4, 16, n, n, 128)
        assert not attention._large_mixed_tile(2, 16, 3072, 3072, 128)
        assert not attention._large_mixed_tile(4, 16, 3072, 513, 64)
        assert not attention._large_mixed_tile(4, 16, 3072, 511, 128)
        assert not attention._large_mixed_tile(4, 16, 3072, 1025, 128)

    with pytest.raises(ValueError, match="require M3 tiles"):
        mixed_backward.gradient_step(check, m3_extended=True)
    mixed_backward.gradient_step(check, m3_tiles=True, m3_extended=True)
    assert not mixed_backward.gradient_step(attention._large_mixed_tile, 4, 16, 3072, 3072, 128, m3_tiles=True)
    assert not mixed_backward.use_m3_extended()

def test_fp16_attention_is_scoped_and_separate_from_compression(monkeypatch):
    mb = mixed_backward
    opts = dict(m3_tiles=True, m3_extended=True, m3_fp16_attention=True)
    monkeypatch.setattr(mb, "m3_tiles_available", lambda: True)

    def outer():
        assert mb.use_m3_fp16_attention() and not mb.use_m3_compressed()
        assert not mb.gradient_step(mb.use_m3_fp16_attention, m3_tiles=True, m3_extended=True)
        assert mb.use_m3_fp16_attention()
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        mb.gradient_step(outer, **opts)
    assert not mb.active() and not mb.use_m3_fp16_attention()
    for bad in (True, 1, "False", None):
        with pytest.raises(ValueError, match="m3_fp16_attention"):
            mb.gradient_step(outer, m3_fp16_attention=bad)
    monkeypatch.setattr(mb, "m3_tiles_available", lambda: False)
    assert not mb.gradient_step(mb.use_m3_fp16_attention, **opts)
    with pytest.raises(RuntimeError, match="M3 Ultra"):
        mb.verify_m3_fp16_attention()


def test_fp16_attention_declines_unknown_steel_output(monkeypatch):
    original = attention.forward_header()
    assert "device T* O," in original
    monkeypatch.setattr(attention, "forward_header", lambda: original.replace("device T* O,", "device T* dest,"))
    uncached = attention._register_sources.__wrapped__
    assert uncached() is not None and uncached(fp16_qkv=True) is None


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
def test_metal_fp16_attention_startup_keeps_rng_and_checks_tiny_gradients():
    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    state = list(mx.random.state)
    mixed_backward.verify_m3_fp16_attention()
    assert all(mx.array_equal(x, y).item() for x, y in zip(state, mx.random.state, strict=True))


@pytest.mark.skipif(
    __import__("os").environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="shared GPU lease required"
)
@pytest.mark.parametrize("length,keys,mode", [(1088, 1088, "pairs"), (1024, 589, "cross"), (1024, 593, "group"), (960, 960, "short")])
def test_metal_fp16_attention_compiled_dispatch_and_isolation(length, keys, mode):
    from mlx_experiments import query_gradient

    mx.set_default_device(mx.gpu)
    if not mixed_backward.m3_tiles_available():
        pytest.skip("M3 Ultra tile specialization")
    args = dict(m3_tiles=True, m3_extended=True)
    spec = query_gradient.Reduction((32, 34), paired=True) if mode == "pairs" else None
    group = 8 if mode == "group" else 0
    data = [
        mx.random.normal((4, 16, n, 128), key=mx.random.key(1234 + i))
        for i, n in enumerate((length, keys, keys, length))
    ]
    data[-1] = data[-1] * 2.0**-28

    def run(q, k, v, g):
        def op(x, y, z):
            return attention.fit_sdpa(x, y, z, 128**-0.5, mixed=True, backward_heads=group, query_reduction=spec)

        (out,), grads = mx.vjp(op, [q, k, v], [g])
        return [out, *grads]

    expected = mixed_backward.gradient_step(run, *data, **args)
    routes = {}
    compiled = mx.compile(run)
    result = mixed_backward.gradient_step(compiled, *data, routes=routes, m3_fp16_attention=True, **args)
    mx.eval(result, expected)
    selected = mode in ("pairs", "cross")
    for route in ("attention_fp16_qkv", "attention_fp16_scores"):
        assert routes.get(route, 0) == int(selected)
    if mode == "pairs":
        assert routes["query_pairs"] == 1
    again = mixed_backward.gradient_step(run, *data, **args)
    for a, b, c in zip(expected, result, again, strict=True):
        assert a.dtype == b.dtype == mx.float32 and a.shape == b.shape
        assert mx.array_equal(a, c).item()
        if selected:
            assert (mx.sum((a - b) ** 2) < 0.015**2 * mx.sum(a**2)).item()
        else:
            assert mx.array_equal(a, b).item()
    if selected:
        q, k, v = [x[3, 9].astype(mx.float16).astype(mx.float32) for x in data[:3]]
        ref = mx.softmax((q @ k.T) * 128**-0.5, axis=-1, precise=True) @ v
        err = result[0][3, 9] - ref
        assert (mx.sum(err**2) < 1e-10 * mx.sum(ref**2)).item()
