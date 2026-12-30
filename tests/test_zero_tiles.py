"""Skipping complete zero K/V tiles preserves their unmasked softmax mass."""

import os

import mlx.core as mx
import pytest

from mlx_experiments import attention as attn


@pytest.fixture(autouse=True)
def _device(request):
    previous = mx.default_device()
    metal = request.node.name.startswith("test_metal")
    if metal and (os.getenv("MFLUX_ATTENTION_GPU_TEST") != "1" or not mx.metal.is_available()):
        pytest.skip("requires a leased Metal device")
    mx.set_default_device(mx.gpu if metal else mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _inputs(batch, length, width, dtype=mx.float32):
    keys = mx.random.split(mx.random.key(23), 4)
    return [
        mx.random.normal((batch, 3, n, 128), key=key).astype(dtype)
        for n, key in zip([length, width, width, length], keys, strict=True)
    ]


def _compare(q, k, v, dy, width, *, metal):
    scale = 128**-0.5

    def reference(a, b, c):
        padding = [(0, 0), (0, 0), (0, width - b.shape[2]), (0, 0)]
        bp, cp = mx.pad(b, padding), mx.pad(c, padding)
        if metal:
            return attn.fit_sdpa(a, bp, cp, scale)
        return mx.fast.scaled_dot_product_attention(a, bp, cp, scale=scale)

    @mx.compile
    def run(q, k, v, dy):
        return mx.vjp(
            lambda a, b, c: attn.zero_padded_sdpa(a, b, c, scale=scale, full_width=width), [q, k, v], [dy]
        )

    actual, grads = run(q, k, v, dy)
    expected, grad_refs = mx.vjp(reference, [q, k, v], [dy])
    assert mx.array_equal(actual[0], expected[0]).item()
    for grad, ref in zip(grads, grad_refs, strict=True):
        assert mx.allclose(grad, ref, atol=1e-6, rtol=1e-6).item()


def test_header_keeps_original_dispatch_separate():
    header = attn.forward_header(zero_tail=True)
    assert "int zero_tiles" in header and "t < zero_tiles" in header
    assert "zero_tiles" not in attn.forward_header()
    assert header.index("t < zero_tiles") < header.index("Otile.template row_bin_op<DivOp>")


@pytest.mark.parametrize("n,full", [(1, 512), (37, 512), (32, 39), (128, 128), (499, 512)])
def test_unaligned_or_cpu_uses_explicit_zeros(n, full):
    _compare(*_inputs(1, 33, n), full, metal=False)


def test_nonzero_normalizer_for_all_negative_scores():
    q, k, v, _ = _inputs(1, 17, 16)
    out = attn.zero_padded_sdpa(mx.ones_like(q), -mx.ones_like(k), mx.ones_like(v), scale=1.0, full_width=512)
    assert mx.max(mx.abs(out)).item() < 1e-10


@pytest.mark.parametrize("width", [0, 12, 15.5, True])
def test_invalid_width(width):
    with pytest.raises(ValueError):
        attn.zero_padded_sdpa(*_inputs(1, 31, 16)[:3], scale=1.0, full_width=width)


def test_invalid_batch_or_heads():
    q, k, v, _ = _inputs(2, 23, 32)
    with pytest.raises(ValueError):
        attn.zero_padded_sdpa(q, k[:1], v[:1], scale=1.0, full_width=64)
    with pytest.raises(ValueError):
        attn.zero_padded_sdpa(q, k[:, :2], v[:, :2], scale=1.0, full_width=64)


@pytest.mark.parametrize("batch,nq,n", [(1, 137, 16), (2, 256, 96), (1, 393, 336), (1, 1024, 496)])
def test_metal_masked_adapter_gradients_and_lse(batch, nq, n):
    _compare(*_inputs(batch, nq, n, mx.bfloat16), 512, metal=True)


def test_metal_probe():
    assert attn.zero_tail_probe() == (True, None)


def test_probe_skips_cpu():
    assert not attn.zero_tail_probe()[0]


@pytest.mark.parametrize("batch,nq,n", [(1, 37, 16), (2, 233, 321), (1, 137, 512), (4, 3264, 384)])
def test_metal_mixed_zero_tail_matches_explicit_zeros(batch, nq, n):
    from mlx_experiments import mixed_backward

    q, k, v, dy = _inputs(batch, nq, n)
    scale = 128**-0.5
    pads = [(0, 0), (0, 0), (0, 512 - n), (0, 0)]

    def reference(a, b, c):
        return attn.scaled_dot_product_attention(a, mx.pad(b, pads), mx.pad(c, pads), scale=scale)

    @mx.compile
    def run(a, b, c, g):
        return mx.vjp(
            lambda x, y, z: attn.zero_padded_sdpa(x, y, z, scale=scale, full_width=512), [a, b, c], [g]
        )

    routes = {}
    expected, grad_refs = mixed_backward.gradient_step(mx.vjp, reference, [q, k, v], [dy])
    actual, grads = mixed_backward.gradient_step(run, q, k, v, dy, routes=routes)
    assert not mixed_backward.active()
    assert routes.get("attention_mixed") and bool(routes.get("attention_mixed_zero_tail")) == (n < 512 and n % 16 == 0)
    assert mx.array_equal(actual[0], expected[0]).item()
    for grad, ref in zip(grads, grad_refs, strict=True):
        assert grad.dtype == ref.dtype == mx.float32
        assert mx.allclose(grad, ref, atol=1e-6, rtol=1e-6).item()


def test_metal_mixed_zero_tail_probe():
    assert attn.zero_tail_probe(mixed=True) == (True, None)
