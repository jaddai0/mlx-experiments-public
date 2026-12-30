"""CPU checks of the full-GEMM attention VJP module (common/kernels/attention.py). Its Metal kernels are checked on the
GPU by diagnostics/mac-speed-2-20261209/attn_port.py (bitwise forward vs mx.fast, gradient error vs fp32) and built
offline by metal_compile_check.py; here: the header surgery still applies to the installed MLX, and every call the
kernels do not support (or any call off the GPU) is exactly MLX's own attention."""

import mlx.core as mx
import pytest

from mlx_experiments import attention as A


@pytest.fixture(autouse=True)
def _cpu_only():
    # tests/common runs on MLX's default device; these checks never touch the GPU (it is a shared, leased device)
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _qkv(dtype=mx.bfloat16, heads=2, ql=9, kl=7, d=128):
    keys = mx.random.split(mx.random.key(0), 3)
    return tuple(mx.random.normal((1, heads, n, d), key=key).astype(dtype) for key, n in zip(keys, (ql, kl, kl)))


def test_the_installed_mlx_header_still_takes_the_surgery():
    header = A.forward_header()
    assert "METAL_FUNC void attention_impl(" in header
    assert "function_constant" not in header
    assert "threadgroup T Q_smem" not in header  # moved into the kernel body
    assert "GEMMKernel" in A.backward_header()
    # MLX appends `template <...>` straight after the header: a trailing comment line would swallow it (2026-12-09)
    for text in (header, A.backward_header()):
        assert text.endswith("\n") and not text.rstrip().splitlines()[-1].lstrip().startswith("//")


def test_off_the_gpu_or_with_a_mask_it_is_exactly_mlx_attention():
    q, k, v = _qkv()
    scale = 128**-0.5
    assert not A.supported(q, k, v)  # tests run on the CPU
    got = A.scaled_dot_product_attention(q, k, v, scale=scale)
    assert mx.array_equal(got, mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))
    mask = mx.zeros((9, 7), dtype=mx.bfloat16)
    got = A.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    assert mx.array_equal(got, mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask))


@pytest.mark.parametrize(
    "case",
    ["mask", "head_dim_64", "fp32", "gqa"],
)
def test_unsupported_calls_are_declined(case, monkeypatch):
    monkeypatch.setattr(A.mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(A.mx.metal, "is_available", lambda: True)
    q, k, v = _qkv()
    assert A.supported(q, k, v)
    if case == "mask":
        assert not A.supported(q, k, v, mask=mx.zeros((9, 7)))
    elif case == "head_dim_64":
        assert not A.supported(*_qkv(d=64))
    elif case == "fp32":
        assert not A.supported(*_qkv(dtype=mx.float32))
    else:
        assert not A.supported(q, k[:, :1], v[:, :1])


def test_the_probe_declines_off_the_gpu():
    assert A.probe() == (False, "the default device is not a Metal GPU")


@pytest.mark.parametrize("fitted", [False, True])
def test_prefix_mask_and_gradient_are_live_inputs(fitted):
    q, k, v = _qkv(dtype=mx.float32, heads=2, ql=9, kl=7)
    do = mx.ones_like(q)
    scale = q.shape[-1] ** -0.5
    traces = []

    @mx.compile
    def run(q, k, v, do, n):
        traces.append(True)
        return mx.vjp(
            lambda a, b, c: A.prefix_sdpa(a, b, c, valid_keys=n, scale=scale, fitted=fitted),
            [q, k, v], [do],
        )

    for count in (1, 6, 7, 3):
        y, grads = run(q, k, v, do, mx.array([count]))
        ref, expected = mx.vjp(
            lambda a, b, c: mx.fast.scaled_dot_product_attention(a, b, c, scale=scale),
            [q, k[:, :, :count], v[:, :, :count]], [do],
        )
        for x, r in zip([*y, *grads], [*ref, *expected], strict=True):
            assert mx.allclose(x[:, :, : r.shape[2]], r, atol=2e-5).item()
            if x.shape[2] > r.shape[2]:
                assert not mx.any(x[:, :, r.shape[2] :] != 0).item()
    assert len(traces) == 1
