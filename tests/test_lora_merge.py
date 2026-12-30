"""Merge a stopped LoRA copy without rounding between stacked adapters."""

from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx import nn

from mlx_experiments import lora_fold, lora_merge

pytestmark = pytest.mark.fast


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setenv("MFLUX_LORA_MERGE", "1")


def _inputs(rank, dtype):
    def values(rows, cols):
        return ((mx.arange(rows * cols).reshape(rows, cols) % 17) - 8).astype(mx.float32) / 128

    # Strided inputs and an odd number of row groups exercise both grid edges.
    return values(96, 192).T.astype(dtype), values(rank, 96).T, values(192, rank).T


@pytest.mark.parametrize("rank", [1, 2, 7, 15, 16, 17, 41, 72, 113, 121, 256, 512])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_rank_tail_and_strided_inputs_match_exact_dyadic_reference(rank, dtype):
    w, a, b = _inputs(rank, dtype)
    for target in (mx.float16, mx.float32):
        ref = lora_fold.add_delta(w.astype(mx.float32), a, b, -0.375).astype(target)
        fast = lora_merge.try_merge(w, a, b, -0.375, target, saturate=False)
        if mx.default_device() == mx.gpu:
            assert fast.dtype == target
            assert mx.array_equal(fast, ref).item()
        else:
            assert fast is None
    assert mx.array_equal(lora_fold.merged_weight(w, a, b, -0.375), ref.astype(lora_fold.COPY_DTYPE)).item()


def test_unsupported_shapes_zero_and_disabled_do_not_dispatch(monkeypatch):
    w, a, b = _inputs(19, mx.bfloat16)
    with patch.object(lora_merge, "_kernel", side_effect=AssertionError):
        for args in ((w[1:], a, b[:, 1:]), (w[:, 1:], a[1:], b), (w, a[:, :0], b[:0]), (w, a, b[1:])):
            assert lora_merge.try_merge(*args, 1.0, mx.float16, saturate=False) is None
        assert lora_merge.try_merge(w, a, b, 0, mx.float16, saturate=False) is None
        assert mx.array_equal(lora_fold.merged_weight(w, a, b * mx.nan, 0), w.astype(lora_fold.COPY_DTYPE)).item()
        monkeypatch.delenv("MFLUX_LORA_MERGE")
        assert lora_merge.try_merge(w, a, b, 1, mx.float16, saturate=False) is None


@pytest.mark.parametrize("rank", [1, 7, 16, 17, 41, 128, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_measured_bake_strided_tail_accuracy_and_overlap(monkeypatch, rank, dtype):
    monkeypatch.setenv("MFLUX_LORA_BAKE_MERGE", "1")
    w, a, b = _inputs(rank, dtype)
    w, b = w[:96], b[:, :96]
    # Exercise cancellation across a reduction tail with non-dyadic source values.
    a = mx.contiguous((a * 0.71).T).T
    delta = -0.375 * (a @ b).T
    expected = w + delta.astype(dtype)
    shift = expected.astype(mx.float32) - w.astype(mx.float32)
    result = lora_merge.try_measured_bake(w, a, b, -0.375)
    if mx.default_device() != mx.gpu:
        assert result is None
        return
    updated, scores = result
    assert updated.dtype == dtype
    # Different GEMM reduction trees disagree near cancellation. Check the
    # absolute error as well, so small values cannot hide a missing tile.
    assert mx.allclose(updated, expected, rtol=0, atol=5e-8 if dtype == mx.float32 else 1e-10).item()
    expected_scores = mx.stack((mx.sum(shift * delta), mx.sum(delta * delta)))
    assert mx.allclose(scores, expected_scores, rtol=2e-6, atol=1e-9).item()


def test_measured_bake_requires_opt_in_dense_tiles_and_fp32_factors(monkeypatch):
    w, a, b = _inputs(15, mx.bfloat16)
    monkeypatch.delenv("MFLUX_LORA_BAKE_MERGE", raising=False)
    assert lora_merge.try_measured_bake(w, a, b, 1.0) is None
    monkeypatch.setenv("MFLUX_LORA_BAKE_MERGE", "1")
    for args in (
        (w, a, b.astype(mx.float16)), (w, a.astype(mx.bfloat16), b),
        (w[:-1], a, b[:, :-1]), (w[:, 1:], a[1:], b), (w, a, b[1:]),
        (w.astype(mx.uint32), a, b), (w, a[:, :0], b[:0]),
    ):
        assert lora_merge.try_measured_bake(*args, 1.0) is None
    assert lora_merge.try_measured_bake(w, a, b, 0) is None

@pytest.mark.parametrize(("dtype", "bits"), [(mx.bfloat16, 8), (mx.float16, 11)])
def test_measured_bake_rounds_delta_before_adding_to_base(monkeypatch, dtype, bits):
    monkeypatch.setenv("MFLUX_LORA_BAKE_MERGE", "1")
    w = mx.ones((96, 32), dtype=dtype)
    a = mx.ones((32, 1), dtype=mx.float32)
    b = mx.full((1, 96), 2.0**-bits + 2.0**(-2 * bits - 1))
    delta = (a @ b).T
    expected = w + delta.astype(dtype)
    once = (w.astype(mx.float32) + delta).astype(dtype)
    assert not mx.array_equal(expected, once).item()
    result = lora_merge.try_measured_bake(w, a, b, 1.0)
    if mx.default_device() == mx.gpu:
        updated, scores = result
        assert mx.array_equal(updated, expected).item()
        assert scores[0].item() == 0 and scores[1].item() > 0
    else:
        assert result is None
