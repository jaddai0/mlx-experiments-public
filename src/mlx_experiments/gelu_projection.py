from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from . import frozen_gemm, lora_fold, norm_act, paired_gradient
from .attention import backward_header

# Use Steel's 8x8 accumulator fragment layout, guarded by mixed_backward's device/version probe.
_STORE = """
    static_assert(mma_t::kFragSize == 8 && mma_t::MMAFrag_acc_t::kElemCols == 2, "expected 8x8 fragments");
    STEEL_PRAGMA_UNROLL
    for(short ri=0; ri<mma_t::TM; ++ri) {
        const int row = c_row + mma_op.sm + ri * mma_t::TM_stride;
        if (row < M) {
            STEEL_PRAGMA_UNROLL
            for(short ci=0; ci<mma_t::TN; ++ci) {
                const int col = c_col + mma_op.sn + ci * mma_t::TN_stride;
                const auto tile = mma_op.Ctile.frag_at(ri, ci);
                STEEL_PRAGMA_UNROLL
                for (short lane=0; lane<2; ++lane) {
                    WRITE
                }
            }
        }
    }
"""
_SINGLE = """
                    const size_t index = size_t(row) * N + col + lane;
                    const float accum = tile[lane];
                    POINTWISE
"""
# One accumulation serves two image positions. Replay the GELU separately
# at the original hidden values, including when a compressed row is zero.
_PAIRED = """
                    const uint stride = uint(dims[3]);
                    const uint first = row + (uint(row) / stride) * stride;
                    const float2 scale = ((const device float2*)coeff)[row];
                    STEEL_PRAGMA_UNROLL
                    for (short part=0; part<2; ++part) {
                        const size_t index = size_t(first + part * stride) * N + col + lane;
                        const float accum = tile[lane] * scale[part];
                        POINTWISE
                    }
"""
_FORWARD = """
                    hidden[index] = accum;
                    activation[index] = 0.5f * accum * (1.0f + erf(accum * 0.70710678118654752f));
"""
_BACKWARD = """
                    const float v = hidden[index];
                    const float cdf = 0.5f * (1.0f + erf(v * 0.70710678118654752f));
                    const float pdf = 0.3989422804014327f * metal::exp(-0.5f * v * v);
                    activation[index] = bfloat(v * cdf);
                    delta[index] = bfloat(accum * (cdf + v * pdf));
"""


@lru_cache(maxsize=3)
def _kernel(backward: bool, paired: bool):
    body = frozen_gemm.ACCUMULATOR.replace("OUTPUT_TYPE", "float")
    if not backward:
        body = lora_fold._tw_body(body)
    store = (_PAIRED if paired else _SINGLE).replace("POINTWISE", _BACKWARD if backward else _FORWARD)
    name = "projection_gelu_backward" if backward else "projection_gelu_forward"
    return mx.fast.metal_kernel(
        name=name + ("_paired" if paired else ""),
        input_names=["a", "b", "dims"] + (["hidden"] if backward else []) + (["coeff"] if paired else []),
        output_names=["delta" if backward else "hidden", "activation"],
        source=body + _STORE.replace("WRITE", store),
        header=backward_header() + norm_act._erf_header(),
        ensure_row_contiguous=True,
    )


def project(
    x: mx.array,
    weight: mx.array,
    hidden: mx.array | None = None,
    *,
    pair_grid: tuple[int, int] | None = None,
) -> tuple[mx.array, mx.array]:
    # Forward returns the two FP32 values needed by the next layer and the VJP.
    # Backward regenerates both BF16 GEMM inputs from the FP32 hidden state.
    backward = hidden is not None
    k, n = 2048, 8192
    shape = (*x.shape[:-1], n)
    if (
        (pair_grid is not None and not backward) or not x.ndim
        or x.dtype != (mx.bfloat16 if backward else mx.float32) or weight.dtype != mx.bfloat16
        or x.shape[-1] != k or x.size == 0 or weight.shape != ((k, n) if backward else (n, k))
        or (hidden is not None and (hidden.shape != shape or hidden.dtype != mx.float32))
    ):
        raise ValueError("incompatible projection and GELU operands")
    extra_dims, extra_inputs = [], []
    if pair_grid is not None:
        x, coeff, step = paired_gradient.pack(x, pair_grid)
        extra_dims.append(step)
        extra_inputs.append(coeff)
    rows = x.size // k
    bm, bn, bk, wm, wn, swz = frozen_gemm.NN_TUNED if backward else (32, 32, 16, 1, 2, 1)
    row_tiles = (rows + bm - 1) // bm
    template = [("T", x.dtype)] + ([] if backward else [("TW", weight.dtype)])
    template.extend([("BM", bm), ("BN", bn), ("BK", bk), ("WM", wm), ("WN", wn), ("TB", not backward), ("SWZ", swz)])
    args = [x.reshape(rows, k), weight, mx.array([rows, n, k, *extra_dims], dtype=mx.int32)]
    if hidden is not None:
        args.append(hidden)
    first, second = _kernel(backward, pair_grid is not None)(
        inputs=[*args, *extra_inputs], template=template,
        grid=(((n // bn) << swz) * 32, ((row_tiles + (1 << swz) - 1) >> swz) * wn, wm),
        threadgroup=(32, wn, wm), output_shapes=[shape, shape],
        output_dtypes=[mx.bfloat16 if backward else mx.float32] * 2,
    )
    return first, second
