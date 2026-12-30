"""Build a stopped LoRA projection in a single Metal dispatch.

A is (inputs, rank), B is (rank, outputs), W is (outputs, inputs).
Multiply B.T by A.T with both operands in FP32 and add directly to W.
Process the short reduction tile first, like MLX steel_gemm_fused.h.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from .attention import backward_header

_PRODUCT = """
    const int M = dims[0], N = dims[1], K = dims[2];
    using G = GEMMKernel<float, TO, BM, BN, BK, WM, WN, true, true, true, false, float>;
    using MMA = typename G::mma_t;
    using Left = typename G::loader_a_t;
    using Right = typename G::loader_b_t;
    const uint3 tid = threadgroup_position_in_grid;
    const int i = ((tid.y) << SWZ) + (tid.x & ((1 << SWZ) - 1));
    const int j = tid.x >> SWZ;
    if (i >= M/BM || j >= N/BN) return;
    threadgroup float As[G::tgp_mem_size_a];
    threadgroup float Bs[G::tgp_mem_size_b];
    const int row = i*BM, col = j*BN;
    const ushort sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;
    thread MMA op(sg, ln);
    thread Left lhs(up + row, M, As, sg, ln);
    thread Right rhs(down + size_t(col)*K, K, Bs, sg, ln);
    // MLX steel_gemm_fused.h accumulates an unaligned reduction tile first.
    const int tail = K % BK;
    if (tail) {
        thread Left lhs_end(up + row + size_t(K-tail)*M, M, As, sg, ln);
        thread Right rhs_end(down + size_t(col)*K + (K-tail), K, Bs, sg, ln);
        lhs_end.load_safe(short2(BM,tail));
        rhs_end.load_safe(short2(tail,BN));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.mma(As,Bs);
    }
    for (int r=0; r<K/BK; ++r) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lhs.load_unsafe();
        rhs.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.mma(As,Bs);
        lhs.next();
        rhs.next();
    }
    threadgroup_barrier(mem_flags::mem_none);
"""

_TILE = """
    STEEL_PRAGMA_UNROLL
    for (short u=0; u<MMA::TM; ++u) {
        const int y=row+op.sm+u*MMA::TM_stride;
        STEEL_PRAGMA_UNROLL
        for (short v=0; v<MMA::TN; ++v) {
            const int x=col+op.sn+v*MMA::TN_stride;
            thread auto& frag=op.Ctile.frag_at(u,v);
            STEEL_PRAGMA_UNROLL
            for (short e=0; e<2; ++e) {
                const size_t id=size_t(y)*N+x+e;
"""

_MERGE = _PRODUCT + _TILE + """
                const float value=float(base[id])+alpha[0]*frag[e];
                const float clipped = value > 65504.f ? 65504.f : (value < -65504.f ? -65504.f : value);
                out[id] = TO(SATURATE ? clipped : value);
            }
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="lora_merge_steel",
        input_names=["base", "down", "up", "alpha", "dims"],
        output_names=["out"],
        source=_MERGE,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


def try_merge(w, a, b, scale: float, dtype: mx.Dtype, *, saturate: bool) -> mx.array | None:
    """Optional fast path for a frozen copy. The caller owns the portable fallback.

    Training saturates FP16. Inference leaves overflow visible to the all-layer
    finite check. Intermediate sums in stacked adapters stay in FP32.
    """
    if os.getenv("MFLUX_LORA_MERGE") != "1" or not scale:
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    if dtype not in (mx.float16, mx.float32) or w.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        return None
    if any(v.dtype not in (mx.float16, mx.bfloat16, mx.float32) for v in (w, a, b)):
        return None
    m, n = w.shape
    k = a.shape[1]
    if a.shape != (n, k) or b.shape != (k, m) or min(m, n, k) <= 0:
        return None
    if m % 64 or n % 32 or max(m, n, k) >= 2**31:
        return None
    # Keep adapter inputs off the differentiation tape. The projection's
    # custom VJP computes the adapter gradients from the original masters.
    down = mx.stop_gradient(a).astype(mx.float32)
    up = mx.stop_gradient(b).astype(mx.float32)
    return _kernel()(
        inputs=[mx.stop_gradient(w), down, up, mx.array([scale], mx.float32), mx.array([m, n, k], mx.int32)],
        template=[
            ("TO", dtype), ("SATURATE", saturate and dtype == mx.float16),
            ("BM", 64), ("BN", 32), ("BK", 16), ("WM", 2), ("WN", 1), ("SWZ", 1),
        ],
        grid=(n * 2, (m // 64 + 1) // 2, 2),
        threadgroup=(32, 1, 2),
        output_shapes=[(m, n)],
        output_dtypes=[dtype],
    )[0]

# The loader rounds the update to the stored dtype *before* adding it.
# Report how much of the intended FP32 movement survives both roundings.
_MEASURED_BAKE = _PRODUCT + "    float along = 0.0f, energy = 0.0f;\n" + _TILE + """
                const float delta = alpha[0]*frag[e];
                const float w = float(base[id]);
                const TO updated = TO(w + float(TO(delta)));
                out[id] = updated;
                along += (float(updated)-w)*delta;
                energy += delta*delta;
            }
        }
    }
    const float s = simd_sum(along);
    const float t = simd_sum(energy);
    if (ln==0) {
        const size_t p = size_t(i)*(N/BN)+j;
        scores[p*2] = s;
        scores[p*2+1] = t;
    }
"""


@lru_cache(maxsize=1)
def _bake_kernel():
    return mx.fast.metal_kernel(
        name="lora_measured_bake_steel",
        input_names=["base", "down", "up", "alpha", "dims"],
        output_names=["out", "scores"],
        source=_MEASURED_BAKE,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


def try_measured_bake(w, a, b, scale: float) -> tuple[mx.array, mx.array] | None:
    """Bake one dense adapter and reduce the retained and intended energies by tile."""
    if os.getenv("MFLUX_LORA_BAKE_MERGE") != "1" or not scale:
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    if w.ndim != 2 or a.ndim != 2 or b.ndim != 2 or w.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return None
    # With a low-precision file the product in the warning differs from the one baked.
    if a.dtype != mx.float32 or b.dtype != mx.float32:
        return None
    m, n = w.shape
    k = a.shape[1]
    if a.shape != (n, k) or b.shape != (k, m) or min(m, n, k) <= 0:
        return None
    if m % 32 or n % 32 or max(m, n, k) >= 2**31:
        return None
    # Exactly one SIMD group and one pair of partial sums per 32x32 tile.
    merged, partial = _bake_kernel()(
        inputs=[w, a, b, mx.array([scale], mx.float32), mx.array([m, n, k], mx.int32)],
        template=[
            ("TO", w.dtype), ("BM", 32), ("BN", 32), ("BK", 16), ("WM", 1), ("WN", 1), ("SWZ", 1),
        ],
        grid=(n * 2, (m // 32 + 1) // 2, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n), ((m // 32) * (n // 32), 2)],
        output_dtypes=[w.dtype, mx.float32],
    )
    return merged, mx.sum(partial, axis=0)
