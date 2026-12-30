"""Forward-only BF16 kernels for models that round between chained operations."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _rms_kernel():
    # Match MLX's Metal RMS_N_READS=4 reduction. After publishing the partials
    # each SIMD group repeats the small final reduction, saving a second barrier.
    return mx.fast.metal_kernel(
        name="rms_affine_rounded",
        input_names=["x", "w", "shift", "scale", "eps"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source="""
            constexpr uint NS = D / 128;
            threadgroup float sums[NS];
            uint row = threadgroup_position_in_grid.x;
            uint simd = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint j = thread_position_in_threadgroup.x * 4;
            size_t base = size_t(row) * D + j;
            size_t mod = size_t(row / ROWS) * D + j;
            float acc = 0.f, v[4];
            for (uint i = 0; i < 4; ++i) {
                v[i] = float(x[base + i]);
                acc += v[i] * v[i];
            }
            float ss = simd_sum(acc);
            if (!lane) sums[simd] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = simd_sum(lane < NS ? sums[lane] : 0.f);
            float inv = metal::precise::rsqrt(total / float(D) + eps[0]);
            for (uint i = 0; i < 4; ++i) {
                #pragma STDC FP_CONTRACT OFF
                T z = T(float(T(v[i] * inv)) * float(w[j+i]));
                T factor = T(1.f + float(scale[mod+i]));
                out[base+i] = T(float(T(float(z) * float(factor))) + float(shift[mod+i]));
            }
        """,
    )


def supports_rms(x: mx.array, weight: mx.array, shift: mx.array, scale: mx.array) -> bool:
    """One threadgroup per row, 32 to 1024 threads with four adjacent reads per lane."""
    if x.ndim != 3 or not x.size or x.size >= 2**32:
        return False
    batch, _, dim = x.shape
    return (
        dim % 128 == 0
        and dim <= 4096
        and weight.shape == (dim,)
        and shift.shape == scale.shape == (batch, 1, dim)
        and x.dtype == weight.dtype == shift.dtype == scale.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def rms_modulate(x: mx.array, weight: mx.array, shift: mx.array, scale: mx.array, *, eps: float) -> mx.array:
    """Fused RMSNorm(x) * (1 + scale) + shift with intermediate casts."""
    if not supports_rms(x, weight, shift, scale):
        return mx.fast.rms_norm(x, weight, eps) * (1 + scale) + shift
    batch, length, dim = x.shape
    threads = dim // 4
    return _rms_kernel()(
        inputs=[x, weight, shift, scale, mx.array([eps], mx.float32)],
        template=[("T", x.dtype), ("D", dim), ("ROWS", length)],
        grid=(batch * length * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
