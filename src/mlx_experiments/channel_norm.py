"""Channels-last L2 normalization with optional SiLU for frozen VAE inference."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="vae_channel_norm",
        input_names=["x", "weight", "eps", "scale"],
        output_names=["y"],
        ensure_row_contiguous=True,
        source="""
            uint lane = thread_index_in_simdgroup;
            size_t row = thread_position_in_grid.x / 32;
            float sum = 0, vals[K];
            for (uint i=0; i<K; ++i) {
                float v = float(x[row*32*K + 32*i + lane]);
                vals[i] = v;
                sum += v*v;
            }
            float norm = max(metal::precise::sqrt(simd_sum(sum)), eps[0]);
            for (uint i=0; i<K; ++i) {
                uint c = i*32 + lane;
                float z = (vals[i]/norm * scale[0]) * float(weight[c]);
                if (ACT) {
                    float s = 1.f / (1.f + metal::precise::exp(metal::abs(z)));
                    z *= z < 0.f ? s : 1.f-s;
                }
                y[row*32*K + c] = T(z);
            }
        """,
    )


def channel_norm(x: mx.array, weight: mx.array, eps: float, scale: float, silu: bool) -> mx.array:
    """Reduce each row in one SIMD group. Keep the norm floor in float even for zero half rows."""
    if (
        not x.ndim
        or not x.size
        or x.shape[-1] not in (96, 192, 384)
        or weight.size != x.shape[-1]
        or x.dtype not in (mx.float16, mx.float32)
        or weight.dtype not in (mx.float16, mx.float32, mx.bfloat16)
        or not eps > 0
        or x.size // x.shape[-1] * 32 >= 2**32
    ):
        raise ValueError("Unsupported VAE channel normalization")
    width = x.shape[-1]
    return _kernel()(
        inputs=[x, weight, mx.array([eps], dtype=mx.float32), mx.array([scale], dtype=mx.float32)],
        template=[("T", x.dtype), ("K", width // 32), ("ACT", silu)],
        grid=(x.size // width * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
