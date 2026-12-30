from functools import lru_cache
import mlx.core as mx

@lru_cache(maxsize=1)
def _situ_kernel():
    # Packed order is [hidden, gate]. Use the same stable sigmoid as the
    # compiled MLX expression, including the BF16 rounding of hidden / 25.
    return mx.fast.metal_kernel(
        name="moss_situ_rounded",
        input_names=["u"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source="""
            uint i = thread_position_in_grid.x;
            uint hi = i + (i / F) * F;
            T h = u[hi], g = u[hi + F];
            T a = T(4) * T(metal::precise::tanh(T(g / T(4))));
            auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
            T s = T((g < 0) ? y : 1 - y);
            T b = T(25) * T(metal::precise::tanh(T(h / T(25))));
            out[i] = T(T(a * s) * b);
        """,
    )
