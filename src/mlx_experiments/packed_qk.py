"""Inference-only RMSNorm and split-half rotary for QKV packed by token.

Read adjacent Q/K/V projections without copying into separate contiguous inputs.
Each simdgroup reduces one head, rotates a prefix, and writes head-major Q or K.
V stays in its original array. The caller retains its ordinary MLX path.
"""

from functools import lru_cache

import mlx.core as mx

_SOURCE = """
    uint row = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    uint h = row % H;
    uint token = row / (H * 2);
    bool isq = (row / H) % 2 == 0;
    if (token >= qkv_shape[0]) return;
    size_t offset = ((size_t(token) * 3 + (isq ? 0 : 1)) * H + h) * 128;
    size_t out = (size_t(h) * qkv_shape[0] + token) * 128;
    float sum = 0.f;
    for (uint i = 0; i < 4; ++i) {
        float x = float(qkv[offset + lane * 4 + i]);
        sum += x * x;
    }
    float inv = metal::precise::rsqrt(simd_sum(sum) / 128.f + eps[0]);
    for (uint i = 0; i < 2; ++i) {
        #pragma STDC FP_CONTRACT OFF
        uint j = i * 32 + lane;
        // For j >= HALF the two runs together cover [2*HALF, 128).
        uint a = (j < HALF) ? j : HALF + j;
        uint b = (j < HALF) ? j + HALF : j + 64;
        float wu = isq ? float(wq[a]) : float(wk[a]);
        float wv = isq ? float(wq[b]) : float(wk[b]);
        // Preserve both intermediate roundings of the BF16 weighted RMSNorm.
        float u = float(T(wu * float(T(float(qkv[offset + a]) * inv))));
        float v = float(T(wv * float(T(float(qkv[offset + b]) * inv))));
        if (j < HALF) {
            float c = cosine[token * HALF + j], s = sine[token * HALF + j];
            float t = u * c - v * s;
            v = v * c + u * s;
            u = t;
        }
        if (isq) { q[out+a] = T(u); q[out+b] = T(v); }
        else { k[out+a] = T(u); k[out+b] = T(v); }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="packed_split_half_qk",
        input_names=["qkv", "wq", "wk", "cosine", "sine", "eps"],
        output_names=["q", "k"],
        source=_SOURCE,
        ensure_row_contiguous=True,
    )


def apply(qkv, wq, wk, cosine, sine, *, eps: float):
    """Return head-major Q and K, or None if this input needs native dispatch."""
    if qkv.ndim != 4 or qkv.shape[1] != 3 or qkv.shape[-1] != 128 or not qkv.size:
        return None
    n, _, heads, _ = qkv.shape
    if not (
        qkv.dtype == wq.dtype == wk.dtype == mx.bfloat16
        and wq.shape == wk.shape == (128,)
        and cosine.dtype == sine.dtype == mx.float32
        and cosine.shape == sine.shape
        and cosine.ndim == 3
        and cosine.shape[:2] == (n, 1)
        and 0 < cosine.shape[-1] <= 64
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return None
    shape = (1, heads, n, 128)
    return _kernel()(
        inputs=[qkv, wq, wk, cosine, sine, mx.array([eps], dtype=mx.float32)],
        template=[("T", qkv.dtype), ("H", heads), ("HALF", cosine.shape[-1])],
        grid=(n * heads * 64, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[qkv.dtype, qkv.dtype],
    )


def probe(*, half: int = 48, eps: float = 1e-5, compiled: bool = False) -> str | None:
    """Exercise the caller’s rotary width, normalization and compilation mode."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "Metal GPU required"
    try:
        qkv = mx.random.normal((17, 3, 5, 128), key=mx.random.key(783)).astype(mx.bfloat16)
        w = mx.linspace(0.25, 1.25, 128).astype(mx.bfloat16)
        theta = mx.random.normal((17, 1, half), key=mx.random.key(235))
        c, s = mx.cos(theta), mx.sin(theta)

        def native(x, weight, cos, sin):
            y = mx.fast.rms_norm(x, weight, eps).astype(mx.float32)
            a, b = y[..., :half], y[..., half : 2 * half]
            pieces = [a * cos - b * sin, b * cos + a * sin]
            if half < 64:
                pieces.append(y[..., 2 * half :])
            return mx.concatenate(pieces, axis=-1).astype(mx.bfloat16)

        target = mx.compile(native) if compiled else native
        actual = apply(qkv, w, -w, c, s, eps=eps)
        if actual is None:
            return "unsupported packed QK probe"
        for index, weight in enumerate((w, -w)):
            expected = target(qkv[:, index], weight, c, s)
            if not mx.array_equal(actual[index][0].transpose(1, 0, 2), expected).item():
                return "packed QK probe mismatch"
    except (RuntimeError, ValueError, OSError) as exc:
        return str(exc)
    return None
