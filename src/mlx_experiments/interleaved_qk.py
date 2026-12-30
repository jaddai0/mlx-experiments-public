"""Inference-only FP32 RMSNorm and adjacent-pair rotary on separate BF16 Q and K.

Input shapes (batch, length, heads * 128), output (batch, heads, length, 128).
Both streams use the same rotation table, with queries optionally restricted to an image span.
Compact tables hold one cosine and sine per pair. Expanded tables hold [c, c] and [-s, s].
"""

from functools import lru_cache

import mlx.core as mx

_SOURCE = r"""
    uint row = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    size_t qn = size_t(q_shape[0]) * H * LQ;
    if (row >= qn + size_t(k_shape[0]) * H * LK) return;
    bool query = row < qn;
    uint r = query ? row : row - qn;
    uint h = r % H;
    uint length = query ? LQ : LK;
    uint token = (r / H) % length;
    uint batch = r / (H * length);
    uint pos = query ? token + START : token;
    size_t base = size_t(r) * 128 + lane * 4;
    size_t dest = ((size_t(batch) * H + h) * length + token) * 128 + lane * 4;
    float x[4];
    float acc = 0.f;
    for (uint i = 0; i < 4; ++i) {
        x[i] = query ? float(q[base + i]) : float(k[base + i]);
        acc += x[i] * x[i];
    }
    float inv = metal::precise::rsqrt(simd_sum(acc) / 128.f + eps[0]);
    for (uint i = 0; i < 4; i += 2) {
        #pragma STDC FP_CONTRACT OFF
        uint a = lane * 4 + i;
        float wa = query ? float(wq[a]) : float(wk[a]);
        float wb = query ? float(wq[a + 1]) : float(wk[a + 1]);
        float u = (x[i] * inv) * wa;
        float v = (x[i + 1] * inv) * wb;
        uint t = SWAP ? pos * 128 + a : pos * 64 + a / 2;
        float c = cs[t], s = sn[SWAP ? t + 1 : t];
        T y0 = T(u * c - v * s), y1 = T(u * s + v * c);
        if (query) {
            oq[dest + i] = y0;
            oq[dest + i + 1] = y1;
        } else {
            okey[dest + i] = y0;
            okey[dest + i + 1] = y1;
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="interleaved_rotary_fp32",
        input_names=["q", "k", "wq", "wk", "cs", "sn", "eps"],
        output_names=["oq", "okey"],
        source=_SOURCE,
        ensure_row_contiguous=True,
    )


def apply(q, k, wq, wk, cs, sn, *, start=0, eps=1e-6):
    """Return a head-major pair or None for the caller's native fallback."""
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or q.shape[2] % 128:
        return None
    b, lq, dim = q.shape
    lk = k.shape[1]
    h = dim // 128
    if not (
        q.size
        and k.size
        and wq.shape == wk.shape == (128,)
        and isinstance(start, int)
        and start >= 0
        and start + lq <= lk
        and q.dtype == k.dtype == wq.dtype == wk.dtype == mx.bfloat16
        and cs.dtype == sn.dtype == mx.float32
        and cs.shape == sn.shape
        and cs.shape in ((lk, 64), (lk, 128))
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return None
    return _kernel()(
        inputs=[q, k, wq, wk, cs, sn, mx.array([eps], dtype=mx.float32)],
        template=[("T", q.dtype), ("H", h), ("LQ", lq), ("LK", lk), ("START", start), ("SWAP", cs.shape[-1] == 128)],
        grid=(b * (lq + lk) * h * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, h, lq, 128), (b, h, lk, 128)],
        output_dtypes=[q.dtype, k.dtype],
    )


@lru_cache(maxsize=1)
def _verify():
    keys = mx.random.split(mx.random.key(4186), num=5)
    q, k, wq, wk = [
        mx.random.normal(shape, key=key).astype(mx.bfloat16)
        for key, shape in zip(keys[:4], ((1, 13, 384), (1, 23, 384), (128,), (128,)), strict=True)
    ]
    angle = mx.random.normal((23, 64), key=keys[4])
    c, s = mx.cos(angle), mx.sin(angle)
    wide = (mx.stack([c, c], axis=-1).reshape(23, 128), mx.stack([-s, s], axis=-1).reshape(23, 128))
    for cs, sn in ((c, s), wide):
        pair = apply(q, k, wq, wk, cs, sn, start=7)
        if pair is None:
            raise RuntimeError("Metal interleaved QK unavailable")
        for z, x, w, start in zip(pair, (q, k), (wq, wk), (7, 0), strict=True):
            x = x.reshape(1, -1, 3, 128).transpose(0, 2, 1, 3).astype(mx.float32)
            y = mx.fast.rms_norm(x, w.astype(mx.float32), 1e-6)
            a, b = y[..., ::2], y[..., 1::2]
            cos, sin = c[start : start + x.shape[2]], s[start : start + x.shape[2]]
            ref = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1).reshape(x.shape).astype(mx.bfloat16)
            if not mx.array_equal(ref, z).item():
                raise ValueError("Interleaved QK probe differs from the native path")


def probe() -> str | None:
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "Metal GPU required"
    try:
        _verify()
    except (RuntimeError, ValueError, OSError) as exc:
        return str(exc)
    return None
