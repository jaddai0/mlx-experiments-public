"""Per-head RMSNorm + rotate-half RoPE for Q and K in one Metal kernel each way, head-major output for SDPA.

Shared by MOSS-Image (``[sin | cos]`` table) and Anima (``(L, D/2, 2, 2)`` rotation-matrix table). The norm reproduces
``mx.fast.rms_norm`` exactly (same per-lane sum order for head_dim 128, ``w * T(x * inv)`` with the bf16 rounding of
both products); the rotation is evaluated in float32 and rounded once. With Anima's table (whose entries the model
rounds to bf16 before the float32 rotation) the forward is the model's arithmetic step for step. The backward is the
analytic derivative in float32 (closer to float32 than MLX's autodiff through the bf16 chain). The norm weights'
gradients use lazy MLX ops when frozen (LoRA). A measured full-training path reduces them alongside the input gradients.
The RoPE table is a constant (zero gradient).

``backend="ops"`` evaluates the same forward and hand VJP with MLX ops in float32, for CPU tests and as a fallback on a
device without Metal. Moved here from moss_fused_ops.py (2026-12-09, lane A mac-speed-2) when Anima started using it.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from . import mixed_backward

_QK_FWD = """
    constexpr uint P = D / 64;          // RoPE pairs per lane: lane owns j = lane*P + p and j + D/2
    constexpr uint HALF = D / 2;
    constexpr uint NR = D / 32;         // mx.fast.rms_norm's reads per lane (adjacent values)
    uint row = thread_position_in_grid.x / 32;
    if (row >= NQ + NK) return;
    uint lane = thread_index_in_simdgroup;
    bool is_q = row < NQ;
    uint r = is_q ? row : row - NQ;
    uint len = is_q ? LQ : LK;
    uint h = r % H;
    uint l = (r / H) % len;
    uint b = r / (H * len);
    size_t in_base = size_t(r) * D;
    size_t out_base = ((size_t(b) * H + h) * len + l) * D;
    size_t f_base = size_t(l) * D;

    // Sum of squares in mx.fast.rms_norm's order: NR adjacent values per lane, then one simd_sum.
    float acc = 0.0f;
    for (uint i = 0; i < NR; ++i) {
        float v = is_q ? float(q[in_base + lane * NR + i]) : float(k[in_base + lane * NR + i]);
        acc += v * v;
    }
    acc = simd_sum(acc);
    float inv = metal::precise::rsqrt(acc / float(D) + EPS);

    for (uint p = 0; p < P; ++p) {
        #pragma STDC FP_CONTRACT OFF
        uint j = lane * P + p;
        float x0 = is_q ? float(q[in_base + j]) : float(k[in_base + j]);
        float x1 = is_q ? float(q[in_base + j + HALF]) : float(k[in_base + j + HALF]);
        float w0 = is_q ? wq[j] : wk[j];
        float w1 = is_q ? wq[j + HALF] : wk[j + HALF];
        float y0, y1;
        if (ROUND_MID) {
            y0 = float(T(w0 * float(T(x0 * inv))));
            y1 = float(T(w1 * float(T(x1 * inv))));
        } else {
            y0 = w0 * (x0 * inv);
            y1 = w1 * (x1 * inv);
        }
        T z0, z1;
        if (NO_ROPE) {  // norm only (cross-attention): the norm output as is
            z0 = T(y0);
            z1 = T(y1);
        } else {
            float s, c;
            if (ANIMA_TABLE) {  // Anima's (L, D/2, 2, 2) table [[cos, -sin], [sin, cos]], rounded to T as the model does
                size_t token = BATCHED_TABLE ? size_t(b) * len + l : size_t(l);
                size_t t_base = (token * HALF + j) * 4;
                c = float(T(rope[t_base]));
                s = float(T(rope[t_base + 2]));
            } else {
                s = rope[f_base + j];
                c = rope[f_base + HALF + j];
            }
            if (ROUND_PRODUCTS) {
                z0 = T(float(T(y0 * c)) - float(T(y1 * s)));
                z1 = T(float(T(y1 * c)) + float(T(y0 * s)));
            } else {
                z0 = T(y0 * c - y1 * s);
                z1 = T(y1 * c + y0 * s);
            }
        }
        if (is_q) {
            out_q[out_base + j] = z0;
            out_q[out_base + j + HALF] = z1;
        } else {
            out_k[out_base + j] = z0;
            out_k[out_base + j + HALF] = z1;
        }
    }
"""

_QK_BWD_ROW = """
    uint len = is_q ? LQ : LK;
    uint h = r % H;
    uint l = (r / H) % len;
    uint b = r / (H * len);
    size_t in_base = size_t(r) * D;
    size_t g_base = ((size_t(b) * H + h) * len + l) * D;
    size_t f_base = size_t(l) * D;

    float x0[P], x1[P], d0[P], d1[P], w0[P], w1[P];
    float sumx2 = 0.0f;
    float sumgwx = 0.0f;
    for (uint p = 0; p < P; ++p) {
        #pragma STDC FP_CONTRACT OFF
        uint j = lane * P + p;
        float g0 = is_q ? float(gq[g_base + j]) : float(gk[g_base + j]);
        float g1 = is_q ? float(gq[g_base + j + HALF]) : float(gk[g_base + j + HALF]);
        float a, bb;
        if (NO_ROPE) {
            a = g0;
            bb = g1;
        } else {
            float s, c;
            if (ANIMA_TABLE) {  // Anima's (L, D/2, 2, 2) table [[cos, -sin], [sin, cos]], rounded to T as the model does
                size_t token = BATCHED_TABLE ? size_t(b) * len + l : size_t(l);
                size_t t_base = (token * HALF + j) * 4;
                c = float(T(rope[t_base]));
                s = float(T(rope[t_base + 2]));
            } else {
                s = rope[f_base + j];
                c = rope[f_base + HALF + j];
            }
            // Transpose of the rotation [[c, -s], [s, c]].
            a = g0 * c + g1 * s;
            bb = g1 * c - g0 * s;
        }
        if (ROUND_MID) {
            a = float(T(a));
            bb = float(T(bb));
        }
        d0[p] = a;
        d1[p] = bb;
        w0[p] = is_q ? wq[j] : wk[j];
        w1[p] = is_q ? wq[j + HALF] : wk[j + HALF];
        x0[p] = is_q ? float(q[in_base + j]) : float(k[in_base + j]);
        x1[p] = is_q ? float(q[in_base + j + HALF]) : float(k[in_base + j + HALF]);
        sumx2 += x0[p] * x0[p] + x1[p] * x1[p];
        sumgwx += x0[p] * w0[p] * d0[p] + x1[p] * w1[p] * d1[p];
    }
    sumx2 = simd_sum(sumx2);
    sumgwx = simd_sum(sumgwx);
    float n = metal::precise::rsqrt(sumx2 / float(D) + EPS);
    float meangwx = sumgwx / float(D);
    float n3 = n * n * n;
    for (uint p = 0; p < P; ++p) {
        uint j = lane * P + p;
        T dx0 = T(d0[p] * w0[p] * n - x0[p] * meangwx * n3);
        T dx1 = T(d1[p] * w1[p] * n - x1[p] * meangwx * n3);
        if (is_q) {
            dq[in_base + j] = dx0;
            dq[in_base + j + HALF] = dx1;
        } else {
            dk[in_base + j] = dx0;
            dk[in_base + j + HALF] = dx1;
        }
    }
"""


_QK_BWD = """
    constexpr uint P = D / 64;
    constexpr uint HALF = D / 2;
    uint row = thread_position_in_grid.x / 32;
    if (row >= NQ + NK) return;
    uint lane = thread_index_in_simdgroup;
    bool is_q = row < NQ;
    uint r = is_q ? row : row - NQ;
""" + _QK_BWD_ROW

# Each SIMD group visits strided rows from one projection. Reuse its inverse
# RMS and rotated cotangent before reducing the small FP32 weight partials.
_QK_TRAIN_BWD = """
    constexpr uint P = D / 64;
    constexpr uint HALF = D / 2;
    constexpr uint qgroups = (NQ + ROWS - 1) / ROWS;
    constexpr uint kgroups = (NK + ROWS - 1) / ROWS;
    uint group = thread_position_in_grid.x / 32;
    if (group >= qgroups + kgroups) return;
    uint lane = thread_index_in_simdgroup;
    bool is_q = group < qgroups;
    uint chunk = is_q ? group : group - qgroups;
    uint limit = is_q ? NQ : NK;
    uint step = is_q ? qgroups : kgroups;
    float dw0[P] = {}, dw1[P] = {};
    #pragma clang loop unroll(disable)
    for (uint r = chunk; r < limit; r += step) {
""" + _QK_BWD_ROW + """
        for (uint p = 0; p < P; ++p) {
            dw0[p] += (d0[p] * x0[p]) * n;
            dw1[p] += (d1[p] * x1[p]) * n;
        }
    }
    for (uint p = 0; p < P; ++p) {
        size_t j = size_t(chunk) * D + lane * P + p;
        if (is_q) {
            pwq[j] = dw0[p];
            pwq[j + HALF] = dw1[p];
        } else {
            pwk[j] = dw0[p];
            pwk[j + HALF] = dw1[p];
        }
    }
"""


@lru_cache(maxsize=None)
def _train_kernel(eps):
    return mx.fast.metal_kernel(
        name="qk_norm_rope_train_bwd",
        input_names=["q", "k", "gq", "gk", "wq", "wk", "rope"],
        output_names=["dq", "dk", "pwq", "pwk"],
        source=_QK_TRAIN_BWD,
        header=f"constant constexpr float EPS = {float(eps)!r}f;\n",
        ensure_row_contiguous=True,
    )


def _train_vjp(primals, cotangents, heads, dim, eps, layout):
    q, k, wq, wk, rope = primals
    gq, gk = cotangents
    rows = 32
    nq, nk = ((v.shape[0] * v.shape[1] * heads + rows - 1) // rows for v in (q, k))
    mixed_backward.record("qk_joint_" + layout)
    dq, dk, pwq, pwk = _train_kernel(eps)(
        inputs=[q, k, gq, gk, wq, wk, rope],
        template=_qk_template(q, k, heads, dim, False, layout, rope=rope) + [("ROWS", rows)],
        grid=((nq + nk) * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[q.shape, k.shape, (nq, dim), (nk, dim)],
        output_dtypes=[mx.float32] * 4,
    )
    return dq, dk, mx.sum(pwq, axis=0), mx.sum(pwk, axis=0), mx.zeros_like(rope)


@lru_cache(maxsize=None)
def _qk_kernels(eps: float):
    header = f"constant constexpr float EPS = {float(eps)!r}f;\n"
    fwd = mx.fast.metal_kernel(
        name="moss_qk_norm_rope_fwd",
        input_names=["q", "k", "wq", "wk", "rope"],
        output_names=["out_q", "out_k"],
        source=_QK_FWD,
        header=header,
        ensure_row_contiguous=True,
    )
    bwd = mx.fast.metal_kernel(
        name="moss_qk_norm_rope_bwd",
        input_names=["q", "k", "gq", "gk", "wq", "wk", "rope"],
        output_names=["dq", "dk"],
        source=_QK_BWD,
        header=header,
        ensure_row_contiguous=True,
    )
    return fwd, bwd


def _qk_template(q, k, heads, head_dim, round_mid, layout, *, rope, round_products=False):
    batch, len_q, _ = q.shape
    len_k = k.shape[1]
    return [
        ("T", q.dtype),
        ("LQ", len_q),
        ("LK", len_k),
        ("H", heads),
        ("D", head_dim),
        ("NQ", batch * len_q * heads),
        ("NK", batch * len_k * heads),
        ("ROUND_MID", bool(round_mid)),
        ("ROUND_PRODUCTS", round_products),
        ("ANIMA_TABLE", layout == "anima"),
        ("BATCHED_TABLE", rope.ndim == 5),
        ("NO_ROPE", layout == "none"),
    ]


def _sin_cos(rope, head_dim, layout, dtype):
    """(sin, cos) as (1 or B, L, 1, D/2) float32 from either table layout (Anima's rounded to ``dtype`` first)."""
    half = head_dim // 2
    if layout == "anima":
        table = rope[None] if rope.ndim == 4 else rope
        cos = table[..., 0, 0].astype(dtype).astype(mx.float32)
        sin = table[..., 1, 0].astype(dtype).astype(mx.float32)
        return sin[:, :, None, :], cos[:, :, None, :]
    return rope[None, :, None, :half], rope[None, :, None, half:]


def _qk_ops_forward(x, w, rope, heads, head_dim, eps, round_mid, layout="moss"):
    batch, length, _ = x.shape
    x32 = x.reshape(batch, length, heads, head_dim).astype(mx.float32)
    inv = mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    if round_mid:
        y = (w * (x32 * inv).astype(x.dtype).astype(mx.float32)).astype(x.dtype).astype(mx.float32)
    else:
        y = w * (x32 * inv)
    if layout == "none":
        return y.astype(x.dtype).transpose(0, 2, 1, 3)
    half = head_dim // 2
    sin, cos = _sin_cos(rope, head_dim, layout, x.dtype)
    y0, y1 = y[..., :half], y[..., half:]
    z = mx.concatenate([y0 * cos - y1 * sin, y1 * cos + y0 * sin], axis=-1)
    return z.astype(x.dtype).transpose(0, 2, 1, 3)


def _qk_pre_rope_grad(x, g, rope, heads, head_dim, round_mid, layout="moss"):
    """(x in float32 per head, the gradient at the norm output) from the gradient at the RoPE output."""
    batch, length, _ = x.shape
    x32 = x.reshape(batch, length, heads, head_dim).astype(mx.float32)
    g = g.astype(mx.float32).transpose(0, 2, 1, 3)
    if layout == "none":
        return x32, g
    half = head_dim // 2
    sin, cos = _sin_cos(rope, head_dim, layout, x.dtype)
    g0, g1 = g[..., :half], g[..., half:]
    dy = mx.concatenate([g0 * cos + g1 * sin, g1 * cos - g0 * sin], axis=-1)
    if round_mid:
        dy = dy.astype(x.dtype).astype(mx.float32)
    return x32, dy


def _qk_ops_backward(x, g, w, rope, heads, head_dim, eps, round_mid, layout="moss"):
    x32, dy = _qk_pre_rope_grad(x, g, rope, heads, head_dim, round_mid, layout)
    n = mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    meangwx = mx.mean(x32 * w * dy, axis=-1, keepdims=True)
    dx = dy * w * n - x32 * meangwx * (n * n * n)
    return dx.astype(x.dtype).reshape(x.shape)


def _qk_weight_grad(x, g, w, rope, heads, head_dim, eps, round_mid, layout="moss"):
    """The norm weight's gradient, sum over rows of dy * x * n in float32 (what ``mx.fast.rms_norm``'s VJP sums).

    Plain ops, returned lazily: when the weight is frozen (MOSS and Anima LoRA) nothing consumes it and MLX never
    computes it; a run that trains the norms (a full fine-tune) gets the real gradient."""
    x32, dy = _qk_pre_rope_grad(x, g, rope, heads, head_dim, round_mid, layout)
    n = mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return mx.sum(dy * x32 * n, axis=(0, 1, 2)).astype(w.dtype)


def _metal_forward(q, k, wq, wk, rope, heads, head_dim, eps, round_mid, layout, *, round_products=False):
    fwd, _ = _qk_kernels(eps)
    batch, len_q, _ = q.shape
    len_k = k.shape[1]
    return tuple(
        fwd(
            inputs=[q, k, wq, wk, rope],
            template=_qk_template(q, k, heads, head_dim, round_mid, layout, rope=rope, round_products=round_products),
            grid=(batch * (len_q + len_k) * heads * 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, heads, len_q, head_dim), (batch, heads, len_k, head_dim)],
            output_dtypes=[q.dtype, q.dtype],
        )
    )


def inference_qk(
    q: mx.array, k: mx.array, wq: mx.array, wk: mx.array, rope: mx.array, *, heads: int, eps: float, round_products: bool
) -> tuple[mx.array, mx.array] | None:
    """BF16 [sin | cos] inference. Return None for callers to run their native QK path.

    Keep weights and the table in BF16. MOSS rounds each RoPE product before summation.
    Training continues to use qk_norm_rope and its analytic VJP.
    """
    if (
        q.ndim != 3 or not q.size or q.size >= 2**32
        or q.shape != k.shape or q.shape[-1] != heads * 128
        or wq.shape != (128,) or wk.shape != (128,) or rope.shape != (1, q.shape[1], 128)
        or not (q.dtype == k.dtype == wq.dtype == wk.dtype == rope.dtype == mx.bfloat16)
        or default_backend() != "metal"
    ):
        return None
    return _metal_forward(q, k, wq, wk, rope, heads, 128, float(eps), True, "moss", round_products=round_products)


@lru_cache(maxsize=None)
def _qk_fn(heads: int, head_dim: int, eps: float, round_mid: bool, backend: str, layout: str = "moss"):
    @mx.custom_function
    def qk_fn(q, k, wq, wk, rope):
        if backend == "ops":
            return (
                _qk_ops_forward(q, wq, rope, heads, head_dim, eps, round_mid, layout),
                _qk_ops_forward(k, wk, rope, heads, head_dim, eps, round_mid, layout),
            )
        return _metal_forward(q, k, wq, wk, rope, heads, head_dim, eps, round_mid, layout)

    @qk_fn.vjp
    def qk_vjp(primals, cotangents, outputs):
        q, k, wq, wk, rope = primals
        gq, gk = cotangents
        if backend == "ops":
            dq = _qk_ops_backward(q, gq, wq, rope, heads, head_dim, eps, round_mid, layout)
            dk = _qk_ops_backward(k, gk, wk, rope, heads, head_dim, eps, round_mid, layout)
        elif (
            mixed_backward.use_m3_extended() and heads == 16 and head_dim == 128 and not round_mid
            and q.dtype == k.dtype == gq.dtype == gk.dtype == wq.dtype == wk.dtype == mx.float32
            and q.shape[0] == 4 and mixed_backward.aligned_m3_length(q.shape[1])
            and (layout == "anima" or (layout == "none" and 512 <= k.shape[1] <= 1024))
        ):
            return _train_vjp(primals, cotangents, heads, head_dim, eps, layout)
        else:
            _, bwd = _qk_kernels(eps)
            batch, len_q, _ = q.shape
            dq, dk = bwd(
                inputs=[q, k, gq.astype(q.dtype), gk.astype(q.dtype), wq, wk, rope],
                template=_qk_template(q, k, heads, head_dim, round_mid, layout, rope=rope),
                grid=(batch * (len_q + k.shape[1]) * heads * 32, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[q.shape, k.shape],
                output_dtypes=[q.dtype, k.dtype],
            )
        # Norm-weight gradients by plain ops, computed only if a caller trains the weights; the RoPE table is a
        # constant.
        dwq = _qk_weight_grad(q, gq, wq, rope, heads, head_dim, eps, round_mid, layout)
        dwk = _qk_weight_grad(k, gk, wk, rope, heads, head_dim, eps, round_mid, layout)
        return dq, dk, dwq, dwk, mx.zeros_like(rope)

    return qk_fn


def qk_norm_rope(
    q: mx.array,
    k: mx.array,
    weight_q: mx.array,
    weight_k: mx.array,
    rope: mx.array | None,
    *,
    heads: int,
    eps: float,
    backend: str | None = None,
    rope_layout: str = "moss",
) -> tuple[mx.array, mx.array]:
    """RMSNorm per head + rotate-half RoPE for Q and K, returned head-major ``(B, H, L, D)`` in the input dtype.

    ``q``/``k`` are the projection outputs ``(B, L, H*D)``; ``weight_*`` the norm weights ``(D,)``. ``rope`` is MOSS's
    table ``(1, L, D)`` as ``[sin | cos]`` (``rope_layout="moss"``) or Anima's shared or per-image
    ``([B,] >= L, D/2, 2, 2)`` rotation matrices
    ``[[cos, -sin], [sin, cos]]`` (``rope_layout="anima"``; its entries are rounded to the input dtype before use, as
    ``anima_dit.apply_rotary_pos_emb`` does). ``rope_layout="none"`` (``rope`` ignored) is the norm alone, for
    cross-attention, where ``k`` may have another length than ``q``. The norm output is rounded to the input dtype
    when the weights are not float32, as ``mx.fast.rms_norm`` does.
    """
    batch, length, width = q.shape
    head_dim = width // heads
    same = k.shape == q.shape or (rope_layout == "none" and k.ndim == 3 and k.shape[::2] == q.shape[::2])
    if not same or k.dtype != q.dtype or width != heads * head_dim or head_dim % 64:
        raise ValueError(f"qk_norm_rope shapes q={q.shape} k={k.shape} heads={heads} layout={rope_layout}")
    if weight_q.shape != (head_dim,) or weight_k.shape != (head_dim,):
        raise ValueError(f"qk_norm_rope weights {weight_q.shape}/{weight_k.shape}")
    if rope_layout == "anima":
        if (rope.ndim not in (4, 5) or (rope.ndim == 5 and rope.shape[0] != batch)
                or rope.shape[-4] < length or rope.shape[-3:] != (head_dim // 2, 2, 2)):
            raise ValueError(f"qk_norm_rope Anima table {rope.shape} for q={q.shape}, head_dim {head_dim}")
        table = mx.contiguous(rope[..., :length, :, :, :].astype(mx.float32))
    elif rope_layout == "moss":
        if rope.shape != (1, length, head_dim):
            raise ValueError(f"qk_norm_rope table {rope.shape}")
        table = rope.reshape(length, head_dim).astype(mx.float32)
    elif rope_layout == "none":
        table = mx.zeros((1,), dtype=mx.float32)  # not read
    else:
        raise ValueError(f"rope_layout must be 'moss', 'anima' or 'none', got {rope_layout!r}")
    round_mid = weight_q.dtype != mx.float32 and q.dtype != mx.float32
    fn = _qk_fn(heads, head_dim, float(eps), round_mid, backend or default_backend(), rope_layout)
    return fn(q, k, weight_q.astype(mx.float32), weight_k.astype(mx.float32), table)


def default_backend() -> str:
    return "metal" if mx.default_device() == mx.gpu and mx.metal.is_available() else "ops"


_PROBE_RESULT: tuple[bool, str | None] | None = None


def probe() -> tuple[bool, str | None]:
    """Build and run the kernel once per table layout (and norm-only with a shorter k) on a small case and compare
    forward and VJP with the ``ops`` backend (same maths): ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _PROBE_RESULT
    if default_backend() != "metal":
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261210), 6)
        batch, length, heads, head_dim = 2, 13, 3, 128
        q = (mx.random.normal((batch, length, heads * head_dim), key=keys[0]) * 3).astype(mx.bfloat16)
        k = (mx.random.normal((batch, length, heads * head_dim), key=keys[1]) * 2).astype(mx.bfloat16)
        wq = (0.5 + mx.random.uniform(shape=(head_dim,), key=keys[2])).astype(mx.bfloat16)
        wk = (0.5 + mx.random.uniform(shape=(head_dim,), key=keys[3])).astype(mx.bfloat16)
        gq = mx.random.normal((batch, heads, length, head_dim), key=keys[4]).astype(mx.bfloat16)
        gk = mx.random.normal((batch, heads, length, head_dim), key=keys[5]).astype(mx.bfloat16)
        angle = (
            mx.arange(length + 3, dtype=mx.float32)[:, None] * mx.arange(head_dim // 2, dtype=mx.float32)[None] * 0.01
        )
        tables = {
            "moss": mx.concatenate([mx.sin(angle[:length]), mx.cos(angle[:length])], axis=-1)[None],
            "anima": mx.stack([mx.cos(angle), -mx.sin(angle), mx.sin(angle), mx.cos(angle)], axis=-1).reshape(
                length + 3, head_dim // 2, 2, 2
            ),
        }
        cases = {lay: (t, k, gk) for lay, t in tables.items()}
        cases["none"] = (None, k[:, :7], gk[:, :, :7])  # cross-attention: norm only, k shorter than q
        for layout, (table, kk, gkk) in cases.items():
            results = {}
            for backend in ("metal", "ops"):
                out, grads = mx.vjp(
                    lambda a, b, be=backend, t=table, lay=layout: qk_norm_rope(
                        a, b, wq, wk, t, heads=heads, eps=1e-6, backend=be, rope_layout=lay
                    ),
                    [q, mx.contiguous(kk)],
                    [gq, mx.contiguous(gkk)],
                )
                values = [*out, *grads]
                mx.eval(values)
                results[backend] = [x.astype(mx.float32) for x in values]
            for i, (metal_value, ops_value) in enumerate(zip(results["metal"], results["ops"])):
                scale = float(mx.max(mx.abs(ops_value))) + 1e-6
                err = float(mx.max(mx.abs(metal_value - ops_value))) / scale
                if not err <= 2e-2:  # bf16 rounding of a value computed in a different order; also catches NaN
                    _PROBE_RESULT = (
                        False,
                        f"{layout} table: Metal output {i} differs from the ops backend (max rel {err:.3g})",
                    )
                    return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any build or dispatch failure means "use the eager chain"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT
