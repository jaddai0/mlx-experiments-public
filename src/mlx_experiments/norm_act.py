"""Fused Metal kernels for the per-token elementwise and row-norm work around a DiT block's GEMMs.

* ``gelu(x)``: exact (erf) GELU, forward and backward each one pass over memory, float32 math, one rounding. MLX's
  composed ``x * (1 + erf(x / sqrt 2)) / 2`` rounds every intermediate to bf16 and, even compiled, takes about three
  times the memory-bound time at Anima's MLP width.
* ``layer_norm_modulate(x, shift, scale, eps)``: ``LayerNorm(x) * (1 + scale) + shift`` (LayerNorm without affine,
  the adaLN pattern), one pass forward and one backward (which recomputes the row statistics from the x it reads
  anyway); the backward also returns the shift/scale gradients (sums over each group's tokens, via
  per-threadgroup partials). ``shift``/``scale`` hold one row per group of
  consecutive tokens (Anima: one per batch and frame).
* ``rms_norm_modulate(x, weight, shift, scale, eps)``: ``mx.fast.rms_norm(x, weight) * (1 + scale) + shift`` (MOSS's
  adaLN), the same kernels with the mean term dropped; the norm weight is folded into the per-group multiplier in
  float32, so its gradient and scale's come from MLX autodiff through that one small product.

Both keep float32 statistics and accumulation and round once, so they are closer to a float32 evaluation than MLX's
bf16 chain, not bit-identical to it. ``backend="ops"`` (and any device without Metal) uses MLX ops with the same
float32 math, which is what the CPU tests exercise; ``probe()`` compares the two on the GPU.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx

from . import mixed_backward
from .attention import _paste

_SQRT1_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _erf_header() -> str:
    return _paste(["expm1f.h", "erf.h"]) + "\n"


# ---------------------------------------------------------------------------------------------------------- GELU

_GELU_FWD = """
    const uint n = uint(size[0]);
    const uint i0 = thread_position_in_grid.x * 4;
    for (uint j = 0; j < 4; ++j) {
        const uint i = i0 + j;
        if (i < n) {
            const float v = float(x[i]);
            out[i] = T(0.5f * v * (1.0f + erf(v * 0.70710678118654752f)));
        }
    }
"""

_GELU_BWD = """
    const uint n = uint(size[0]);
    const uint i0 = thread_position_in_grid.x * 4;
    for (uint j = 0; j < 4; ++j) {
        const uint i = i0 + j;
        if (i < n) {
            const float v = float(x[i]);
            const float cdf = 0.5f * (1.0f + erf(v * 0.70710678118654752f));
            const float pdf = 0.3989422804014327f * metal::exp(-0.5f * v * v);
            #ifdef MFLUX_REPLAY
            activation[i] = bfloat(v * cdf);
            dx[i] = bfloat(float(dy[i]) * (cdf + v * pdf));
            #else
            dx[i] = T(float(dy[i]) * (cdf + v * pdf));
            #endif
        }
    }
"""


@lru_cache(maxsize=None)
def _gelu_kernels():
    header = _erf_header()
    fwd = mx.fast.metal_kernel(
        name="fused_gelu_fwd",
        input_names=["x", "size"],
        output_names=["out"],
        source=_GELU_FWD,
        header=header,
        ensure_row_contiguous=True,
    )
    bwd = mx.fast.metal_kernel(
        name="fused_gelu_bwd",
        input_names=["x", "dy", "size"],
        output_names=["dx"],
        source=_GELU_BWD,
        header=header,
        ensure_row_contiguous=True,
    )
    return fwd, bwd


def _gelu_ops(x):
    v = x.astype(mx.float32)
    return (0.5 * v * (1.0 + mx.erf(v * _SQRT1_2))).astype(x.dtype)


def _gelu_ops_bwd(x, dy):
    v = x.astype(mx.float32)
    cdf = 0.5 * (1.0 + mx.erf(v * _SQRT1_2))
    pdf = _INV_SQRT_2PI * mx.exp(-0.5 * v * v)
    return (dy.astype(mx.float32) * (cdf + v * pdf)).astype(x.dtype)


def _launch_1d(n: int):
    threads = (n + 3) // 4
    return (max(256, (threads + 255) // 256 * 256), 1, 1), (256, 1, 1)


@lru_cache(maxsize=None)
def _gelu_fn(backend: str):
    @mx.custom_function
    def gelu_fn(x):
        if backend == "ops":
            return _gelu_ops(x)
        fwd, _ = _gelu_kernels()
        grid, tg = _launch_1d(x.size)
        return fwd(
            inputs=[x, mx.array([x.size], dtype=mx.int32)],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=tg,
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]

    @gelu_fn.vjp
    def gelu_vjp(primals, cotangents, outputs):
        x = primals[0] if isinstance(primals, (list, tuple)) else primals
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        if backend == "ops":
            return (_gelu_ops_bwd(x, dy),)
        _, bwd = _gelu_kernels()
        grid, tg = _launch_1d(x.size)
        dx = bwd(
            inputs=[x, dy.astype(x.dtype), mx.array([x.size], dtype=mx.int32)],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=tg,
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
        return (dx,)

    return gelu_fn


def default_backend() -> str:
    return "metal" if mx.default_device() == mx.gpu and mx.metal.is_available() else "ops"


def gelu(x: mx.array, backend: str | None = None) -> mx.array:
    """Exact (erf) GELU with fused forward and backward kernels (module docstring)."""
    return _gelu_fn(backend or default_backend())(x)


@mx.checkpoint
def checkpointed_gelu_linear(hidden, weight):
    """Recreate the GELU input to dW without retaining an extra full-width MLP activation.

    Pass the projection weight explicitly so it stays trainable. Its VJP
    consumes the activation and weight, without needing the projection output.
    """
    from . import frozen_gemm

    return frozen_gemm.linear(gelu(hidden), weight)


# ------------------------------------------------------------------------------------------- LayerNorm + modulate

_LNM_HEADER = """
// sum of a and of b over the 256-thread threadgroup (8 simdgroups); every thread gets both totals
inline float2 tg_sum2(float a, float b, threadgroup float* red, uint sg, uint ln) {
    a = metal::simd_sum(a);
    b = metal::simd_sum(b);
    if (ln == 0) { red[sg] = a; red[8 + sg] = b; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float at = 0.0f;
    float bt = 0.0f;
    for (int w = 0; w < 8; ++w) { at += red[w]; bt += red[8 + w]; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return float2(at, bt);
}
"""

# One threadgroup of 256 threads per token row; each thread holds D / 256 values in registers; two-pass mean and
# variance in float32 (RMS: no mean, the mean square).
_LNM_FWD = """
    constexpr int PER = D / 256;
    const uint row = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ln = thread_index_in_simdgroup;
    const uint grp = row / uint(rows_per_group[0]);
    threadgroup float red[16];
    float v[PER];
    float s = 0.0f;
    for (int j = 0; j < PER; ++j) { v[j] = float(x[size_t(row) * D + t + 256 * j]); s += v[j]; }
    const float mean = RMS ? 0.0f : tg_sum2(s, 0.0f, red, sg, ln).x / float(D);
    float q = 0.0f;
    for (int j = 0; j < PER; ++j) { const float d = v[j] - mean; q += d * d; }
    const float rstd = metal::precise::rsqrt(tg_sum2(q, 0.0f, red, sg, ln).x / float(D) + EPS);
    for (int j = 0; j < PER; ++j) {
        const int c = t + 256 * j;
        const float sc = float(scale[size_t(grp) * D + c]);
        const float sh = float(shift[size_t(grp) * D + c]);
        out[size_t(row) * D + c] = T((v[j] - mean) * rstd * (1.0f + sc) + sh);
    }
"""

# One threadgroup per block of RB consecutive rows of one group: the row statistics again (x is read anyway), dx
# row by row, and the block's partial sums of dy * xhat (scale gradient) and dy (shift gradient) per column,
# finished by a sum over blocks outside the kernel.
_LNM_BWD = """
    constexpr int PER = D / 256;
    const uint blk = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ln = thread_index_in_simdgroup;
    const uint grp = (blk * RB) / uint(rows_per_group[0]);
    threadgroup float red[16];
    float ps[PER];
    float ph[PER];
    float g1[PER];
    for (int j = 0; j < PER; ++j) {
        ps[j] = 0.0f;
        ph[j] = 0.0f;
        g1[j] = 1.0f + float(scale[size_t(grp) * D + t + 256 * j]);
    }
    for (int r = 0; r < RB; ++r) {
        const size_t row = size_t(blk) * RB + r;
        float v[PER];
        float dv[PER];
        float s = 0.0f;
        for (int j = 0; j < PER; ++j) {
            v[j] = float(x[row * D + t + 256 * j]);
            dv[j] = float(dy[row * D + t + 256 * j]);
            s += v[j];
        }
        const float mean = RMS ? 0.0f : tg_sum2(s, 0.0f, red, sg, ln).x / float(D);
        float q = 0.0f;
        for (int j = 0; j < PER; ++j) { const float d = v[j] - mean; q += d * d; }
        const float rstd = metal::precise::rsqrt(tg_sum2(q, 0.0f, red, sg, ln).x / float(D) + EPS);
        float a = 0.0f;
        float b = 0.0f;
        for (int j = 0; j < PER; ++j) {
            v[j] = (v[j] - mean) * rstd;  // xhat
            #ifdef MFLUX_REPLAY
            normed[row * D + t + 256 * j] = bfloat(v[j] * g1[j] + shift[size_t(grp) * D + t + 256 * j]);
            #endif
            const float g = dv[j] * g1[j];
            a += g;
            b += g * v[j];
            ps[j] += dv[j] * v[j];
            ph[j] += dv[j];
        }
        const float2 ab = tg_sum2(a, b, red, sg, ln) / float(D);
        for (int j = 0; j < PER; ++j) {
            dx[row * D + t + 256 * j] = T(rstd * (dv[j] * g1[j] - (RMS ? 0.0f : ab.x) - v[j] * ab.y));
        }
    }
    for (int j = 0; j < PER; ++j) {
        dscale_part[size_t(blk) * D + t + 256 * j] = ps[j];
        dshift_part[size_t(blk) * D + t + 256 * j] = ph[j];
    }
"""


@lru_cache(maxsize=None)
def _lnm_kernels(eps: float, rms: bool = False, *, replay: bool = False):
    header = (f"constant constexpr float EPS = {float(eps)!r}f;\n"
              f"constant constexpr bool RMS = {'true' if rms else 'false'};\n" + _LNM_HEADER)
    kind = "rms" if rms else "ln"
    fwd = mx.fast.metal_kernel(
        name=f"fused_{kind}_modulate_fwd",
        input_names=["x", "shift", "scale", "rows_per_group"],
        output_names=["out"],
        source=_LNM_FWD,
        header=header,
        ensure_row_contiguous=True,
    )
    bwd = mx.fast.metal_kernel(
        name=f"fused_{kind}_modulate_bwd" + ("_replay" if replay else ""),
        input_names=["x", "dy", "scale", "rows_per_group"] + (["shift"] if replay else []),
        output_names=["dx", "dscale_part", "dshift_part"] + (["normed"] if replay else []),
        source=_LNM_BWD,
        header=header + ("\n#define MFLUX_REPLAY\n" if replay else ""),
        ensure_row_contiguous=True,
    )
    return fwd, bwd


def _row_block(rows_per_group: int) -> int:
    for rb in (16, 8, 4, 2, 1):
        if rows_per_group % rb == 0:
            return rb
    return 1


def _lnm_ops_stats(x2, eps, rms=False):
    v = x2.astype(mx.float32)
    mean = mx.zeros((v.shape[0], 1), dtype=mx.float32) if rms else mx.mean(v, axis=-1, keepdims=True)
    rstd = mx.rsqrt(mx.mean(mx.square(v - mean), axis=-1, keepdims=True) + eps)
    return v, mean, rstd


def _lnm_ops(x2, shift2, scale2, rows_per_group, eps, rms=False):
    v, mean, rstd = _lnm_ops_stats(x2, eps, rms)
    groups = shift2.shape[0]
    xh = ((v - mean) * rstd).reshape(groups, rows_per_group, -1)
    y = xh * (1.0 + scale2.astype(mx.float32)[:, None, :]) + shift2.astype(mx.float32)[:, None, :]
    return y.reshape(x2.shape).astype(x2.dtype)


def _lnm_ops_bwd(x2, dy2, scale2, rows_per_group, eps, rms=False):
    v, mean, rstd = _lnm_ops_stats(x2, eps, rms)
    groups, d = scale2.shape
    xh = (v - mean) * rstd
    dyf = dy2.astype(mx.float32)
    g = (dyf.reshape(groups, rows_per_group, d) * (1.0 + scale2.astype(mx.float32)[:, None, :])).reshape(x2.shape)
    a = 0.0 if rms else mx.mean(g, axis=-1, keepdims=True)
    b = mx.mean(g * xh, axis=-1, keepdims=True)
    dx = (rstd * (g - a - xh * b)).astype(x2.dtype)
    dscale = mx.sum((dyf * xh).reshape(groups, rows_per_group, d), axis=1)
    dshift = mx.sum(dyf.reshape(groups, rows_per_group, d), axis=1)
    return dx, dscale, dshift


@lru_cache(maxsize=None)
def _lnm_fn(eps: float, backend: str, rms: bool = False):
    @mx.custom_function
    def lnm_fn(x, shift, scale):
        d = x.shape[-1]
        x2 = x.reshape(-1, d)
        shift2, scale2 = shift.reshape(-1, d), scale.reshape(-1, d)
        rows_per_group = x2.shape[0] // shift2.shape[0]
        if backend == "ops":
            return _lnm_ops(x2, shift2, scale2, rows_per_group, eps, rms).reshape(x.shape)
        fwd, _ = _lnm_kernels(eps, rms)
        rows = x2.shape[0]
        out = fwd(
            inputs=[x2, shift2, scale2, mx.array([rows_per_group], dtype=mx.int32)],
            template=[("T", x.dtype), ("D", d)],
            grid=(rows * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x2.shape],
            output_dtypes=[x.dtype],
        )[0]
        return out.reshape(x.shape)

    @lnm_fn.vjp
    def lnm_vjp(primals, cotangents, outputs):
        x, shift, scale = primals
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        d = x.shape[-1]
        x2, dy2 = x.reshape(-1, d), dy.astype(x.dtype).reshape(-1, d)
        shift2, scale2 = shift.reshape(-1, d), scale.reshape(-1, d)
        groups = shift2.shape[0]
        rows_per_group = x2.shape[0] // groups
        if backend == "ops":
            dx, dscale, dshift = _lnm_ops_bwd(x2, dy2, scale2, rows_per_group, eps, rms)
        else:
            dx, dscale, dshift = _lnm_metal_vjp(x2, dy2, scale2, eps, rms=rms)
        return (
            dx.reshape(x.shape),
            dshift.reshape(shift.shape).astype(shift.dtype),
            dscale.reshape(scale.shape).astype(scale.dtype),
        )

    return lnm_fn


def _lnm_metal_vjp(x, dy, scale, eps, *, rms=False, replay_shift=None):
    # All rows of a reduction block use the same scale and shift.
    rows, d = x.shape
    groups = scale.shape[0]
    rows_per_group = rows // groups
    rb = _row_block(rows_per_group)
    blocks = rows // rb
    replay = replay_shift is not None
    _, bwd = _lnm_kernels(eps, rms, replay=replay)
    dx, ps, ph, *extra = bwd(
        inputs=[x, dy, scale, mx.array([rows_per_group], dtype=mx.int32)] + ([replay_shift] if replay else []),
        template=[("T", x.dtype), ("D", d), ("RB", rb)],
        grid=(blocks * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (blocks, d), (blocks, d)] + ([x.shape] if replay else []),
        output_dtypes=[x.dtype, mx.float32, mx.float32] + ([mx.bfloat16] if replay else []),
    )
    dscale = mx.sum(ps.reshape(groups, blocks // groups, d), axis=1)
    dshift = mx.sum(ph.reshape(groups, blocks // groups, d), axis=1)
    return dx, dscale, dshift, *extra


def lnm_supported(x: mx.array, shift: mx.array, scale: mx.array) -> bool:
    d = x.shape[-1]
    if d % 256 or d > 8192 or shift.shape != scale.shape or shift.shape[-1] != d:
        return False
    groups = shift.size // d
    return groups > 0 and (x.size // d) % groups == 0


def layer_norm_modulate(
    x: mx.array, shift: mx.array, scale: mx.array, eps: float = 1e-6, backend: str | None = None
) -> mx.array:
    """``LayerNorm(x) * (1 + scale) + shift`` with one fused pass each way (module docstring). ``shift``/``scale``
    have one ``x.shape[-1]`` row per group of consecutive token rows of ``x`` (any shape whose size is a multiple)."""
    return _lnm_fn(float(eps), backend or default_backend())(x, shift, scale)


@lru_cache(maxsize=8)
def _prenorm_projection(eps: float):
    from . import frozen_gemm

    @mx.checkpoint
    def project(x, shift, scale, weight):
        # The projection VJP needs its input. Checkpointing just the norm would
        # still keep that activation live. The projection output is not needed
        # to compute its derivatives, so we can replay only the normalization.
        normalized = layer_norm_modulate(x, shift, scale, eps=eps)
        return frozen_gemm.linear(normalized, weight)

    return project


def checkpointed_prenorm_linear(x, shift, scale, weight, *, eps: float = 1e-6):
    """Project a modulated, non-affine LayerNorm. All four inputs remain differentiable."""
    if not lnm_supported(x, shift, scale):
        raise ValueError("unsupported modulated LayerNorm shape for selective checkpointing")
    if _can_replay(x, shift, scale, weight):
        mixed_backward.record("norm_replay")
        return _replay_projection(float(eps), mlp=False)(x, shift, scale, weight)
    return _prenorm_projection(float(eps))(x, shift, scale, weight)


@lru_cache(maxsize=1)
def _gelu_replay_kernel():
    return mx.fast.metal_kernel(
        name="fused_gelu_bwd_replay",
        input_names=["x", "dy", "size"],
        output_names=["dx", "activation"],
        source=_GELU_BWD,
        header=_erf_header() + "\n#define MFLUX_REPLAY\n",
        ensure_row_contiguous=True,
    )


def _can_replay(x, shift, scale, weight):
    if not mixed_backward.use_m3_extended():
        return False
    from . import frozen_gemm

    return (
        frozen_gemm.ENABLED and default_backend() == "metal"
        and x.dtype == shift.dtype == scale.dtype == mx.float32 and weight.dtype == mx.bfloat16
        and x.shape[-1] == 2048 and weight.shape[1:] == (2048,) and shift.size == 4 * 2048
        and lnm_supported(x, shift, scale) and frozen_gemm._extended_projection(x, weight.shape[0])
    )


@lru_cache(maxsize=64)
def _replay_projection(eps, mlp, *, joint=False, pair_grid=None):
    """Reconstruct the BF16 inputs to dW inside the corresponding activation derivatives."""
    from . import frozen_gemm

    @mx.custom_function
    def project(x, shift, scale, w, *down):
        normalized = layer_norm_modulate(x, shift, scale, eps=eps)
        if not mlp:
            return frozen_gemm.nt(normalized, w)
        if joint:
            from . import gelu_projection

            hidden, activation = gelu_projection.project(normalized, w)
        else:
            hidden = frozen_gemm.nt(normalized, w)
            activation = gelu(hidden)
        return frozen_gemm.nt(activation, down[0]), mx.stop_gradient(hidden)

    @project.vjp
    def grad(primals, cotangents, outputs):
        x, shift, scale, w, *down = primals
        dy = (cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents).astype(mx.bfloat16)
        dh = dy
        extra = ()
        if mlp:
            hidden = outputs[1]
            if joint:
                from . import gelu_projection

                dh, act = gelu_projection.project(dy, down[0], hidden, pair_grid=pair_grid)
            else:
                grid, group = _launch_1d(hidden.size)
                dh, act = _gelu_replay_kernel()(
                    inputs=[hidden, frozen_gemm.nn(dy, down[0], fp32=True), mx.array([hidden.size], dtype=mx.int32)],
                    template=[("T", hidden.dtype)],
                    grid=grid, threadgroup=group,
                    output_shapes=[hidden.shape, hidden.shape],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
            extra = (frozen_gemm.mixed_weight_gradient(act, dy),)
        d = x.shape[-1]
        if pair_grid is not None:
            from . import paired_gradient

            mixed_backward.record("paired_mlp")
            incoming = paired_gradient.input_gradient(dh, w, pair_grid)
        else:
            incoming = frozen_gemm.nn(dh, w, fp32=True)
        dx, ds, db, normed = _lnm_metal_vjp(
            x.reshape(-1, d), incoming.reshape(-1, d), scale.reshape(-1, d), eps,
            replay_shift=shift.reshape(-1, d),
        )
        dw = frozen_gemm.mixed_weight_gradient(normed.reshape(x.shape), dh)
        return dx.reshape(x.shape), db.reshape(shift.shape), ds.reshape(scale.shape), dw, *extra

    return project


def replay_mlp(x, shift, scale, eps, up, down, *, pair_grid: tuple[int, int] | None = None):
    """Return None when either projection needs the regular checkpoint path."""
    if not _can_replay(x, shift, scale, up) or down.dtype != mx.bfloat16 or down.shape != (2048, 8192) or up.shape[0] != 8192:
        return None
    mixed_backward.record("block_replay")
    if mixed_backward.use_m3_principal():
        mixed_backward.record("joint_mlp")
        fn = _replay_projection(float(eps), mlp=True, joint=True, pair_grid=pair_grid)
        return fn(x, shift, scale, up, down)[0]
    return _replay_projection(float(eps), mlp=True)(x, shift, scale, up, down)[0]


def rms_norm_modulate(
    x: mx.array, weight: mx.array | None, shift: mx.array, scale: mx.array, eps: float = 1e-6,
    backend: str | None = None,
) -> mx.array:
    """``mx.fast.rms_norm(x, weight, eps) * (1 + scale) + shift`` with one fused pass each way (module docstring).
    ``weight`` (the norm's, shape ``(D,)``, or None) is folded into the multiplier: ``(1 + scale) * weight`` in
    float32, one row per group like ``shift``/``scale``."""
    mult = 1.0 + scale.astype(mx.float32)
    if weight is not None:
        mult = mult * weight.astype(mx.float32)
    return _lnm_fn(float(eps), backend or default_backend(), True)(x, shift, mult - 1.0)


# --------------------------------------------------------------------------------------------------------- probe

_PROBE_RESULT: tuple[bool, str | None] | None = None


def probe() -> tuple[bool, str | None]:
    """Both kernels against the float32 ops path on small shapes (several groups, an odd element count):
    ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _PROBE_RESULT
    if default_backend() != "metal":
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261212), 5)
        x = (mx.random.normal((3, 1001), key=keys[0]) * 2).astype(mx.bfloat16)
        dy = mx.random.normal((3, 1001), key=keys[1]).astype(mx.bfloat16)
        checks = []
        for backend in ("metal", "ops"):
            out, (dx,) = mx.vjp(lambda a, b=backend: gelu(a, backend=b), [x], [dy])
            checks.append((out[0], dx))
        xl = mx.random.normal((2, 1, 4, 24, 512), key=keys[2]).astype(mx.bfloat16)
        sh = (mx.random.normal((2, 1, 512), key=keys[3]) * 0.1).astype(mx.bfloat16)
        sc = (mx.random.normal((2, 1, 512), key=keys[4]) * 0.1).astype(mx.bfloat16)
        dyl = mx.random.normal(xl.shape, key=keys[1]).astype(mx.bfloat16)
        lnm = []
        rmsm = []
        w = (1.0 + 0.1 * mx.random.normal((512,), key=keys[0])).astype(mx.bfloat16)
        for backend in ("metal", "ops"):
            out, grads = mx.vjp(
                lambda a, b, c, k=backend: layer_norm_modulate(a, b, c, 1e-6, backend=k), [xl, sh, sc], [dyl]
            )
            lnm.append((out[0], *grads))
            out, grads = mx.vjp(
                lambda a, b, c, d, k=backend: rms_norm_modulate(a, d, b, c, 1e-6, backend=k), [xl, sh, sc, w], [dyl]
            )
            rmsm.append((out[0], *grads))
        for name, got, ref in [("gelu", a, b) for a, b in zip(*checks)] + [
            ("layer_norm_modulate", a, b) for a, b in zip(*lnm)
        ] + [("rms_norm_modulate", a, b) for a, b in zip(*rmsm)]:
            g, r = got.astype(mx.float32), ref.astype(mx.float32)
            err = float(mx.max(mx.abs(g - r))) / (float(mx.max(mx.abs(r))) + 1e-6)
            if not err <= 2e-2:  # one bf16 rounding apart; also catches NaN
                _PROBE_RESULT = (False, f"{name} kernel differs from the float32 ops path (rel {err:.3g})")
                return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any build or dispatch failure means "use the MLX chain"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT
