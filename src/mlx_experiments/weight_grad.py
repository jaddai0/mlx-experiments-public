"""Trainable-weight matmul whose weight gradient runs on a tuned steel GEMM with a float32 result.

``wmatmul(x, w)`` is ``x @ w.astype(x.dtype)`` forward (the same MLX GEMM, bit for bit) and has a hand VJP:

* ``dx = dy @ w.astype(x.dtype).T`` -- what MLX's own matmul VJP computes;
* ``dw = x2d.T @ dy2d`` -- the reduction over every token, which MLX dispatches to its split-K kernel for LoRA's thin
  shapes (rank 256: 11-12 TFLOPS on the M3 Ultra against 18-19 for a plain tile, diagnostics/mac-speed-2-20261209
  gemm_tiles_lora.json). Here it is MLX's own steel GEMM (the headers shipped with the installed MLX) compiled through
  ``mx.fast.metal_kernel`` with a tile picked for the output shape, accumulated in float32 and written as ``w.dtype``
  directly: for a float32 master weight (LoRA A/B) the bf16 rounding MLX applies before the cast back to float32 is
  gone, so the gradient is closer to float32, not bit-identical to MLX's.

``waddmm(c, x, w, alpha)`` is ``c + alpha * (x @ w.astype(x.dtype))`` as one ``mx.addmm`` (the add happens in the
GEMM's float32 epilogue, rounded once, instead of a rounded GEMM output plus a separate elementwise add that reads and
writes the whole output again), with the same hand VJP plus ``dc = dy``. LoRA uses it for the up projection plus the
frozen layer's output.

``base_and_down(x, w, a)`` is ``(x @ w.T, x @ a.astype(x.dtype))`` -- a frozen layer's output and the LoRA down
projection of the same input -- with a hand VJP whose input gradient is one ``mx.addmm``:
``dx = (d_base @ w) + dh @ a.T`` with the second product added in the GEMM's float32 epilogue, instead of two rounded
GEMM outputs and an elementwise add. ``a``'s gradient goes through ``weight_grad``; ``w``'s is built the same way and
is never evaluated when ``w`` is frozen (nothing consumes it).

The output rows and columns must be multiples of the tile (model widths and LoRA ranks are); the token count (the
reduction) may be anything. Other shapes, devices without Metal and ``backend="ops"`` use MLX's matmul for the weight
gradient, cast to ``w.dtype``.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from . import frozen_gemm
from .attention import backward_header

TN_BODY = """
    // out (M, N) in U = a^T @ b with a (K, M) and b (K, N) row-major in T; M, N multiples of the tile, any K.
    const int M = dims[0];
    const int N = dims[1];
    const int K = dims[2];
    using gemm_kernel = GEMMKernel<T, U, BM, BN, BK, WM, WN, true, false, true, false, float>;
    using loader_a_t = typename gemm_kernel::loader_a_t;
    using loader_b_t = typename gemm_kernel::loader_b_t;
    using mma_t = typename gemm_kernel::mma_t;
    const uint3 tid = threadgroup_position_in_grid;
    const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
    const int tid_x = (tid.x) >> SWZ;
    if (N / BN <= tid_x || M / BM <= tid_y) { return; }
    threadgroup T As[gemm_kernel::tgp_mem_size_a];
    threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
    const size_t c_row = size_t(tid_y) * BM;
    const size_t c_col = size_t(tid_x) * BN;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort ln = thread_index_in_simdgroup;
    thread mma_t mma_op(sg, ln);
    thread loader_a_t loader_a(a + c_row, M, As, sg, ln);
    thread loader_b_t loader_b(b + c_col, N, Bs, sg, ln);
    const int iters = K / BK;
    for (int kk = 0; kk < iters; kk++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    threadgroup_barrier(mem_flags::mem_none);
    const int lbk = K - iters * BK;
    if (lbk > 0) {
      loader_a.load_safe(short2(BM, lbk));
      loader_b.load_safe(short2(BN, lbk));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
    }
    mma_op.store_result(out + c_row * N + c_col, N);
"""


@lru_cache(maxsize=None)
def _tn_kernel():
    return mx.fast.metal_kernel(
        name="weight_grad_tn",
        input_names=["a", "b", "dims"],
        output_names=["out"],
        source=TN_BODY,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


# (BM, BN, BK, WM, WN, swizzle) per output shape class, from gemm_tiles_lora.json (independent copies at the Anima
# rank-256 and MOSS rank-512 shapes) and confirmed in the step A/B: a small tile keeps many threadgroups in flight
# for the thin outputs, a 64 x 64 tile for wide ones.
def _tile(M: int, N: int) -> tuple[int, int, int, int, int, int]:
    if M * N <= 1 << 20:  # e.g. 2048 x 256, 256 x 2048, 1024 x 256
        return (64, 32, 16, 2, 1, 1) if M >= N else (32, 32, 16, 1, 1, 0)
    return (64, 64, 16, 2, 2, 1)


def tn_matmul(a: mx.array, b: mx.array, out_dtype, tile=None) -> mx.array:
    """``a.T @ b`` for 2-D ``a`` (K, M) and ``b`` (K, N) in the same dtype, fp32 accumulation, ``out_dtype`` result."""
    K, M = a.shape
    N = b.shape[1]
    bm, bn, bk, wm, wn, swz = tile or _tile(M, N)
    tm, tn = M // bm, N // bn
    gx, gy = tn << swz, (tm + (1 << swz) - 1) >> swz
    return _tn_kernel()(
        inputs=[a, b, mx.array([M, N, K], dtype=mx.int32)],
        template=[
            ("T", a.dtype),
            ("U", out_dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("SWZ", swz),
        ],
        grid=(gx * 32, gy * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(M, N)],
        output_dtypes=[out_dtype],
    )[0]


def supported(M: int, N: int, dtype) -> bool:
    bm, bn = _tile(M, N)[:2]
    return M % bm == 0 and N % bn == 0 and dtype in (mx.bfloat16, mx.float16) and mx.metal.is_available()


def default_backend() -> str:
    return "metal" if mx.default_device() == mx.gpu and mx.metal.is_available() else "ops"


def weight_grad(x: mx.array, dy: mx.array, w_dtype, backend: str | None = None) -> mx.array:
    """``sum over tokens of x^T dy`` as ``w_dtype``: x (..., k), dy (..., n) -> (k, n)."""
    x2 = x.reshape(-1, x.shape[-1])
    d2 = dy.astype(x.dtype).reshape(-1, dy.shape[-1])
    M, N = x2.shape[1], d2.shape[1]
    if (backend or default_backend()) == "metal" and supported(M, N, x.dtype):
        return tn_matmul(x2, d2, w_dtype)
    return (x2.T @ d2).astype(w_dtype)


@lru_cache(maxsize=None)
def _wmatmul_fn(backend: str):
    @mx.custom_function
    def wmatmul_fn(x, w):
        return x @ w.astype(x.dtype)

    @wmatmul_fn.vjp
    def wmatmul_vjp(primals, cotangent, output):
        x, w = primals
        dy = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
        dx = dy.astype(x.dtype) @ w.astype(x.dtype).T
        return dx, weight_grad(x, dy, w.dtype, backend)

    return wmatmul_fn


def wmatmul(x: mx.array, w: mx.array, backend: str | None = None) -> mx.array:
    """``x @ w.astype(x.dtype)`` with the weight gradient on the tuned steel GEMM (module docstring)."""
    return _wmatmul_fn(backend or default_backend())(x, w)


@lru_cache(maxsize=None)
def _waddmm_fn(alpha: float, backend: str):
    @mx.custom_function
    def waddmm_fn(c, x, w):
        return mx.addmm(c, x, w.astype(x.dtype), alpha=alpha, beta=1.0)

    @waddmm_fn.vjp
    def waddmm_vjp(primals, cotangent, output):
        c, x, w = primals
        dy = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
        dys = dy if alpha == 1.0 else alpha * dy  # exact skip at 1.0
        dx = dys.astype(x.dtype) @ w.astype(x.dtype).T
        return dy.astype(c.dtype), dx, weight_grad(x, dys, w.dtype, backend)

    return waddmm_fn


@lru_cache(maxsize=None)
def _base_and_down_fn(backend: str, tiles: bool = False):
    # tiles: the frozen weight's forward and input-gradient GEMMs on frozen_gemm's tuned tile (same maths, the same
    # float32 accumulation; MLX's matmul wherever frozen_gemm.choose keeps MLX's own tile)
    base_mm = frozen_gemm.nt if tiles else (lambda x, w: x @ w.T)
    dx_mm = frozen_gemm.nn if tiles else (lambda d, w: d @ w)

    @mx.custom_function
    def base_and_down_fn(x, w, a):
        return base_mm(x, w), x @ a.astype(x.dtype)

    @base_and_down_fn.vjp
    def base_and_down_vjp(primals, cotangents, outputs):
        x, w, a = primals
        d_base, dh = (v.astype(x.dtype) for v in cotangents)
        dx = mx.addmm(dx_mm(d_base, w), dh, a.astype(x.dtype).T)
        dw = weight_grad(d_base, x, w.dtype, backend)  # (out, in); lazy, unused for a frozen layer
        return dx, dw, weight_grad(x, dh, a.dtype, backend)

    return base_and_down_fn


def base_and_down(x: mx.array, w: mx.array, a: mx.array, backend: str | None = None) -> tuple[mx.array, mx.array]:
    """``(x @ w.T, x @ a.astype(x.dtype))`` with the input gradient as one addmm (module docstring); ``w`` (out, in) in
    ``x``'s dtype, ``a`` (in, r). With ``frozen_gemm.ENABLED`` on the Metal backend the frozen weight's two GEMMs run
    on its tuned tile."""
    backend = backend or default_backend()
    return _base_and_down_fn(backend, bool(frozen_gemm.ENABLED) and backend == "metal")(x, w, a)


def waddmm(c: mx.array, x: mx.array, w: mx.array, alpha: float = 1.0, backend: str | None = None) -> mx.array:
    """``c + alpha * (x @ w.astype(x.dtype))`` as one GEMM with the add in its epilogue, hand VJP (module docstring).
    ``c`` has the output's shape and ``x``'s dtype."""
    return _waddmm_fn(float(alpha), backend or default_backend())(c, x, w)


_PROBE_RESULT: tuple[bool, str | None] | None = None


def probe() -> tuple[bool, str | None]:
    """Run the kernel once per tile class (an unaligned token count included) against MLX's matmul in float32:
    ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _PROBE_RESULT
    if default_backend() != "metal":
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261211), 2)
        for tokens, M, N in ((200, 256, 64), (203, 64, 256), (77, 128, 128), (130, 1024, 1088)):
            a = mx.random.normal((tokens, M), key=keys[0]).astype(mx.bfloat16)
            b = mx.random.normal((tokens, N), key=keys[1]).astype(mx.bfloat16)
            got = tn_matmul(a, b, mx.float32)
            ref = a.astype(mx.float32).T @ b.astype(mx.float32)
            err = float(mx.max(mx.abs(got - ref))) / (float(mx.max(mx.abs(ref))) + 1e-6)
            if not err <= 1e-4:  # float32 accumulation in another order; also catches NaN and a bad tail
                _PROBE_RESULT = (False, f"weight-gradient GEMM {tokens}x{M}x{N} differs from float32 (rel {err:.3g})")
                return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any build or dispatch failure means "use MLX's matmul"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT


_ADD_PROBE_RESULT: tuple[bool, str | None] | None = None


def add_probe() -> tuple[bool, str | None]:
    """``waddmm`` and ``base_and_down`` on the GPU against float32 (outputs and every gradient) on a LoRA-like case
    with an unaligned token count: ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _ADD_PROBE_RESULT
    if default_backend() != "metal":
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _ADD_PROBE_RESULT is not None:
        return _ADD_PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261212), 4)
        c = mx.random.normal((1, 203, 256), key=keys[0]).astype(mx.bfloat16)
        x = mx.random.normal((1, 203, 64), key=keys[1]).astype(mx.bfloat16)
        w = mx.random.normal((64, 256), key=keys[2]) * 0.1
        dy = mx.random.normal((1, 203, 256), key=keys[3]).astype(mx.bfloat16)
        got_out, got = mx.vjp(lambda a, b, cc: waddmm(a, b, cc), [c, x, w], [dy])
        f32 = [v.astype(mx.float32) for v in (c, x, w, dy)]
        ref_out, ref = mx.vjp(lambda a, b, cc: a + b @ cc, f32[:3], [f32[3]])
        wb = (mx.random.normal((256, 64), key=keys[2]) * 0.1).astype(mx.bfloat16)  # frozen (out, in)
        a = w[:, :32]  # LoRA down (in, r)
        got_bd_out, got_bd = mx.vjp(lambda b, ww, cc: base_and_down(b, ww, cc), [x, wb, a], [dy, c[..., :32]])
        f32b = [v.astype(mx.float32) for v in (x, wb, a, dy, c[..., :32])]
        ref_bd_out, ref_bd = mx.vjp(lambda b, ww, cc: (b @ ww.T, b @ cc), f32b[:3], f32b[3:])
        pairs = zip([*got_out, *got, *got_bd_out, *got_bd], [*ref_out, *ref, *ref_bd_out, *ref_bd])
        for i, (g, r) in enumerate(pairs):
            err = float(mx.max(mx.abs(g.astype(mx.float32) - r))) / (float(mx.max(mx.abs(r))) + 1e-6)
            if not err <= 2e-2:  # bf16 rounding; also catches NaN
                _ADD_PROBE_RESULT = (False, f"fused LoRA add output {i} differs from float32 (rel {err:.3g})")
                return _ADD_PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any failure means "keep the separate add"
        _ADD_PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _ADD_PROBE_RESULT
    _ADD_PROBE_RESULT = (True, None)
    return _ADD_PROBE_RESULT
