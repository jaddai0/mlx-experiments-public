"""Frozen-layer GEMMs on a tuned steel tile: ``x @ w.T`` (the forward, NT) and ``dy @ w`` (the input gradient, NN).

MLX picks one tile for these on the M3 Ultra (64 x 64 x 16 with 2 simdgroups). Its own steel GEMM headers (shipped with
the installed MLX) compiled through ``mx.fast.metal_kernel`` with a 2 x 2-simdgroup tile run the frozen projections'
forward 8-15% faster at the training shapes (diagnostics/mac-speed-2-20261209/gemm_tiles_anima.json, _moss.json;
diagnostics/mac-speed-3-20261209 for the token counts and tiles chosen here). Same inputs, bf16 operands, float32
accumulation in the same K order per output element, one bf16 rounding of the result: the output differs from MLX's
only where the two kernels' simdgroup MMAs group the K partial sums differently (float32 rounding).

Shapes: the token count M (rows of x / dy, every leading dimension flattened) may be anything -- a tile that runs past
it loads zeros and stores only the rows that exist, as MLX's own edge path does. The output columns must be a
multiple of the tile's BN and the reduction a multiple of BK (model widths are). Anything else, a dtype other than
bf16/fp16, or a device without Metal falls back to MLX's matmul. ``ENABLED`` is the process switch the trainers set
behind ``probe()``.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx import nn as mlx_nn

from . import cpu_split, mixed_backward
from .attention import backward_header

ENABLED = False  # the trainers' switch (callers read it); the functions below do not
NN_ENABLED = True  # with ENABLED: the input-gradient GEMM (dy @ w) on the tuned tile too (False: MLX's matmul)

_GEMM = """
    // out (M, N) = a (M, K) @ (TB ? b(N, K)^T : b(K, N)); any M, N % BN == 0, K % BK == 0.
    const int M = dims[0];
    const int N = dims[1];
    const int K = dims[2];
    using gemm_kernel = GEMMKernel<T, OUTPUT_TYPE, BM, BN, BK, WM, WN, false, TB, false, true, float>;
    using loader_a_t = typename gemm_kernel::loader_a_t;
    using loader_b_t = typename gemm_kernel::loader_b_t;
    using mma_t = typename gemm_kernel::mma_t;
    const uint3 tid = threadgroup_position_in_grid;
    const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
    const int tid_x = (tid.x) >> SWZ;
    if (N / BN <= tid_x || (M + BM - 1) / BM <= tid_y) { return; }
    threadgroup T As[gemm_kernel::tgp_mem_size_a];
    threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
    const int ldb = TB ? K : N;
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort ln = thread_index_in_simdgroup;
    thread mma_t mma_op(sg, ln);
    thread loader_a_t loader_a(a + size_t(c_row) * K, K, As, sg, ln);
    thread loader_b_t loader_b(b + (TB ? size_t(c_col) * ldb : size_t(c_col)), ldb, Bs, sg, ln);
    const int iters = K / BK;
    const short tgp_bm = short(min(BM, M - c_row));
    OUTPUT_ADDRESS
    if (tgp_bm == BM) {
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
      STORE_TILE
    } else {  // the last row tile: rows past M load as zeros and are not stored
      const short2 tile_a = short2(BK, tgp_bm);
      for (int kk = 0; kk < iters; kk++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_a.load_safe(tile_a);
        loader_b.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(As, Bs);
        loader_a.next();
        loader_b.next();
      }
      threadgroup_barrier(mem_flags::mem_none);
      STORE_EDGE
    }
"""


# The activation epilogue reads the register tile directly instead of writing a temporary.
ACCUMULATOR = _GEMM.replace("OUTPUT_ADDRESS", "").replace("STORE_TILE", "").replace("STORE_EDGE", "")
_BODY_TEMPLATE = (
    _GEMM.replace("OUTPUT_ADDRESS", "device OUTPUT_TYPE* d = out + size_t(c_row) * N + c_col;")
    .replace("STORE_TILE", "mma_op.store_result(d, N);")
    .replace("STORE_EDGE", "mma_op.store_result_safe(d, N, short2(BN, tgp_bm));")
)
BODY = _BODY_TEMPLATE.replace("OUTPUT_TYPE", "T")


@lru_cache(maxsize=None)
def _kernel(*, fp32=False):
    return mx.fast.metal_kernel(
        name="frozen_gemm_steel_fp32" if fp32 else "frozen_gemm_steel",
        input_names=["a", "b", "dims"],
        output_names=["out"],
        source=_BODY_TEMPLATE.replace("OUTPUT_TYPE", "float") if fp32 else BODY,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


# (BM, BN, BK, WM, WN, swizzle) by GEMM class, from the tile sweep at the training token counts (Anima 2816 / 11264
# / 3952 and the 512-token text side, MOSS 3116; diagnostics/mac-speed-3-20261209/sweep/tiles3.json). Every tile's
# output matched MLX's bit for bit there; only speed differs. Where MLX picks its 1 x 2-simdgroup 64 x 64 tile (the
# reduction is not long against the output): the forward on the 2 x 2-simdgroup 64 x 64 tile (+3.5% to +16%, every
# such shape faster) and the input gradient on the 32 x 64 tile (mean +7.8% over ten shapes, 0.4% to 14.6%). Small
# GEMMs (under 2^20 outputs: the LLM adapter's 512 tokens): the forward +27.5%, the input gradient +41.5%. Where MLX
# picks a long-reduction tile, no tile measured faster: MLX's matmul.
TUNED = (64, 64, 16, 2, 2, 1)
NN_TUNED = (32, 64, 16, 1, 2, 1)
SMALL_NN_TUNED = (64, 64, 16, 2, 2, 2)


def mlx_tile(M: int, K: int, N: int, transpose_b: bool) -> tuple[int, int, int, int, int]:
    """The (BM, BN, BK, WM, WN) MLX 0.32 picks for a bf16 GEMM on the M3 Ultra ('d' devices), M x K by K x N."""
    if M * N >= 1 << 20:
        if 2 * max(M, N) > K:
            return (64, 64, 16, 1, 2)
        return (64, 32, 32, 2, 2) if transpose_b else (32, 64, 16, 1, 2)
    return (64, 32, 32, 2, 2) if transpose_b else (64, 64, 16, 1, 2)


def prefers_split_k(rows: int, inner: int, columns: int) -> bool:
    """Mirror MLX 0.32.5 matmul.cpp for one matrix on M3 Ultra (non-NAX).

    The output is tiled in 16s. Test the width of *each original matrix*
    before joining projections, since packing can change the reduction.
    """
    return inner >= max(128, rows, columns) and ((rows + 15) // 16) * ((columns + 15) // 16) <= 2048


def choose(op: str, M: int, K: int, N: int):
    """The tile for ``op`` ("nt": x @ w.T, "nn": dy @ w) with M rows, reduction K and N output columns, or None for
    MLX's matmul (see the table above)."""
    if min(M, N) == 1 or ((M // 16) * (N // 16) <= 32 and K // 16 >= 8):
        return None  # MLX's matrix-vector kernel or its split-K GEMM: a different reduction order, keep MLX's
    small = M * N < 1 << 20
    if not small and 2 * max(M, N) <= K:
        return None  # MLX's long-reduction tile: nothing measured faster
    if op == "nt":
        return TUNED
    return SMALL_NN_TUNED if small else NN_TUNED


def steel_mm(a2: mx.array, b: mx.array, tile, tb: bool, *, fp32: bool = False) -> mx.array:
    """a2 (M, K) @ (b.T if tb else b) with b (N, K) if tb else (K, N); tile = (BM, BN, BK, WM, WN, swizzle)."""
    bm, bn, bk, wm, wn, swz = tile
    M, K = a2.shape
    N = b.shape[0] if tb else b.shape[1]
    tm, tn = (M + bm - 1) // bm, N // bn
    gx, gy = tn << swz, (tm + (1 << swz) - 1) >> swz
    return _kernel(fp32=fp32)(
        inputs=[a2, b, mx.array([M, N, K], dtype=mx.int32)],
        template=[
            ("T", a2.dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("TB", tb),
            ("SWZ", swz),
        ],
        grid=(gx * 32, gy * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32 if fp32 else a2.dtype],
    )[0]


def _fits(M: int, N: int, K: int, dtype, tile) -> bool:
    if tile is None or M == 0 or mx.default_device() != mx.gpu:
        return False
    return N % tile[1] == 0 and K % tile[2] == 0 and dtype in (mx.bfloat16, mx.float16)


def _extended_projection(x: mx.array, n: int) -> bool:
    k = x.shape[-1]
    return (
        x.ndim >= 3 and x.shape[0] == 4
        and (k, n) in ((2048, 8192), (8192, 2048), (2048, 6144), (2048, 2048))
        and mixed_backward.aligned_m3_length(x.size // (4 * k))
        and mixed_backward.use_m3_extended()
    )


def mixed_weight_gradient(x: mx.array, h: mx.array) -> mx.array:
    """BF16 operands from the mixed projection VJP, including selective activation replay."""
    k, n = x.shape[-1], h.shape[-1]
    if (
        mixed_backward.use_m3_principal() and x.dtype == h.dtype == mx.bfloat16
        and x.ndim in (3, 4, 5) and x.shape[:-1] == h.shape[:-1] and _extended_projection(x, n)
    ):
        from . import principal_pair

        return principal_pair.weight_gradient(x, h)
    dh, inputs = h.reshape(-1, n), x.reshape(-1, k)
    if (n, k) in ((8192, 2048), (2048, 8192)) and mixed_backward.use_m3_tiles():
        from . import weight_grad

        if _extended_projection(x, n):
            mixed_backward.record("projection_direct_dw")
            return weight_grad.tn_matmul(dh, inputs, x.dtype, NN_TUNED)
        if dh.shape[0] == 13056:
            # Original M3 schedule, preserved for its checkpoints.
            mixed_backward.record("projection_tiled_dw")
            return mx.contiguous(weight_grad.tn_matmul(inputs, dh, x.dtype, (64, 32, 16, 2, 1, 1)).T)
    return dh.T @ inputs


def nt(x: mx.array, w: mx.array, tile=None) -> mx.array:
    """``x @ w.T`` for x (..., K) and w (N, K) of x's dtype: the tuned kernel when ``choose`` (or ``tile``) gives a
    tile that fits, else MLX's matmul."""
    K, N = x.shape[-1], w.shape[0]
    M = x.size // K if K else 0
    if (
        tile is None and x.dtype == mx.float32 and w.dtype == mx.bfloat16
        and w.shape == (N, K) and _extended_projection(x, N)
    ):
        from . import lora_fold

        # Load the two dtypes directly without expanding the entire BF16 weight.
        mixed_backward.record("projection_tw")
        return lora_fold.tw_mm(x.reshape(M, K), w, NN_TUNED, True).reshape(*x.shape[:-1], N)
    tile = tile or choose("nt", M, K, N)
    if not _fits(M, N, K, x.dtype, tile) or w.dtype != x.dtype:
        return x @ w.T
    if cpu_split.ENABLED and cpu_split.takes("nt", M, K, N):
        return cpu_split.run("nt", x.reshape(M, K), w, tile).reshape(*x.shape[:-1], N)
    return steel_mm(x.reshape(M, K), w, tile, True).reshape(*x.shape[:-1], N)


def nn(dy: mx.array, w: mx.array, tile=None, *, fp32: bool = False) -> mx.array:
    """``dy @ w`` for dy (..., N) and w (N, K) of dy's dtype (the input gradient of ``x @ w.T``)."""
    n_red, k_out = w.shape
    M = dy.size // n_red if n_red else 0
    if tile is None and NN_ENABLED:
        tile = choose("nn", M, n_red, k_out)
    if not _fits(M, k_out, n_red, dy.dtype, tile) or w.dtype != dy.dtype:
        return dy.astype(mx.float32) @ w if fp32 else dy @ w
    if fp32:
        return steel_mm(dy.reshape(M, n_red), w, tile, False, fp32=True).reshape(*dy.shape[:-1], k_out)
    if cpu_split.ENABLED and cpu_split.takes("nn", M, n_red, k_out):
        return cpu_split.run("nn", dy.reshape(M, n_red), w, tile).reshape(*dy.shape[:-1], k_out)
    return steel_mm(dy.reshape(M, n_red), w, tile, False).reshape(*dy.shape[:-1], k_out)


@lru_cache(maxsize=None)
def _linear_fn(*, mixed: bool = False):
    @mx.custom_function
    def tuned_linear(x, w):
        return nt(x, w)

    @tuned_linear.vjp
    def tuned_linear_vjp(primals, cotangent, output):
        x, w = primals
        dy = (cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent).astype(x.dtype)
        k, n = x.shape[-1], w.shape[0]
        if mixed:
            # Only selected for FP32 activations and BF16 model weights.
            # Keep the original forward.
            h = dy.astype(mx.bfloat16)
            return nn(h, w, fp32=True), mixed_weight_gradient(x.astype(mx.bfloat16), h)
        # the weight gradient as MLX's own matmul VJP forms it for x @ w.T: (x^T dy)^T over the flattened tokens
        dw = (x.reshape(-1, k).T @ dy.reshape(-1, n)).T
        return nn(dy, w), dw.astype(w.dtype)

    return tuned_linear


def linear(x: mx.array, w: mx.array) -> mx.array:
    """``x @ w.T`` with autodiff: the tuned tiles (``TunedLinear``'s function) while ``ENABLED`` on Metal, else MLX's
    matmul. For callers that hold a weight rather than a module (shared-input projections over a concatenated W)."""
    if ENABLED and mx.default_device() == mx.gpu:
        if x.dtype == mx.float32 and w.dtype == mx.bfloat16 and mixed_backward.active():
            mixed_backward.record("projection_mixed")
            return _linear_fn(mixed=True)(x, w)
        return _linear_fn()(x, w)
    return x @ w.T


def is_plain_linear(module) -> bool:
    """A bias-free plain Linear: ``nn.Linear`` or ``TunedLinear`` (fusion paths that need a plain projection accept
    both; ``tune_linears`` must not switch them off)."""
    return type(module) in (mlx_nn.Linear, TunedLinear) and "bias" not in module


class TunedLinear(mlx_nn.Linear):
    """A bias-free ``nn.Linear`` whose ``x @ W.T`` and input gradient take the tuned tiles while ``ENABLED`` on Metal
    (the weight gradient stays MLX's matmul); otherwise exactly ``nn.Linear``. Same parameters and names, so
    checkpoints and optimizer state do not change. Installed by ``tune_linears``."""

    def __call__(self, x: mx.array) -> mx.array:
        if ENABLED and "bias" not in self and mx.default_device() == mx.gpu:
            return linear(x, self["weight"])
        return super().__call__(x)


def tune_linears(model) -> int:
    """Turn every bias-free plain ``nn.Linear`` in ``model`` into a ``TunedLinear`` (in place; a no-op while
    ``ENABLED`` is off). LoRA-wrapped layers are not plain Linears and keep their own path. Returns the count."""
    count = 0
    for _, module in model.named_modules():
        if type(module) is mlx_nn.Linear and "bias" not in module:
            module.__class__ = TunedLinear
            count += 1
    return count


def active() -> bool:
    return bool(ENABLED) and mx.default_device() == mx.gpu and mx.metal.is_available()


_PROBE_RESULT: tuple[bool, str | None] | None = None


def probe() -> tuple[bool, str | None]:
    """Both kernels on the GPU against a float32 matmul, aligned and unaligned token counts, on every tuned tile:
    ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _PROBE_RESULT
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261213), 3)
        for M, K, N in ((128, 256, 192), (203, 128, 256), (1, 64, 128), (130, 512, 320)):
            x = mx.random.normal((M, K), key=keys[0]).astype(mx.bfloat16)
            w = (mx.random.normal((N, K), key=keys[1]) * K**-0.5).astype(mx.bfloat16)
            dy = mx.random.normal((M, N), key=keys[2]).astype(mx.bfloat16)
            dx_ref = dy.astype(mx.float32) @ w.astype(mx.float32)
            checks = [("forward", nt(x, w, TUNED), x.astype(mx.float32) @ w.astype(mx.float32).T)] + [
                (f"input gradient {tile}", nn(dy, w, tile), dx_ref) for tile in (NN_TUNED, SMALL_NN_TUNED)
            ]
            for name, got, ref in checks:
                err = float(mx.max(mx.abs(got.astype(mx.float32) - ref))) / (float(mx.max(mx.abs(ref))) + 1e-6)
                if not err <= 1e-2:  # one bf16 rounding of a float32 sum; also catches NaN and a bad edge tile
                    _PROBE_RESULT = (False, f"frozen {name} GEMM {M}x{K}x{N} differs from float32 (rel {err:.3g})")
                    return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any build or dispatch failure means "use MLX's matmul"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT
