from functools import lru_cache
import mlx.core as mx
from .attention import backward_header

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
