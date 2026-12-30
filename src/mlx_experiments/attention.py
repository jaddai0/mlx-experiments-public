"""Scaled dot-product attention whose backward is one fused score kernel plus three full-size GEMMs.

``sdpa(q, k, v, scale=..., mask=None)`` is a drop-in for ``mx.fast.scaled_dot_product_attention`` on the training
path. The forward is MLX's own steel attention kernel, built from the installed wheel's header through
``mx.fast.metal_kernel`` with ``save_lse`` on, at MLX's own dispatch for head dim 128 (bq 32, bk 16, wm 4, wn 1): its
output is bit-identical to ``mx.fast.scaled_dot_product_attention`` and it also returns the row log-sum-exp.

Backward: one kernel per (head, 64-query tile, 64-key tile) computes S = Q K^T and dP = dO V^T in float32 registers
(bf16 operands, fp32 accumulation), then P = exp(S * scale - lse) and dS = scale * P * (dP - delta) with
delta = rowsum(dO * O), and writes P and dS once in the input dtype. Three plain MLX GEMMs over the whole sequence
then give dV = P^T dO, dQ = dS K and dK = dS^T Q (fp32 accumulation, one rounding each). MLX's own VJP (blocked, on
PyPI MLX 0.32) recomputes the scores per block in fp32 and reduces bf16 block partials into fp32 accumulators.
Memory: P and dS for all heads at once, 2 * B * H * L^2 bytes each in bf16 (254 MB each at 16 heads x 2816).

Supported: no mask, head dim 128, bf16 or fp16, same head count for Q and K/V, the default device a Metal GPU.
Anything else goes to ``mx.fast.scaled_dot_product_attention`` unchanged. ``probe()`` builds and runs both kernels
once on a small case against MLX's own attention and its VJP; callers switch the path on only when it passes.
Evidence (bitwise forward, gradient error against fp32, timing): docs/agent-reports/2026-12-09-mac-speed-dig.md.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

from . import mixed_backward, query_gradient

MLX_INC = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels"


def _paste(paths):
    parts = []
    for rel in paths:
        text = (MLX_INC / rel).read_text()
        text = re.sub(r'^\s*#include\s+"mlx/[^"]+"\s*$', "", text, flags=re.M)
        text = re.sub(r"^\s*#pragma once\s*$", "", text, flags=re.M)
        parts.append(f"// ---- {rel}\n{text}")
    return "\n".join(parts)


COMMON = ["steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h", "steel/utils.h"]


# A complete tile of zero keys has identical logits. Replay its normalization
# in the original order with FP32 state. This also preserves the log-sum-exp
# needed for dQ and the retained dK and dV. The dropped values are constant.
_ZERO_TAIL = """
  AccumType final_factor[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    const AccumType peak = metal::max(max_score[i], AccumType(0));
    final_factor[i] = fast::exp2(max_score[i] - peak);
    max_score[i] = peak;
    const AccumType add = fast::exp2(-peak) * BK;
    sum_score[i] = sum_score[i] * final_factor[i] + add;
    #pragma clang loop unroll(disable)
    for (int t = 1; t < zero_tiles; ++t)
      sum_score[i] += add;
  }
  Otile.template row_bin_op<MulOp>(final_factor);
"""


_REGISTER_GUARD = "(WN == 2) && (BK == 32 || sizeof(T) == 4)"


def forward_header(*, zero_tail: bool = False):
    base = _paste(
        COMMON
        + [
            "steel/attn/params.h",
            "steel/gemm/params.h",
            "steel/attn/transforms.h",
            "steel/attn/loader.h",
            "steel/attn/mma.h",
            "steel/attn/attn.h",
        ]
    )
    src = (MLX_INC / "steel/attn/kernels/steel_attention.h").read_text()
    src = re.sub(r'^\s*#include\s+"mlx/[^"]+"\s*$', "", src, flags=re.M)
    # keep only the full attention kernel (cut at the start of the separator line before the split-KV kernel)
    src = src[: src.index("// Split KV attention kernel")]
    src = src[: src.rindex("\n", 0, src.rindex("////////")) + 1]
    consts = (
        "constant constexpr bool has_mask = false;\nconstant constexpr bool do_causal = false;\n"
        "constant constexpr bool has_sinks = false;\nconstant constexpr int window_size = 0;\n"
        "constant constexpr bool has_window = false;\n"
    )
    src = re.sub(
        r"constant bool align_Q \[\[function_constant\(200\)\]\];.*?constant bool has_window = window_size > 0;",
        consts,
        src,
        flags=re.S,
    )
    src = src.replace(
        "    typename MaskType = float,\n    typename AccumType = float>\n"
        "[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention(",
        "    bool align_Q,\n    bool align_K,\n    bool save_lse,\n"
        "    typename MaskType = float,\n    typename AccumType = float>\nMETAL_FUNC void attention_impl(",
    )
    sig_start = src.index("METAL_FUNC void attention_impl(")
    sig_end = src.index("{ // clang-format on", sig_start)
    src = (
        src[:sig_start] + "METAL_FUNC void attention_impl(\n"
        "    const device T* Q, const device T* K, const device T* V, device T* O,\n"
        "    const thread AttnParams* params, const constant AttnMaskParams* mask_params,\n"
        "    const device MaskType* mask, const device T* sinks, device float* lse,\n"
        "    threadgroup T* Q_smem, threadgroup T* KV_smem,\n"
        "    uint simd_lane_id, uint simd_group_id, uint3 tid, uint3 lid) " + src[sig_end:]
    )
    for decl in ("  threadgroup T Q_smem[q_tgp_mem_s];\n", "  threadgroup T KV_smem[tgp_mem_s];\n"):
        assert decl in src, decl
        src = src.replace(decl, "")
    if zero_tail:
        anchor = "  // Normalize output"
        marker = "device float* lse,"
        if src.count(anchor) != 1 or src.count(marker) != 1:
            raise RuntimeError("unsupported MLX attention header for zero padding")
        src = src.replace(marker, marker + " int zero_tiles,").replace(anchor, _ZERO_TAIL + anchor)
    assert "function_constant" not in src
    # MLX appends the generated `template <...>` signature straight after the header: end on a newline, or the
    # signature lands inside a trailing comment
    return base + "\nusing namespace mlx::steel;\n" + src.rstrip() + "\n"


FWD_BODY = """
    AttnParams p;
    p.B = int(pr[0]); p.H = int(pr[1]); p.D = int(pr[2]); p.qL = int(pr[3]); p.kL = int(pr[4]);
    p.gqa_factor = int(pr[5]); p.scale = sc[0];
    p.NQ = int(pr[6]); p.NK = int(pr[7]); p.NQ_aligned = int(pr[8]); p.NK_aligned = int(pr[9]);
    p.qL_rem = int(pr[10]); p.kL_rem = int(pr[11]); p.qL_off = int(pr[12]);
    for (int i = 0; i < 3; i++) {
      p.Q_strides[i] = pr[13 + i]; p.K_strides[i] = pr[16 + i];
      p.V_strides[i] = pr[19 + i]; p.O_strides[i] = pr[22 + i];
    }
    constexpr short padQ = 16 / sizeof(T);
    constexpr short padK = 16 / sizeof(T);
    constexpr short padV = 16 / sizeof(T);
    constexpr short tgp_mem_0 = (BKV + padK) * (BD);
    constexpr short tgp_mem_1 = BKV * (BD + padV);
    constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;
    constexpr bool q_in_registers = (WNA == 2) && (BKV == 32 || sizeof(T) == 4);
    constexpr short q_tgp_mem_s = q_in_registers ? 1 : BQ * (BD + padQ);
    threadgroup T Q_smem[q_tgp_mem_s];
    threadgroup T KV_smem[tgp_mem_s];
    attention_impl<T, BQ, BKV, BD, BD, WMA, WNA, ALIGN_Q, ALIGN_K, true>(
        q, k, v, out, &p, (const constant AttnMaskParams*)nullptr, (const device float*)nullptr,
        (const device T*)nullptr, lse, Q_smem, KV_smem,
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
        threadgroup_position_in_grid, thread_position_in_threadgroup);
"""

BQ, BKV, WMA, WNA = 32, 16, 4, 1  # MLX's dispatch for head dim 128 (scaled_dot_product_attention.cpp)


@lru_cache(maxsize=2)
def _register_sources(*, fp16_qkv: bool = False):
    # The kernel and its wrapper must agree on the Q scratch allocation.
    # Keep the usual tile if either version of the Steel guard changes.
    header = forward_header()
    guard = "(WNA == 2) && (BKV == 32 || sizeof(T) == 4)"
    if header.count(_REGISTER_GUARD) != 1 or FWD_BODY.count(guard) != 1:
        return None
    if fp16_qkv:
        # Steel normally ties the output dtype to its inputs. Keep the FP32
        # accumulator through the store, including an incomplete final tile.
        for src, dst in (
            ("device T* O,", "device float* O,"),
            ("Otile.template store_safe<T, 1, 1>", "Otile.template store_safe<float, 1, 1>"),
            ("Otile.template store<T, 1, 1>", "Otile.template store<float, 1, 1>"),
        ):
            if header.count(src) != 1:
                return None
            header = header.replace(src, dst)
    return header.replace(_REGISTER_GUARD, "true"), FWD_BODY.replace(guard, "true")


@lru_cache(maxsize=None)
def fwd_kernel(*, zero_tail: bool = False, register_q: bool = False, fp16_qkv: bool = False):
    if fp16_qkv and (not register_q or zero_tail):
        raise ValueError("FP16 operands require register attention without zero padding")
    if register_q:
        assert not zero_tail
        header, source = _register_sources(fp16_qkv=fp16_qkv)
        name = "steel_attention_lse_port_register_q" + ("_fp16_qkv" if fp16_qkv else "")
    else:
        header = forward_header(zero_tail=zero_tail)
        source = FWD_BODY.replace("lse, Q_smem", "lse, int(sc[1]), Q_smem") if zero_tail else FWD_BODY
        name = "steel_attention_zero_tail" if zero_tail else "steel_attention_lse_port"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q", "k", "v", "pr", "sc"],
        output_names=["out", "lse"],
        source=source,
        header=header,
        ensure_row_contiguous=False,
    )


def attention_forward(q, k, v, scale):
    """(B, H, qL, D) x (B, H, kL, D) -> out (B, H, qL, D) and lse (B, H, qL) float32, via MLX's own kernel."""
    B, H, qL, D = q.shape
    kL = k.shape[2]
    assert D == 128 and k.shape[1] == H and q.dtype == k.dtype == v.dtype
    q, k, v = (mx.contiguous(x) for x in (q, k, v))
    NQ, NK = (qL + BQ - 1) // BQ, (kL + BKV - 1) // BKV
    NQa, NKa = qL // BQ, kL // BKV
    sq = [H * qL * D, qL * D, D]
    sk = [H * kL * D, kL * D, D]
    pr = mx.array(
        [B, H, D, qL, kL, 1, NQ, NK, NQa, NKa, qL - NQa * BQ, kL - NKa * BKV, kL - qL, *sq, *sk, *sk, *sq],
        dtype=mx.int64,
    )
    out, lse = fwd_kernel()(
        inputs=[q, k, v, pr, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", q.dtype),
            ("BQ", BQ),
            ("BKV", BKV),
            ("BD", D),
            ("WMA", WMA),
            ("WNA", WNA),
            ("ALIGN_Q", qL % BQ == 0),
            ("ALIGN_K", kL % BKV == 0),
        ],
        grid=(NQ * 32, H * WMA, B * WNA),
        threadgroup=(32, WMA, WNA),
        output_shapes=[(B, H, qL, D), (B, H, qL)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return out, lse


def backward_header():
    return (
        _paste(
            COMMON
            + [
                "steel/gemm/params.h",
                "steel/gemm/transforms.h",
                "steel/gemm/loader.h",
                "steel/gemm/mma.h",
                "steel/gemm/gemm.h",
            ]
        )
        + "\nusing namespace mlx::steel;\n"
    )


_PDS_PARAMS = """
    // q, k, v, dout: (BH, Lp, D) padded to the tile; lse, delta: (BH, qLp); dims: true qL, kL, padded qLp, kLp
    const int qL = dims[0];
    const int kL = dims[1];
    const int qLp = dims[2];
    const int kLp = dims[3];
    const float scale = sc[0];
    const float scale_log2 = scale * M_LOG2E_F;
"""

_PDS_GEMM = """
    using gemm_kernel = GEMMKernel<T, SCORE_TYPE, BM, BN, BK, WM, WN, false, true, true, true, float>;
    using loader_a_t = typename gemm_kernel::loader_a_t;
    using loader_b_t = typename gemm_kernel::loader_b_t;
    using mma_t = typename gemm_kernel::mma_t;
"""

_PDS_INDEX = """
    const uint3 tid = threadgroup_position_in_grid;
    const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
    const int tid_x = (tid.x) >> SWZ;
    const int tiles_n = kLp / BN;
    const int tiles_m = qLp / BM;
    if (tiles_n <= tid_x || tiles_m <= tid_y) { return; }
    const size_t bh = tid.z;
    // Head-major mode needs no extra dimensions. Fitted attention supplies
    // both head counts and keeps V and dO in projection (sequence) order.
    const int hq = sequence_major ? dims[4] : 1;
    const int hk = sequence_major ? dims[5] : 1;
    const size_t batch = bh / hq;
    const size_t key_head = (bh % hq) / (hq / hk);
    const size_t kvh = batch * hk + key_head;
    const int do_ld = hq * D;
    const int v_ld = hk * D;
    const size_t do_base = batch * size_t(qLp) * do_ld + (bh % hq) * D;
    const size_t v_base = batch * size_t(kLp) * v_ld + key_head * D;
"""

_PDS_SHARED = """
    threadgroup T As[gemm_kernel::tgp_mem_size_a];
    threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
"""

_PDS_ORIGIN = """
    const int row0 = tid_y * BM;
    const int col0 = tid_x * BN;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort ln = thread_index_in_simdgroup;
    thread mma_t mma_s(sg, ln);
    thread mma_t mma_dp(sg, ln);
"""

_PDS_PRODUCTS = """
    if constexpr (FUSED) {
      // one pass over the head dim: Q, K, dO and V chunks loaded together, both products per chunk
      threadgroup T As2[gemm_kernel::tgp_mem_size_a];
      threadgroup T Bs2[gemm_kernel::tgp_mem_size_b];
      thread loader_a_t la(q + (bh * qLp + row0) * D, D, As, sg, ln);
      thread loader_b_t lb(k + (kvh * kLp + col0) * D, D, Bs, sg, ln);
      thread loader_a_t la2(dout + do_base + size_t(row0) * do_ld, do_ld, As2, sg, ln);
      thread loader_b_t lb2(v + v_base + size_t(col0) * v_ld, v_ld, Bs2, sg, ln);
      for (int kk = 0; kk < D / BK; kk++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        la.load_unsafe();
        lb.load_unsafe();
        la2.load_unsafe();
        lb2.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_s.mma(As, Bs);
        mma_dp.mma(As2, Bs2);
        la.next();
        lb.next();
        la2.next();
        lb2.next();
      }
    } else {
      {
        thread loader_a_t la(q + (bh * qLp + row0) * D, D, As, sg, ln);
        thread loader_b_t lb(k + (kvh * kLp + col0) * D, D, Bs, sg, ln);
        for (int kk = 0; kk < D / BK; kk++) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          la.load_unsafe();
          lb.load_unsafe();
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_s.mma(As, Bs);
          la.next();
          lb.next();
        }
      }
      {
        thread loader_a_t la(dout + do_base + size_t(row0) * do_ld, do_ld, As, sg, ln);
        thread loader_b_t lb(v + v_base + size_t(col0) * v_ld, v_ld, Bs, sg, ln);
        for (int kk = 0; kk < D / BK; kk++) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          la.load_unsafe();
          lb.load_unsafe();
          threadgroup_barrier(mem_flags::mem_threadgroup);
          mma_dp.mma(As, Bs);
          la.next();
          lb.next();
        }
      }
    }
"""

_PDS_STORE = """
    constexpr short TM = mma_t::TM;
    constexpr short TN = mma_t::TN;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
      const int r = row0 + mma_s.sm + i * mma_t::TM_stride;
      const bool rv = r < qL;
      const float l2 = rv ? lse[bh * qLp + r] * M_LOG2E_F : 0.0f;
      const float dl = rv ? delta[bh * qLp + r] : 0.0f;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < TN; j++) {
        thread auto& sfrag = mma_s.Ctile.frag_at(i, j);
        thread auto& dfrag = mma_dp.Ctile.frag_at(i, j);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 2; e++) {
          const int c = col0 + mma_s.sn + j * mma_t::TN_stride + e;
          const bool valid = rv && c < kL;
          const float pv = valid ? fast::exp2(sfrag[e] * scale_log2 - l2) : 0.0f;
          const float ds = valid ? scale * pv * (dfrag[e] - dl) : 0.0f;
          sfrag[e] = pv;
          dfrag[e] = ds;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_none);
    const size_t off = (bh * qLp + row0) * size_t(kLp) + col0;
    mma_s.store_result(p_out + off, kLp);
    mma_dp.store_result(ds_out + off, kLp);
"""

# The register path loads pairs directly into the MMA fragments. Both products
# accumulate in float. In particular, keep the small incoming derivative in
# float all the way to dP to avoid the loss of low-magnitude gradients.
_PDS_REGISTER_PRODUCTS = """
    short2 crd = mma_t::MMAFrag_acc_t::get_coord(ln);
    auto qr = q + (bh * qLp + row0 + mma_s.sm) * D + crd.x;
    auto gr = dout + do_base + size_t(row0 + mma_s.sm) * do_ld + crd.x;
    auto kr = k + (kvh * kLp + col0 + mma_s.sn) * D + crd.y;
    auto vr = v + v_base + size_t(col0 + mma_s.sn) * v_ld + crd.y;
    #pragma clang loop unroll_count(2)
    for (short t = 0; t < D; t += 8) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < mma_t::TM; ++i) {
            mma_s.Atile.frag_at(i, 0) = float2(*(const device half2*)(qr + t + i * mma_t::TM_stride * D));
            mma_dp.Atile.frag_at(i, 0) = *(const device float2*)(gr + t + i * mma_t::TM_stride * do_ld);
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < mma_t::TN; ++j) {
            const int a = t + j * mma_t::TN_stride * D;
            const int b = t + j * mma_t::TN_stride * v_ld;
            mma_s.Btile.frag_at(0, j) = float2(float(kr[a]), float(kr[a + D]));
            mma_dp.Btile.frag_at(0, j) = float2(float(vr[b]), float(vr[b + v_ld]));
        }
        tile_matmad(mma_s.Ctile, mma_s.Atile, mma_s.Btile, mma_s.Ctile);
        tile_matmad(mma_dp.Ctile, mma_dp.Atile, mma_dp.Btile, mma_dp.Ctile);
    }
"""

_PDS_TEMPLATE = _PDS_PARAMS + _PDS_GEMM + _PDS_INDEX + _PDS_SHARED + _PDS_ORIGIN + _PDS_PRODUCTS + _PDS_STORE
_PDS_REGISTER = (
    _PDS_PARAMS + "    using mma_t = BlockMMA<T, bfloat, BM, BN, BK, WM, WN, false, true, BK, BK, float>;\n"
    + _PDS_INDEX + _PDS_ORIGIN + _PDS_REGISTER_PRODUCTS + _PDS_STORE
)
PDS_BODY = _PDS_TEMPLATE.replace("SCORE_TYPE", "T")
TILE = 64


@lru_cache(maxsize=None)
def pds_kernel(*, sequence_major: bool = False, mixed: bool = False, fp16_qkv: bool = False):
    body = _PDS_TEMPLATE.replace("SCORE_TYPE", "bfloat") if mixed else PDS_BODY
    name = "sdpa_bwd_p_ds_seq" if sequence_major else "sdpa_bwd_p_ds"
    if fp16_qkv:
        if not (mixed and sequence_major):
            raise ValueError("FP16 score operands require mixed sequence-major attention")
        name += "_fp16_qkv"
        body = _PDS_REGISTER
    return mx.fast.metal_kernel(
        name=name + ("_mixed" if mixed else ""),
        input_names=["q", "k", "v", "dout", "lse", "delta", "sc", "dims"],
        output_names=["p_out", "ds_out"],
        source=("constexpr bool sequence_major = " + ("true" if sequence_major else "false") + ";\n" + body),
        header=backward_header(),
        ensure_row_contiguous=True,
    )


def _pad_len(x, n):
    L = x.shape[2]
    return x if L == n else mx.pad(x, [(0, 0), (0, 0), (0, n - L), (0, 0)])


BGEMM_BODY = """
    // Batched D[z] = op(A[z]) @ B[z]: A stored (M, K), or (K, M) when TA; B (K, N); all row-major, aligned to the tile.
    const int M = dims[0];
    const int N = dims[1];
    const int K = dims[2];
    using gemm_kernel = GEMMKernel<T, T, BM, BN, BK, WM, WN, TA, false, true, true, float>;
    using loader_a_t = typename gemm_kernel::loader_a_t;
    using loader_b_t = typename gemm_kernel::loader_b_t;
    using mma_t = typename gemm_kernel::mma_t;
    const uint3 tid = threadgroup_position_in_grid;
    const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
    const int tid_x = (tid.x) >> SWZ;
    if (N / BN <= tid_x || M / BM <= tid_y) { return; }
    threadgroup T As[gemm_kernel::tgp_mem_size_a];
    threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
    const size_t z = tid.z;
    const int lda = TA ? M : K;
    const size_t c_row = size_t(tid_y) * BM;
    const size_t c_col = size_t(tid_x) * BN;
    const device T* Ap = a + z * size_t(M) * K + (TA ? c_row : c_row * lda);
    const device T* Bp = b + z * size_t(K) * N + c_col;
    device T* Dp = out + z * size_t(M) * N + c_row * N + c_col;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort ln = thread_index_in_simdgroup;
    thread mma_t mma_op(sg, ln);
    thread loader_a_t loader_a(Ap, lda, As, sg, ln);
    thread loader_b_t loader_b(Bp, N, Bs, sg, ln);
    for (int kk = 0; kk < K / BK; kk++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    threadgroup_barrier(mem_flags::mem_none);
    mma_op.store_result(Dp, N);
"""

# The three backward GEMMs are (L x L) @ (L x 128) per head: one 64 x 128 output strip per threadgroup reads each
# P / dS row block once (MLX's 64 x 64 tile reads it twice and runs these at ~15 TFLOPS). At short key lengths
# (cross-attention over 512 text tokens) the strips are too few to fill the GPU and MLX's GEMM is faster
# (attn_port_quick2: 1.94 vs 2.22 ms per backward at 2816 x 512), so `gemm="auto"` uses the steel tile only when
# both sequence lengths reach STEEL_GEMM_MIN_LEN.
GEMM_TILE = (64, 128, 16, 2, 2, 0)  # BM, BN, BK, WM, WN, swizzle
STEEL_GEMM_MIN_LEN = 1024


@lru_cache(maxsize=None)
def bgemm_kernel():
    return mx.fast.metal_kernel(
        name="sdpa_bwd_bgemm",
        input_names=["a", "b", "dims"],
        output_names=["out"],
        source=BGEMM_BODY,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


def bgemm(a, b, *, transpose_a: bool, tile=None):
    """(Z, M, K) @ (Z, K, N), or (Z, K, M)^T @ (Z, K, N) when ``transpose_a``; fp32 accumulation, one rounding."""
    bm, bn, bk, wm, wn, swz = tile or GEMM_TILE
    z = a.shape[0]
    M, K = (a.shape[2], a.shape[1]) if transpose_a else (a.shape[1], a.shape[2])
    N = b.shape[2]
    tm, tn = M // bm, N // bn
    gx, gy = tn << swz, (tm + (1 << swz) - 1) >> swz
    return bgemm_kernel()(
        inputs=[a, b, mx.array([M, N, K], dtype=mx.int32)],
        template=[
            ("T", a.dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("TA", transpose_a),
            ("SWZ", swz),
        ],
        grid=(gx * 32, gy * wn, wm * z),
        threadgroup=(32, wn, wm),
        output_shapes=[(z, M, N)],
        output_dtypes=[a.dtype],
    )[0]


# P/dS kernel layout: 64 x 64 tiles, BK 32, 2 x 2 simdgroups, both products in one pass over the head dim (measured
# fastest of the layouts tried at the Anima and MOSS shapes, diagnostics/mac-speed-2-20261209/attn_port_quick.json).
PDS_LAYOUT = {"bk": 32, "wm": 2, "wn": 2, "swz": 0, "fused": True}


def attention_backward(
    q, k, v, out, lse, dout, scale, bk=None, wm=None, wn=None, swz=None, fused=None, gemm="auto", gemm_tile=None
):
    bk = PDS_LAYOUT["bk"] if bk is None else bk
    wm = PDS_LAYOUT["wm"] if wm is None else wm
    wn = PDS_LAYOUT["wn"] if wn is None else wn
    swz = PDS_LAYOUT["swz"] if swz is None else swz
    fused = PDS_LAYOUT["fused"] if fused is None else fused
    B, H, qL, D = q.shape
    kL = k.shape[2]
    qLp, kLp = -(-qL // TILE) * TILE, -(-kL // TILE) * TILE
    delta = mx.sum(dout.astype(mx.float32) * out.astype(mx.float32), axis=-1)
    qp, dop = _pad_len(q, qLp), _pad_len(dout.astype(q.dtype), qLp)
    kp, vp = _pad_len(k, kLp), _pad_len(v, kLp)
    lsep = lse if qLp == qL else mx.pad(lse, [(0, 0), (0, 0), (0, qLp - qL)])
    deltap = delta if qLp == qL else mx.pad(delta, [(0, 0), (0, 0), (0, qLp - qL)])
    tm, tn = qLp // TILE, kLp // TILE
    gx = tn << swz
    gy = (tm + (1 << swz) - 1) >> swz
    p, ds = pds_kernel()(
        inputs=[
            qp,
            kp,
            vp,
            dop,
            lsep,
            deltap,
            mx.array([scale], dtype=mx.float32),
            mx.array([qL, kL, qLp, kLp], dtype=mx.int32),
        ],
        template=[
            ("T", q.dtype),
            ("BM", TILE),
            ("BN", TILE),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("SWZ", swz),
            ("D", D),
            ("FUSED", fused),
        ],
        grid=(gx * 32, gy * wn, wm * B * H),
        threadgroup=(32, wn, wm),
        output_shapes=[(B, H, qLp, kLp), (B, H, qLp, kLp)],
        output_dtypes=[q.dtype, q.dtype],
    )
    if gemm == "auto":
        gemm = "steel" if min(qLp, kLp) >= STEEL_GEMM_MIN_LEN else "mlx"
    if gemm == "steel" and D % (gemm_tile or GEMM_TILE)[1] == 0:
        z = B * H
        p3, ds3 = p.reshape(z, qLp, kLp), ds.reshape(z, qLp, kLp)
        q3, k3, do3 = (mx.contiguous(x).reshape(z, -1, D) for x in (qp, kp, dop))
        dv = bgemm(p3, do3, transpose_a=True, tile=gemm_tile).reshape(B, H, kLp, D)
        dq = bgemm(ds3, k3, transpose_a=False, tile=gemm_tile).reshape(B, H, qLp, D)
        dk = bgemm(ds3, q3, transpose_a=True, tile=gemm_tile).reshape(B, H, kLp, D)
    else:
        dv = mx.matmul(p.swapaxes(-1, -2), dop)
        dq = mx.matmul(ds, kp)
        dk = mx.matmul(ds.swapaxes(-1, -2), qp)
    if qLp != qL:
        dq = dq[:, :, :qL]
    if kLp != kL:
        dk, dv = dk[:, :, :kL], dv[:, :, :kL]
    return dq, dk, dv


@lru_cache(maxsize=None)
def _attn_fn(scale: float):
    @mx.custom_function
    def attn(q, k, v):
        return attention_forward(q, k, v, scale)

    @attn.vjp
    def attn_vjp(primals, cotangents, outputs):
        q, k, v = primals
        dout = cotangents[0]
        out, lse = outputs
        return attention_backward(q, k, v, out, lse, dout, scale)

    return attn


def sdpa(q, k, v, scale):
    if FIT_ENABLED and q.dtype == mx.bfloat16:
        return fit_sdpa(q, k, v, scale)
    return _attn_fn(float(scale))(q, k, v)[0]


def supported(q: mx.array, k: mx.array, v: mx.array, mask=None) -> bool:
    return (
        mask is None
        and q.ndim == 4
        and q.shape[-1] == 128
        and k.shape[1] == q.shape[1]
        and v.shape == k.shape
        and q.dtype in (mx.bfloat16, mx.float16)
        and q.dtype == k.dtype == v.dtype
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def scaled_dot_product_attention(q, k, v, *, scale: float, mask=None):
    """``sdpa`` when supported, else MLX's own attention (same signature subset)."""
    if q.dtype == mx.float32 and mixed_backward.active():
        group = mixed_backward.attention_group(q, k, v, mask)
        mixed_backward.record("attention_native" if group is None else "attention_mixed")
        if group is not None:
            return fit_sdpa(q, k, v, scale, backward_heads=group, mixed=True)
    if supported(q, k, v, mask):
        return sdpa(q, k, v, scale)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


# ---------------------------------------------------------------------------------------------------------------
# Attention fit (opt-in: ``FIT_ENABLED``, set by the trainers behind ``fit_probe()``). Same arithmetic as the path
# above, so the same bits, with less work around it:
# - layouts: q and k are read head-major (B, H, L, D), as the fused q/k norm kernels write them; v, the output and
#   its gradient are read and written sequence-major (B, L, H, D), as the projections produce and consume them. The
#   transposes sit outside the custom function, so on the trainers' call sites every ``mx.contiguous`` below is free
#   and the forward's v copy, the output copy, both dO copies and the dV copy are gone. Other layouts are copied
#   once, which is correct, never wrong.
# - delta = rowsum(dO * O) is one pass (one simdgroup per row) instead of a float32 product and a reduction.
# - the three backward GEMMs on the steel route use the direct 32 x 128 register tile (round 4's tile, now also for
#   dQ); the dV product reads dO and writes dV sequence-major in place.
# Measured: docs/agent-reports/2026-12-11-attention-kernel-review.md, diagnostics/mac-round4-20261211/attention/.
FIT_ENABLED = False
# The direct tile's (BM, BN, BK, WM, WN, swizzle) as round 4's sweep names it; other tiles in ``_fit_bgemm`` go to
# ``bgemm`` (diagnostic sweeps only).
FIT_SELF_TILE = (32, 128, 8, 1, 4, 0)


def _large_mixed_tile(batch, heads, queries, keys, dim):
    return (
        batch == 4 and heads == 16 and dim == 128
        and (queries in (2304, 3264) or (mixed_backward.aligned_m3_length(queries) and mixed_backward.use_m3_extended()))
        and (keys == queries or 512 <= keys <= 1024)
        and mixed_backward.use_m3_tiles()
    )


def attention_forward_seq(q, k, v_seq, scale, *, valid_keys=None, mixed=False, zero_tiles=0, fp16_qkv=False):
    """Steel forward with sequence-major V and output. K/V can share heads.
    Q and K are head-major. Strides and the query to KV head ratio describe the compact inputs.
    """
    B, H, qL, D = q.shape
    kL = k.shape[2]
    hk = k.shape[1]
    assert D in (128, 256) and H % hk == 0 and k.shape == (B, hk, kL, D)
    if mixed and (D != 128 or hk != H or valid_keys is not None):
        raise ValueError("mixed backward requires unmasked 128-dimensional MHA")
    dtype = mx.float32 if mixed else mx.bfloat16
    if q.dtype != dtype or k.dtype != dtype or v_seq.dtype != dtype:
        raise ValueError(f"fitted attention requires {dtype} queries, keys and values")
    assert v_seq.shape == (B, kL, hk, D)
    # At these shapes each simdgroup still processes eight queries. Double
    # the group width and hold Q in registers so K/V loads serve twice as many rows.
    register_q = mixed and not zero_tiles and _large_mixed_tile(B, H, qL, kL, D) and _register_sources() is not None
    bq, wm = (64, 8) if register_q else (BQ, WMA)
    bkv = 32 if fp16_qkv else BKV
    if fp16_qkv:
        if not register_q:
            raise ValueError("FP16 operands require a supported register tile")
        mixed_backward.record("attention_fp16_qkv")
        q, k, v_seq = (x.astype(mx.float16) for x in (q, k, v_seq))
    elif register_q:
        mixed_backward.record("attention_register_q")
    wn = 2 if D == 256 else WNA
    NQ, NK = (qL + bq - 1) // bq, (kL + bkv - 1) // bkv
    NQa, NKa = qL // bq, kL // bkv
    sq = [H * qL * D, qL * D, D]
    sk = [hk * kL * D, kL * D, D]
    sv = [kL * hk * D, D, hk * D]
    so = [qL * H * D, D, H * D]
    if valid_keys is None:
        pr = mx.array(
            [B, H, D, qL, kL, H // hk, NQ, NK, NQa, NKa, qL - NQa * bq, kL - NKa * bkv, kL - qL, *sq, *sk, *sv, *so],
            dtype=mx.int64,
        )
    else:
        # The original physical strides still index K and V. Only the number
        # of keys, tiles and lanes in the last tile vary between executions.
        n = valid_keys
        pr = mx.concatenate([
            mx.array([B, H, D, qL]), n, mx.array([H // hk, NQ]), (n + bkv - 1) // bkv,
            mx.array([NQa]), n // bkv, mx.array([qL % bq]), n % bkv, n - qL,
            mx.array([*sq, *sk, *sv, *so]),
        ]).astype(mx.int64)
    if zero_tiles and (valid_keys is not None or kL % bkv or zero_tiles < 0 or D != 128):
        raise ValueError("zero padding requires complete key tiles and head dimension 128")
    params = [scale, zero_tiles] if zero_tiles else [scale]
    kernel = fwd_kernel(register_q=register_q, zero_tail=bool(zero_tiles), fp16_qkv=fp16_qkv)
    out, lse = kernel(
        inputs=[q, k, v_seq, pr, mx.array(params, dtype=mx.float32)],
        template=[
            ("T", q.dtype),
            ("BQ", bq),
            ("BKV", bkv),
            ("BD", D),
            ("WMA", wm),
            ("WNA", wn),
            ("ALIGN_Q", qL % bq == 0),
            ("ALIGN_K", valid_keys is None and kL % bkv == 0),
        ],
        grid=(NQ * 32, H * wm, B * wn),
        threadgroup=(32, wm, wn),
        output_shapes=[(B, qL, H, D), (B, H, qL)],
        output_dtypes=[dtype, mx.float32],
    )
    return out, lse


DELTA_BODY = """
    // delta (B, H, Lp) = rowsum(dO * O) over the head width; dO and O are sequence-major (B, L, H, D). Rows past L
    // (the tile padding) are zero. One simdgroup per row: each lane sums D / 32 products in order, then simd_sum --
    // the order MLX's row reduction uses, and bf16 x bf16 products are exact in float32.
    const uint row = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint H = uint(dims[1]);
    const uint L = uint(dims[2]);
    const uint Lp = uint(dims[3]);
    if (row >= uint(dims[0]) * H * Lp) { return; }
    const uint l = row % Lp;
    const uint bh = row / Lp;
    float acc = 0.0f;
    if (l < L) {
      const size_t off = (size_t(bh / H) * L + l) * size_t(H) * D + size_t(bh % H) * D + lane * (D / 32);
      for (int e = 0; e < D / 32; e++) {
        acc += float(dout[off + e]) * float(o[off + e]);
      }
    }
    acc = simd_sum(acc);
    if (lane == 0) { delta[row] = acc; }
"""


@lru_cache(maxsize=None)
def delta_kernel():
    return mx.fast.metal_kernel(
        name="sdpa_bwd_delta_seq",
        input_names=["dout", "o", "dims"],
        output_names=["delta"],
        source=DELTA_BODY,
        ensure_row_contiguous=True,
    )


def backward_delta(dout_seq, out_seq, lp):
    """rowsum(dO * O) in float32 as (B, H, lp), zero past the true length; dO and O sequence-major (B, L, H, D)."""
    B, L, H, D = out_seq.shape
    assert D in (128, 256) and dout_seq.shape == out_seq.shape and lp >= L
    rows = B * H * lp
    return delta_kernel()(
        inputs=[dout_seq, out_seq, mx.array([B, H, L, lp], dtype=mx.int32)],
        template=[("T", out_seq.dtype), ("D", D)],
        grid=(32, -(-rows // 8) * 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(B, H, lp)],
        output_dtypes=[mx.float32],
    )[0]


DIRECT_BODY = """
    // out[z] (M x D) = op(A[z]) @ B[z] for z = b * H + h; A (M, K), or (K, M) when TA, row-major per z.
    // B (K rows) and out (M rows) are head-major when BS / OS is false (z * rows * D, row stride D) and
    // sequence-major when true (b * rows * H * D + h * D, row stride H * D).
    // Each simdgroup computes RM x CN fragments of 8 x 8. Operands go straight to registers (no threadgroup
    // memory); every output accumulates over K in order, eight at a time, in float32.
    const uint z = threadgroup_position_in_grid.y;
    const uint row0 = threadgroup_position_in_grid.x * (8 * RM);
    const uint col0 = threadgroup_position_in_grid.z * 128 + simdgroup_index_in_threadgroup * (8 * CN);
    const uint lane = thread_index_in_simdgroup;
    // Metal's 8 x 8 matrix fragment gives each lane two adjacent columns.
    const uint r = ((lane >> 1) & 3) + ((lane >> 4) << 2);
    const uint c = ((lane >> 3) & 1) * 4 + (lane & 1) * 2;
    const size_t zb = z / H;
    const size_t zh = z % H;
    const device T* A = a + size_t(z) * M * K;
    const size_t bh = zh / (H / BH);
    const size_t b_ld = BS ? size_t(BH) * D : D;
    const device T* Bm = b + (BS ? zb * K * BH * D + bh * D : (zb * BH + bh) * K * D);
    const size_t o_ld = OS ? size_t(H) * D : D;
    device OutT* O = out + (OS ? zb * M * H * D + zh * D : size_t(z) * M * D);

    simdgroup_float8x8 acc[CN][RM];
    #pragma clang loop unroll(full)
    for (int j = 0; j < CN; ++j) {
      #pragma clang loop unroll(full)
      for (int i = 0; i < RM; ++i) {
        acc[j][i].thread_elements()[0] = 0.0f;
        acc[j][i].thread_elements()[1] = 0.0f;
      }
    }
    for (uint base = 0; base < K; base += 8) {
      simdgroup_bfloat8x8 left[RM], right[CN];
      #pragma clang loop unroll(full)
      for (uint i = 0; i < RM; ++i) {
        const uint row = row0 + i * 8 + r;
        const size_t off = TA ? size_t(base + c) * M + row : size_t(row) * K + base + c;
        left[i].thread_elements()[0] = A[off];
        left[i].thread_elements()[1] = A[off + (TA ? M : 1)];
      }
      #pragma clang loop unroll(full)
      for (uint j = 0; j < CN; ++j) {
        const size_t off = size_t(base + r) * b_ld + col0 + j * 8 + c;
        right[j].thread_elements()[0] = Bm[off];
        right[j].thread_elements()[1] = Bm[off + 1];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < RM; ++i)
          simdgroup_multiply_accumulate(acc[j][i], left[i], right[j], acc[j][i]);
      }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < CN; ++j) {
      #pragma clang loop unroll(full)
      for (uint i = 0; i < RM; ++i) {
        const size_t off = size_t(row0 + i * 8 + r) * o_ld + col0 + j * 8 + c;
        O[off] = static_cast<OutT>(acc[j][i].thread_elements()[0]);
        O[off + 1] = static_cast<OutT>(acc[j][i].thread_elements()[1]);
      }
    }
"""


@lru_cache(maxsize=1)
def _direct_kernel():
    return mx.fast.metal_kernel(
        name="attention_direct_bgemm", input_names=["a", "b"], output_names=["out"], source=DIRECT_BODY
    )


def _fit_bgemm(a, b, *, transpose_a: bool, tile=FIT_SELF_TILE, heads: int = 1, b_seq: bool = False,
               out_seq: bool = False, b_heads: int | None = None, fp32: bool = False, wide: bool = False):
    """op(a[z]) @ b[z] on the direct tile, z = batch * heads + head; bf16 only.

    A has one matrix per query head. B may use fewer heads and can be in sequence order.
    D is 128 or 256. Each threadgroup writes 128 columns. Set fp32 for unreduced K/V partials.
    """
    if tile != FIT_SELF_TILE:
        assert not (b_seq or out_seq), "only the direct tile reads or writes sequence-major operands"
        return bgemm(a, b, transpose_a=transpose_a, tile=tile)
    z = a.shape[0]
    m, k = (a.shape[2], a.shape[1]) if transpose_a else (a.shape[1], a.shape[2])
    batch = z // heads
    bh = heads if b_heads is None else b_heads
    d = b.shape[-1]
    assert heads % bh == 0 and d in (128, 256)
    expected_b = (batch, k, bh, d) if b_seq else (batch * bh, k, d)
    out_type = mx.float32 if fp32 else a.dtype
    assert a.dtype == b.dtype == mx.bfloat16 and tuple(b.shape) == expected_b, (a.shape, b.shape, expected_b)
    assert m % 32 == 0 and k % 8 == 0 and z == batch * heads
    # Two 16 × 64 groups instead of four 32 × 32 groups. Same 8-element
    # reduction order, fewer reads of P and dS per output row.
    rows, cols = (2, 8) if wide else (4, 4)
    groups = 16 // cols
    return _direct_kernel()(
        inputs=[a, b],
        template=[("T", a.dtype), ("M", m), ("K", k), ("H", heads), ("TA", transpose_a), ("BS", b_seq),
                  ("OS", out_seq), ("BH", bh), ("D", d), ("OutT", out_type), ("RM", rows), ("CN", cols)],
        grid=(m // (8 * rows) * 32, z * groups, d // 128),
        threadgroup=(32, groups, 1),
        output_shapes=[(batch, m, heads, d) if out_seq else (z, m, d)],
        output_dtypes=[out_type],
    )[0]


def _pad_seq(x, n):
    L = x.shape[1]
    return x if L == n else mx.pad(x, [(0, 0), (0, n - L), (0, 0), (0, 0)])


def _check_reduction(q, k, v_seq, reduction):
    if (
        not isinstance(reduction, query_gradient.Reduction) or q.ndim != 4 or k.shape != q.shape
        or q.dtype != mx.float32 or k.dtype != q.dtype or v_seq.dtype != q.dtype
        or v_seq.shape != (q.shape[0], q.shape[2], q.shape[1], q.shape[3])
        or q.shape[2] != reduction.grid[0] * reduction.grid[1]
        or not mixed_backward.use_m3_extended() or not mixed_backward.aligned_m3_length(q.shape[2])
        or not _large_mixed_tile(*q.shape[:3], q.shape[2], q.shape[3])
    ):
        raise ValueError("query reduction requires aligned mixed M3 image self-attention")


def attention_backward_seq(
    q, k, v_seq, out_seq, lse, dout_seq, scale, *, valid_keys=None, query_reduction: query_gradient.Reduction | None = None,
    fp16_qkv: bool = False,
):
    """Backward for sequence-major V, output, and dO. Return gradients in their primal layouts.
    Shared K/V gradients are reduced in FP32 before the single BF16 cast.
    Optional query reduction preserves the original forward but approximates all three derivatives.
    """
    rows = None
    if query_reduction is not None:
        if valid_keys is not None:
            raise ValueError("query reduction does not support masked attention")
        _check_reduction(q, k, v_seq, query_reduction)
        rows = query_gradient.pack(q, out_seq, lse, dout_seq, query_reduction.grid, paired=query_reduction.paired)
        q, out_seq, lse, dout_seq = rows.q, rows.output, rows.lse, rows.grad
        mixed_backward.record("query_pairs" if query_reduction.paired else "query_energy")
    B, H, qL, D = q.shape
    hk, kL = k.shape[1:3]
    qLp, kLp = -(-qL // TILE) * TILE, -(-kL // TILE) * TILE
    bk, wm, wn, swz, fused = (PDS_LAYOUT[key] for key in ("bk", "wm", "wn", "swz", "fused"))
    # In the mixed VJP, reconstruct scores, probabilities, dP and dS in
    # FP32. Halve BK to fit the wider inputs in threadgroup memory. Only
    # round P and dS when storing them for the three gradient GEMMs.
    mixed = q.dtype == mx.float32
    if mixed:
        if D != 128 or hk != H or valid_keys is not None:
            raise ValueError("mixed backward requires unmasked 128-dimensional MHA")
        bk = 16
    delta = backward_delta(dout_seq, out_seq, qLp)
    qp, kp = _pad_len(q, qLp), _pad_len(k, kLp)
    vp, dop = _pad_seq(v_seq, kLp), _pad_seq(dout_seq, qLp)
    lsep = lse if qLp == qL else mx.pad(lse, [(0, 0), (0, 0), (0, qLp - qL)])
    tile = TILE
    if fp16_qkv:
        if not mixed or dop.dtype != mx.float32:
            raise ValueError("FP16 score operands require a full-precision incoming gradient")
        # Change only the inputs to score reconstruction. The final three
        # gradient GEMMs still read the original operands and paired rows.
        tile, wm, wn, swz = 32, 2, 1, 0
        mixed_backward.record("attention_fp16_scores")
    score_type = mx.float16 if fp16_qkv else q.dtype
    tm, tn = qLp // tile, kLp // tile
    gx = tn << swz
    gy = (tm + (1 << swz) - 1) >> swz
    dims = (
        mx.array([qL, kL, qLp, kLp, H, hk], dtype=mx.int32)
        if valid_keys is None
        else mx.concatenate([mx.array([qL]), valid_keys, mx.array([qLp, kLp, H, hk])])
    )
    p, ds = pds_kernel(sequence_major=True, mixed=mixed, fp16_qkv=fp16_qkv)(
        inputs=[
            qp.astype(score_type), kp.astype(score_type), vp.astype(score_type), dop,
            lsep, delta, mx.array([scale], dtype=mx.float32), dims,
        ],
        template=[("T", score_type), ("BM", tile), ("BN", tile), ("BK", bk), ("WM", wm), ("WN", wn), ("SWZ", swz),
                  ("D", D), ("FUSED", fused)],
        grid=(gx * 32, gy * wn, wm * B * H),
        threadgroup=(32, wn, wm),
        output_shapes=[(B, H, qLp, kLp), (B, H, qLp, kLp)],
        output_dtypes=[mx.bfloat16, mx.bfloat16] if mixed else [q.dtype, q.dtype],
    )
    if mixed:
        # P and dS use representative rows above. For dK and dV the two
        # original rows contribute their combined weight and dO respectively.
        if rows is not None and rows.key_operand is not None:
            qp = _pad_len(rows.key_operand, qLp)
            dop = _pad_seq(rows.value_operand, qLp)
        qp, kp, dop = (x.astype(mx.bfloat16) for x in (qp, kp, dop))
    if hk != H:
        z = B * H
        p3, ds3 = p.reshape(z, qLp, kLp), ds.reshape(z, qLp, kLp)
        dq = _fit_bgemm(ds3, kp.reshape(B * hk, kLp, D), transpose_a=False, heads=H, b_heads=hk)
        dq = dq.reshape(B, H, qLp, D)

        def reduce_kv(x):
            return x.reshape(B, hk, H // hk, kLp, D).sum(axis=2).astype(q.dtype)

        dk = reduce_kv(_fit_bgemm(ds3, qp.reshape(z, qLp, D), transpose_a=True, fp32=True))
        dv = reduce_kv(_fit_bgemm(p3, dop, transpose_a=True, heads=H, b_seq=True, fp32=True))
        dv = dv.transpose(0, 2, 1, 3)
    elif mixed or min(qLp, kLp) >= STEEL_GEMM_MIN_LEN:  # the route ``attention_backward`` sends to its steel tile
        wide = rows is not None or (mixed and _large_mixed_tile(B, H, qL, kL, D))
        if wide:
            mixed_backward.record("attention_wide_vjp")
        z = B * H
        p3, ds3 = p.reshape(z, qLp, kLp), ds.reshape(z, qLp, kLp)
        dv = _fit_bgemm(p3, dop, transpose_a=True, heads=H, b_seq=True, out_seq=True, fp32=mixed, wide=wide)
        dq = _fit_bgemm(ds3, kp.reshape(z, kLp, D), transpose_a=False, fp32=mixed, wide=wide).reshape(B, H, qLp, D)
        dk = _fit_bgemm(ds3, qp.reshape(z, qLp, D), transpose_a=True, fp32=mixed, wide=wide).reshape(B, H, kLp, D)
    else:  # short keys (cross-attention): MLX's GEMMs, as ``attention_backward``; dO read in place
        dv = mx.matmul(p.swapaxes(-1, -2), dop.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
        dq = mx.matmul(ds, kp)
        dk = mx.matmul(ds.swapaxes(-1, -2), qp)
    if qLp != qL:
        dq = dq[:, :, :qL]
    if kLp != kL:
        dk, dv = dk[:, :, :kL], dv[:, :kL]
    if rows is not None:
        dq = rows.expand(dq)
    return dq, dk, dv


def _grouped_backward(q, k, v_seq, out_seq, lse, dout_seq, scale, heads, *, valid_keys=None):
    """Reduce temporary score storage without splitting any softmax.

    Each group contains complete, independent heads. The dependency on all
    three gradients of the previous group lets MLX recycle P and dS. Peak
    storage also depends on buffer lifetimes in the Metal command queue.
    """
    ratio = q.shape[1] // k.shape[1]
    groups = []
    for start in range(0, q.shape[1], heads):
        s = slice(start, start + heads)
        kv = slice(start // ratio, (start + heads) // ratio)
        parts = [q[:, s], k[:, kv], v_seq[:, :, kv], out_seq[:, :, s], lse[:, s], dout_seq[:, :, s]]
        if groups:
            parts = mx.depends(parts, list(groups[-1]))
        groups.append(attention_backward_seq(*(mx.contiguous(x) for x in parts), scale, valid_keys=valid_keys))
    return tuple(mx.concatenate(values, axis=axis) for values, axis in zip(zip(*groups), (1, 1, 2)))


@lru_cache(maxsize=None)
def _fit_fn(
    scale: float, backward_heads: int = 0, mixed: bool = False, zero_tiles: int = 0,
    *, query_reduction: query_gradient.Reduction | None = None, fp16_qkv: bool = False,
):
    @mx.custom_function
    def attn(q, k, v_seq):
        return attention_forward_seq(q, k, v_seq, scale, mixed=mixed, zero_tiles=zero_tiles, fp16_qkv=fp16_qkv)

    @attn.vjp
    def attn_vjp(primals, cotangents, outputs):
        q, k, v_seq = primals
        out_seq, lse = outputs
        dout_seq = mx.contiguous(cotangents[0].astype(q.dtype))  # free when it arrives sequence-major
        if 0 < backward_heads < q.shape[1]:
            return _grouped_backward(q, k, v_seq, out_seq, lse, dout_seq, scale, backward_heads)
        return attention_backward_seq(
            q, k, v_seq, out_seq, lse, dout_seq, scale, query_reduction=query_reduction, fp16_qkv=fp16_qkv,
        )

    return attn


def fit_sdpa(
    q, k, v, scale, *, backward_heads: int = 0, mixed: bool = False,
    query_reduction: query_gradient.Reduction | None = None,
):
    """Fitted Metal SDPA without a mask. BF16 by default, FP32 forward with BF16 gradient GEMMs in mixed mode.

    The output is a head-major view of a sequence-major buffer. Positive backward_heads limits
    heads per backward group. Each group must keep the queries sharing a KV head together.
    Zero retains full-width backward. Callers select supported shapes before tracing.
    """
    if backward_heads < 0:
        raise ValueError("backward_heads must be non-negative")
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected rank-four query, key and value tensors with matching key and value shapes")
    b, h, n, d = q.shape
    bk, hk, m, dk = k.shape
    if min(b, h, n, hk, m) <= 0 or b != bk or d != dk or d not in (128, 256) or h % hk:
        raise ValueError("unsupported fitted attention shape or head ratio")
    if 0 < backward_heads < q.shape[1] and backward_heads % (q.shape[1] // k.shape[1]):
        raise ValueError("backward_heads must preserve the queries sharing a KV head")
    v_seq = mx.contiguous(v.transpose(0, 2, 1, 3))
    if query_reduction is not None:
        if not mixed or backward_heads:
            raise ValueError("query reduction requires full-width mixed attention")
        _check_reduction(q, k, v_seq, query_reduction)
    # Select before query reduction and capture the choice in the VJP cache key.
    fp16_qkv = (
        mixed and not backward_heads and h == hk and mixed_backward.use_m3_fp16_attention()
        and _large_mixed_tile(b, h, n, m, d) and _register_sources(fp16_qkv=True) is not None
    )
    fn = _fit_fn(float(scale), backward_heads, mixed, query_reduction=query_reduction, fp16_qkv=fp16_qkv)
    out_seq = fn(mx.contiguous(q), mx.contiguous(k), v_seq)[0]
    return out_seq.transpose(0, 2, 1, 3)


def zero_padded_sdpa(q, k, v, *, scale: float, full_width: int):
    """Unmasked attention over live K/V with an implicit constant zero suffix.

    Callers must establish that omitted K and V are identically zero and
    receive no gradients. A zero input to a biased projection does not qualify.
    Preserve the original denominator and take gradients through retained rows.
    """
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected rank-four attention inputs with matching key and value shapes")
    b, h, n, d = q.shape
    bk, hk, m, dk = k.shape
    if min(b, h, n, hk, m, d) <= 0 or (b, h, d) != (bk, hk, dk):
        raise ValueError("incompatible attention dimensions")
    if type(full_width) is not int or full_width < m:
        raise ValueError("full_width must be an integer at least as large as the retained width")
    missing = full_width - m
    if missing and full_width % BKV == 0 and m % BKV == 0:
        group = mixed_backward.attention_group(q, k, v, None) if mixed_backward.active() else None
        mixed = group is not None
        if mixed or (q.dtype == mx.bfloat16 and supported(q, k, v)):
            if mixed:
                mixed_backward.record("attention_mixed")
                mixed_backward.record("attention_mixed_zero_tail")
            v_seq = mx.contiguous(v.transpose(0, 2, 1, 3))
            attend = _fit_fn(float(scale), group or 0, mixed, zero_tiles=missing // BKV)
            return attend(mx.contiguous(q), mx.contiguous(k), v_seq)[0].transpose(0, 2, 1, 3)
    if missing:
        pads = [(0, 0), (0, 0), (0, missing), (0, 0)]
        k, v = mx.pad(k, pads), mx.pad(v, pads)
    return scaled_dot_product_attention(q, k, v, scale=scale)


@lru_cache(maxsize=16)
def _prefix_fn(scale: float, backward_heads: int):
    @mx.custom_function
    def attn(q, k, v_seq, count):
        return attention_forward_seq(q, k, v_seq, scale, valid_keys=count)

    @attn.vjp
    def backward(primals, cotangents, outputs):
        q, k, v_seq, count = primals
        dout = mx.contiguous(cotangents[0].astype(q.dtype))
        if 0 < backward_heads < q.shape[1]:
            grads = _grouped_backward(q, k, v_seq, *outputs, dout, scale, backward_heads, valid_keys=count)
        else:
            grads = attention_backward_seq(q, k, v_seq, *outputs, dout, scale, valid_keys=count)
        return *grads, mx.zeros_like(count)

    return attn


def prefix_sdpa(q, k, v, *, scale: float, valid_keys: mx.array, fitted: bool = False, backward_heads: int = 0):
    """Attend to a nonempty prefix of K and V shared by the batch.

    Keep all query rows. The caller discards padded query outputs before the
    loss and passes the same prefix to every attention layer in that stream.
    The one-element count is an explicit graph input, including in the VJP.
    """
    if valid_keys.shape != (1,) or valid_keys.dtype != mx.int32:
        raise ValueError("valid_keys must be one int32 count shared by the batch")
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("expected rank-four attention inputs and matching key and value shapes")
    b, h, length, d = q.shape
    bk, hk, width, dk = k.shape
    if min(b, h, hk, length, width, d) <= 0 or bk != b or d != dk or h % hk:
        raise ValueError("incompatible attention dimensions")
    if backward_heads < 0 or (0 < backward_heads < h and backward_heads % (h // hk)):
        raise ValueError("backward_heads must be non-negative and preserve the queries sharing a KV head")
    # Bound the loop even if a graph is called with a malformed dynamic count.
    count = mx.clip(valid_keys, 1, width)
    if (
        fitted and d in (128, 256) and q.dtype == k.dtype == v.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu and mx.metal.is_available()
    ):
        v_seq = mx.contiguous(v.transpose(0, 2, 1, 3))
        out = _prefix_fn(float(scale), backward_heads)(mx.contiguous(q), mx.contiguous(k), v_seq, count)[0]
        return out.transpose(0, 2, 1, 3)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mx.arange(width) < count)


@lru_cache(maxsize=1)
def _probe_fit_path():
    # The direct tile on signed integers (every dot exact in float32), head- and sequence-major, non-square.
    for transpose in (True, False):
        m, k, heads = 96, 192, 3
        shape = (2 * heads, k, m) if transpose else (2 * heads, m, k)
        a = mx.random.randint(-3, 4, shape, key=mx.random.key(121)).astype(mx.bfloat16)
        b = mx.random.randint(-3, 4, (2 * heads, k, 128), key=mx.random.key(122)).astype(mx.bfloat16)
        expected = ((a.swapaxes(1, 2) if transpose else a).astype(mx.float32) @ b.astype(mx.float32)).astype(
            mx.bfloat16
        )
        b_seq = mx.contiguous(b.reshape(2, heads, k, 128).transpose(0, 2, 1, 3))
        got = _fit_bgemm(a, b, transpose_a=transpose)
        got_seq = _fit_bgemm(a, b_seq, transpose_a=transpose, heads=heads, b_seq=True, out_seq=True)
        want_seq = expected.reshape(2, heads, m, 128).transpose(0, 2, 1, 3)
        if not (mx.array_equal(expected, got).item() and mx.array_equal(want_seq, got_seq).item()):
            return False, f"direct attention tile failed transpose_a={transpose}"
    # The whole fitted path against the default path, bit for bit: an odd short case (MLX GEMM route, padding) and
    # a steel-route case (direct tile, padding), with v as the transposed view the trainers pass.
    keys = mx.random.split(mx.random.key(20261211), 8)
    for (ql, kl), (kq, kk, kv, kd) in zip(((100, 70), (1030, 1030)), (keys[:4], keys[4:])):
        q = (mx.random.normal((1, 2, ql, 128), key=kq) * 1.5).astype(mx.bfloat16)
        k = (mx.random.normal((1, 2, kl, 128), key=kk) * 1.5).astype(mx.bfloat16)
        v = mx.random.normal((1, kl, 2, 128), key=kv).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        do = mx.random.normal((1, 2, ql, 128), key=kd).astype(mx.bfloat16)
        scale = 128**-0.5
        ref = mx.vjp(lambda a, b, c: _attn_fn(scale)(a, b, c)[0], [q, k, v], [do])
        got = mx.vjp(lambda a, b, c: fit_sdpa(a, b, c, scale), [q, k, v], [do])
        mx.eval(ref, got)
        for name, x, y in zip(("output", "dq", "dk", "dv"), [*ref[0], *ref[1]], [*got[0], *got[1]]):
            if not mx.array_equal(x, y).item():
                return False, f"fitted attention {name} differs from the default path at {ql}x{kl}"
    return True, None


@lru_cache(maxsize=1)
def _probe_groups() -> tuple[bool, str | None]:
    keys = mx.random.split(mx.random.key(225), 4)
    q, k, v, g = [
        mx.random.normal((1, n, 3, 128), key=key).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        for n, key in zip((1030, 1025, 1025, 1030), keys)
    ]

    def run(q, k, v, g, heads=2):
        def fn(a, b, c):
            return fit_sdpa(a, b, c, 128**-0.5, backward_heads=heads)

        vals, grads = mx.vjp(fn, [q, k, v], [g])
        return [*vals, *grads]

    reference = run(q, k, v, g, 0)
    for variant in (run, mx.compile(run)):
        result = variant(q, k, v, g)
        mx.eval(reference, result)
        for name, x, y in zip(("out", "dq", "dk", "dv"), reference, result):
            if not mx.array_equal(x, y).item():
                return False, f"grouped attention {name} differs from full-width fitted attention"
    return True, None


@lru_cache(maxsize=2)
def _check_zero_tail(mixed: bool):
    inputs = [
        mx.random.normal((1, 2, n, 128), key=mx.random.key(i)).astype(mx.float32 if mixed else mx.bfloat16)
        for i, n in enumerate((129, 80, 80, 129))
    ]
    scale = 128**-0.5

    def reference(q, k, v):
        pads = [(0, 0), (0, 0), (0, 432), (0, 0)]
        return fit_sdpa(q, mx.pad(k, pads), mx.pad(v, pads), scale, mixed=mixed)

    def compact(q, k, v):
        return zero_padded_sdpa(q, k, v, scale=scale, full_width=512)

    def run(fn):
        outputs, grads = mx.vjp(fn, inputs[:3], inputs[3:])
        return [*outputs, *grads]

    actual = mixed_backward.gradient_step(run, compact) if mixed else run(compact)
    for ref, got in zip(run(reference), actual, strict=True):
        if not mx.array_equal(ref, got).item():
            return False, "zero-tail probe differs from fitted attention"
    return True, None


def zero_tail_probe(*, mixed: bool = False) -> tuple[bool, str | None]:
    """Check the installed header and the full forward/backward route before opt-in use."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False, "the default device is not a Metal GPU"
    try:
        return _check_zero_tail(mixed)
    except Exception as exc:  # noqa: BLE001 - report unavailable Metal implementations at setup
        return False, f"{type(exc).__name__}: {exc}"


def fit_probe(*, grouped: bool = False) -> tuple[bool, str | None]:
    """Build and run the fitted path once on small cases; ``(True, None)`` only when it matches the default path
    bit for bit. Cached once tried on the GPU."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False, "the default device is not a Metal GPU"
    try:
        ok, why = _probe_fit_path()
        if ok and grouped:
            return _probe_groups()
        return ok, why
    except Exception as exc:  # noqa: BLE001 - opt-in probe failure selects the current kernels
        return False, f"{type(exc).__name__}: {exc}"


_PROBE_RESULT: tuple[bool, str | None] | None = None


def probe() -> tuple[bool, str | None]:
    """Build and run both kernels once on a small odd-sized case; ``(True, None)`` or ``(False, reason)``.

    Checks the forward is bit-identical to ``mx.fast.scaled_dot_product_attention`` and the gradients are within
    bf16 rounding of MLX's own VJP. Cached once tried on the GPU."""
    global _PROBE_RESULT
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return (False, "the default device is not a Metal GPU")
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261209), 4)
        q = (mx.random.normal((1, 2, 100, 128), key=keys[0]) * 1.5).astype(mx.bfloat16)
        k = (mx.random.normal((1, 2, 70, 128), key=keys[1]) * 1.5).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 70, 128), key=keys[2]).astype(mx.bfloat16)
        do = mx.random.normal((1, 2, 100, 128), key=keys[3]).astype(mx.bfloat16)
        scale = 128**-0.5
        ref_out, ref_grads = mx.vjp(
            lambda a, b, c: mx.fast.scaled_dot_product_attention(a, b, c, scale=scale), [q, k, v], [do]
        )
        out, grads = mx.vjp(lambda a, b, c: sdpa(a, b, c, scale), [q, k, v], [do])
        mx.eval(ref_out, ref_grads, out, grads)
        if not bool(mx.array_equal(out[0], ref_out[0]).item()):
            _PROBE_RESULT = (False, "forward differs from mx.fast.scaled_dot_product_attention")
            return _PROBE_RESULT
        for i, (got, ref) in enumerate(zip(grads, ref_grads)):
            ref32 = ref.astype(mx.float32)
            err = float(mx.linalg.norm((got.astype(mx.float32) - ref32).reshape(-1))) / (
                float(mx.linalg.norm(ref32.reshape(-1))) + 1e-12
            )
            if not err <= 2e-2:
                _PROBE_RESULT = (False, f"gradient {'qkv'[i]} differs from MLX's VJP (rel {err:.3g})")
                return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - a header or build change in MLX means "use mx.fast"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT
