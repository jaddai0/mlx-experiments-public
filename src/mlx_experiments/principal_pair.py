from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from . import mixed_backward

# For one pair of rows the target is H.T @ X. Its nonzero squared singular values
# are the eigenvalues of (X @ X.T) @ (H @ H.T), a 2x2 matrix. Keep the leading
# component, computed from six FP32 reductions, without forming the outer products.
_SUM_GRAMS = """    gx = simd_sum(gx);
    gh = simd_sum(gh);
    if (!lane) { tx[sg] = gx; th[sg] = gh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gx = simd_sum(lane < TG/32 ? tx[lane] : float3(0));
    gh = simd_sum(lane < TG/32 ? th[lane] : float3(0));

"""
_FACTOR_PAIR = """    // Balance both row pairs with reciprocal scalings. Zero outer products
    // contribute zero even when only one of the operands vanishes.
    float top = max(gh.x, gh.z);
    if (top > 0) gh /= top;
    float m = max(gx.x, gx.z);
    if (m > 0) gx /= m;
    float2 diag = sqrt(gx.xz * gh.xz);
    float2 sx = float2(diag.x > 0 ? sqrt(gh.x / diag.x) : 0, diag.y > 0 ? sqrt(gh.z / diag.y) : 0);
    float2 sh = float2(diag.x > 0 ? sqrt(gx.x / diag.x) : 0, diag.y > 0 ? sqrt(gx.z / diag.y) : 0);
    float scale = max(diag.x, diag.y);
    if (scale == 0) scale = 1;
    gx = float3(diag.x, gx.y * sx.x * sx.y, diag.y) / scale;
    gh = float3(diag.x, gh.y * sh.x * sh.y, diag.y) / scale;

    // Choose the better conditioned eigenvector formula. On a tie, project
    // onto the dominant row of H and retain its cross term.
    float p = dot(gx.xy, gh.xy), q = dot(gx.xy, gh.yz);
    float r = dot(gx.yz, gh.xy), s = dot(gx.yz, gh.yz);
    float mu = .5f * (p + s + sqrt(max(0.f, (p-s)*(p-s) + 4.f*q*r)));
    float2 l = float2(q, mu-p), z = float2(mu-s, r);
    float2 u = dot(l,l) >= dot(z,z) ? l : z;
    float peak = max(abs(u.x), abs(u.y));
    if (peak > 1.e-6f) u /= peak;
    float2 w = float2(dot(gh.xy,u), dot(gh.yz,u));
    float norm = dot(w,u);
    if (peak <= 1.e-6f || norm < 1.e-5f) {
        u = gh.x >= gh.z ? float2(1,0) : float2(0,1);
        w = float2(dot(gh.xy,u), dot(gh.yz,u));
        norm = dot(w,u);
    }
    w = norm > 0 ? w * sx / norm : float2(0);
    u *= sh;"""
_SOURCE = """
    const uint row = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const device bfloat4* xx = (const device bfloat4*)x + row * 2 * (K/4) + t;
    const device bfloat4* hh = (const device bfloat4*)h + row * 2 * (N/4) + t;
    device bfloat4* destx = (device bfloat4*)xp + row * (K/4) + t;
    device bfloat4* desth = (device bfloat4*)hp + row * (N/4) + t;
    constexpr int CX = K/(4*TG), CH = N/(4*TG);
    float3 gx = 0, gh = 0;
    #pragma clang loop unroll(full)
    for (int j=0; j<CX; ++j) {
        float4 l = float4(xx[j*TG]), r = float4(xx[j*TG + K/4]);
        gx += float3(dot(l,l), dot(l,r), dot(r,r));
    }
    #pragma clang loop unroll(full)
    for (int j=0; j<CH; ++j) {
        float4 l = float4(hh[j*TG]), r = float4(hh[j*TG + N/4]);
        gh += float3(dot(l,l), dot(l,r), dot(r,r));
    }
    threadgroup float3 tx[TG/32], th[TG/32];
""" + _SUM_GRAMS + _FACTOR_PAIR + """
    #pragma clang loop unroll(full)
    for (int j=0; j<CX; ++j) {
        float4 a = float4(xx[j*TG]), b = float4(xx[j*TG + K/4]);
        destx[j*TG] = bfloat4(w.x*a + w.y*b);
    }
    #pragma clang loop unroll(full)
    for (int j=0; j<CH; ++j) {
        float4 a = float4(hh[j*TG]), b = float4(hh[j*TG + N/4]);
        desth[j*TG] = bfloat4(u.x*a + u.y*b);
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="principal_pair_operands",
        input_names=["x", "h"],
        output_names=["xp", "hp"],
        ensure_row_contiguous=True,
        source=_SOURCE,
    )


def operands(x: mx.array, h: mx.array) -> tuple[mx.array, mx.array]:
    # Linearize only within each image. Every thread processes whole vectors.
    group = 256
    k, n = x.shape[-1], h.shape[-1]
    if (
        x.dtype != mx.bfloat16 or h.dtype != x.dtype or x.ndim not in (3, 4, 5)
        or h.shape[:-1] != x.shape[:-1] or min(k, n, x.size) <= 0
        or k % (4 * group) or n % (4 * group) or (x.size // k // x.shape[0]) % 2
    ):
        raise ValueError("principal pairs require matching BF16 rows, even image lengths and aligned channel counts")
    pairs = x.size // k // 2
    a, b = _kernel()(
        inputs=[x, h], template=[("K", k), ("N", n), ("TG", group)],
        grid=(pairs * group, 1, 1), threadgroup=(group, 1, 1),
        output_shapes=[(pairs, k), (pairs, n)], output_dtypes=[x.dtype, h.dtype],
    )
    return a, b


def weight_gradient(x: mx.array, h: mx.array) -> mx.array:
    from . import frozen_gemm, weight_grad

    grid = mixed_backward.spatial_grid()
    if grid is None:
        a, b = operands(x, h)
    else:
        from . import spatial_projection

        a, b = spatial_projection.operands(x, h, grid)
        mixed_backward.record("spatial_projection")
    if 8192 in (x.shape[-1], h.shape[-1]):
        mixed_backward.record("principal_mlp")
        return weight_grad.tn_matmul(b, a, mx.bfloat16, frozen_gemm.NN_TUNED)
    mixed_backward.record("principal_attention")
    return b.T @ a
