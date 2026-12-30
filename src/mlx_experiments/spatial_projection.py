"""Two levels of pair projection over row-major image patches for the M3 training VJP."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .principal_pair import _FACTOR_PAIR, _SUM_GRAMS

# Project each pair to BF16, then do the same on the two resulting rows. The
# scratch arrays are reused three times. All SIMD groups must have finished
# reading the sums before the next pair can overwrite them.
_REDUCE = _SUM_GRAMS + "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" + _FACTOR_PAIR
_SOURCE = """
    const uint t = thread_position_in_threadgroup.x;
    const uint across = threadgroups_per_grid.x, depth = threadgroups_per_grid.z;
    const uint row_y = threadgroup_position_in_grid.z*threadgroups_per_grid.y + threadgroup_position_in_grid.y;
    const uint row_x = threadgroup_position_in_grid.x;
    const uint row = row_y*across+row_x;
    const uint first_token = row_y*(4*across) + row_x*(depth==4?1:(depth==2?2:4));
    const uint A = depth==4 ? across : 1;
    const uint step = depth==1 ? 2 : 2*across;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    constexpr int CX = K/(4*TG), CH = N/(4*TG);
    threadgroup float3 tx[TG/32], th[TG/32];
    bfloat4 X[2][CX], H[2][CH];

    #pragma clang loop unroll(full)
    for (uint pair=0;pair<2;pair++){
        uint first = first_token + pair*step;
        const device bfloat4* xx = (const device bfloat4*)x + first*(K/4) + t;
        const device bfloat4* hh = (const device bfloat4*)h + first*(N/4) + t;
        float3 gx = 0, gh = 0;
        bfloat4 x0[CX],x1[CX],h0[CH],h1[CH];
        #pragma clang loop unroll(full)
        for (int j=0;j<CX;++j){
            bfloat4 a=xx[j*TG],b=xx[j*TG+A*(K/4)];
            x0[j]=a; x1[j]=b;
            float4 l=float4(a),r=float4(b);
            gx += float3(dot(l,l), dot(l,r), dot(r,r));
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<CH;++j){
            bfloat4 a=hh[j*TG],b=hh[j*TG+A*(N/4)];
            h0[j]=a; h1[j]=b;
            float4 l=float4(a),r=float4(b);
            gh += float3(dot(l,l), dot(l,r), dot(r,r));
        }
""" + _REDUCE + """
        #pragma clang loop unroll(full)
        for (int j=0;j<CX;++j){
            float4 a=float4(x0[j]),b=float4(x1[j]);
            X[pair][j]=bfloat4(w.x*a+w.y*b);
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<CH;++j){
            float4 a=float4(h0[j]),b=float4(h1[j]);
            H[pair][j]=bfloat4(u.x*a+u.y*b);
        }
    }
    float3 gx=0, gh=0;
    #pragma clang loop unroll(full)
    for(int j=0;j<CX;++j){
        float4 l=float4(X[0][j]),r=float4(X[1][j]);
        gx += float3(dot(l,l), dot(l,r), dot(r,r));
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<CH;++j){
        float4 l=float4(H[0][j]),r=float4(H[1][j]);
        gh += float3(dot(l,l), dot(l,r), dot(r,r));
    }
""" + _REDUCE + """
    device bfloat4* destx=(device bfloat4*)xp + row*(K/4)+t;
    device bfloat4* desth=(device bfloat4*)hp + row*(N/4)+t;
    #pragma clang loop unroll(full)
    for(int j=0;j<CX;++j){
        float4 a=float4(X[0][j]),b=float4(X[1][j]);
        destx[j*TG]=bfloat4(w.x*a+w.y*b);
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<CH;++j){
        float4 a=float4(H[0][j]),b=float4(H[1][j]);
        desth[j*TG]=bfloat4(u.x*a+u.y*b);
    }
"""


def _layout(height: int, width: int) -> tuple[int, int, int]:
    """Map 4 images onto a 3D grid. Its depth encodes the height of each four-token group."""
    if height <= 0 or width <= 0 or height * width % 4:
        raise ValueError("spatial gradients need whole four-token groups within each image")
    # Prefer 2x2. When one axis is odd, use 1x4 or 4x1 on the other axis.
    depth = 2 if height % 2 == width % 2 == 0 else 1 if width % 4 == 0 else 4
    across = width * depth // 4
    return across, height * width // (across * depth), depth


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="spatial_projection_operands",
        input_names=["x", "h"],
        output_names=["xp", "hp"],
        ensure_row_contiguous=True,
        source=_SOURCE,
    )


def operands(x: mx.array, h: mx.array, grid: tuple[int, int]) -> tuple[mx.array, mx.array]:
    """Return one pair of factors per spatial group without storing the first-level factors in device memory."""
    height, width = grid
    across, rows, depth = _layout(height, width)
    group = 256
    count = height * width
    if (
        x.dtype != mx.bfloat16 or h.dtype != x.dtype or x.ndim not in (3, 4, 5)
        or h.shape[:-1] != x.shape[:-1] or x.shape[0] != 4
        or x.shape[1:-1] not in ((count,), (1, count), grid, (1, height, width))
        or min(x.shape[-1], h.shape[-1]) <= 0
        or x.shape[-1] % (4 * group) or h.shape[-1] % (4 * group)
    ):
        raise ValueError("spatial gradients require four matching BF16 image grids with aligned feature widths")
    k, n = x.shape[-1], h.shape[-1]
    a, b = _kernel()(
        inputs=[x, h], template=[("K", k), ("N", n), ("TG", group)],
        grid=(across * group, rows, depth), threadgroup=(group, 1, 1),
        output_shapes=[(count, k), (count, n)], output_dtypes=[x.dtype, h.dtype],
    )
    return a, b
