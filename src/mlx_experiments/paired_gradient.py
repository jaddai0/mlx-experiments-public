from __future__ import annotations

from functools import lru_cache
from math import prod

import mlx.core as mx

from . import frozen_gemm

# One threadgroup per pair. The launch shape encodes the stride so a change in
# image width does not need a new Metal pipeline. Never pair across images.
_PACK = """
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint stride = threadgroups_per_grid.x;
    const uint pair = threadgroup_position_in_grid.y*stride + threadgroup_position_in_grid.x;
    const uint first = pair + threadgroup_position_in_grid.y*stride;
    constexpr uint V = N/(4*TG);
    const device bfloat4* a = (const device bfloat4*)dy + first*(N/4) + t;
    device bfloat4* dst = (device bfloat4*)reduced + pair*(N/4) + t;
    bfloat4 x[V], y[V];
    threadgroup float3 buf[TG/32];
    float3 gram(0);
    #pragma clang loop unroll(full)
    for (uint j=0;j<V;j++) {
        x[j]=a[j*TG]; y[j]=a[j*TG+stride*(N/4)];
        float4 f=float4(x[j]), g=float4(y[j]);
        gram+=float3(dot(f,f),dot(g,g),dot(f,g));
    }
    gram=simd_sum(gram);
    if (!lane) buf[sg]=gram;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gram=simd_sum(lane<TG/32 ? buf[lane] : float3(0));

    // Dominant eigenvector of the row Gram matrix. Normalize before
    // squaring to retain gradients whose squares are close to underflow.
    const float delta=abs(gram.x-gram.y), cross2=2.f*gram.z;
    const float m=max(delta,abs(cross2));
    const float d=m>0.f ? delta/m : 0.f, c=m>0.f ? cross2/m : 0.f;
    const float ratio=m>0.f ? c/(d+sqrt(d*d+c*c)) : 0.f;
    const float2 scale=gram.x>=gram.y ? float2(1,ratio) : float2(ratio,1);
    if (!t) ((device float2*)coeff)[pair]=scale;
    #pragma clang loop unroll(full)
    for (uint j=0;j<V;j++) {
        float4 value=scale.x*float4(x[j])+scale.y*float4(y[j]);
        dst[j*TG]=bfloat4(value/(scale.x*scale.x+scale.y*scale.y));
    }
"""

_LIFT = """
    const uint col=thread_position_in_grid.x, stride=threadgroups_per_grid.y;
    const uint block=threadgroup_position_in_grid.z*stride;
    const uint pair=block+threadgroup_position_in_grid.y;
    const uint first=pair+block;
    const float2 scale=((const device float2*)coeff)[pair];
    const float4 v=((const device float4*)z)[pair*(K/4)+col];
    ((device float4*)result)[first*(K/4)+col]=scale.x*v;
    ((device float4*)result)[(first+stride)*(K/4)+col]=scale.y*v;
"""


@lru_cache(maxsize=1)
def _pack():
    return mx.fast.metal_kernel(
        name="paired_gradient_pack", input_names=["dy"], output_names=["reduced", "coeff"],
        source=_PACK, ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _lift():
    return mx.fast.metal_kernel(
        name="paired_gradient_lift", input_names=["coeff", "z"], output_names=["result"],
        source=_LIFT, ensure_row_contiguous=True,
    )


def stride(x: mx.array, grid: tuple[int, int]) -> int:
    height, width = grid
    if (
        x.ndim < 3 or not x.size or x.dtype != mx.bfloat16 or x.shape[-1] not in (2048, 8192)
        or type(height) is not int or type(width) is not int or height <= 0 or width <= 0
        or height * width % 2 or prod(x.shape[1:-1]) != height * width
        or x.size >= 2**32
    ):
        raise ValueError("paired gradients require BF16 image rows, an even grid area and 2048 or 8192 channels")
    return width if width % 2 else 1


def pack(x: mx.array, grid: tuple[int, int]) -> tuple[mx.array, mx.array, int]:
    step = stride(x, grid)
    n, group = x.shape[-1], 256
    pairs = x.size // n // 2
    reduced, coeff = _pack()(
        inputs=[x], template=[("N", n), ("TG", group)],
        grid=(group * step, pairs // step, 1), threadgroup=(group, 1, 1),
        output_shapes=[(pairs, n), (pairs, 2)], output_dtypes=[mx.bfloat16, mx.float32],
    )
    return reduced, coeff, step


def input_gradient(dy: mx.array, weight: mx.array, grid: tuple[int, int]) -> mx.array:
    if weight.shape != (8192, 2048) or weight.dtype != mx.bfloat16 or not dy.ndim or dy.shape[-1] != 8192:
        raise ValueError("paired input gradient requires an 8192 by 2048 BF16 weight")
    reduced, coeff, step = pack(dy, grid)
    z = frozen_gemm.nn(reduced, weight, fp32=True)
    k = weight.shape[1]
    result, = _lift()(
        inputs=[coeff, z], template=[("K", k)],
        grid=(k // 4, step, reduced.shape[0] // step), threadgroup=(256, 1, 1),
        output_shapes=[(*dy.shape[:-1], k)], output_dtypes=[mx.float32],
    )
    return result
