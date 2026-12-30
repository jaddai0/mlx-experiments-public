"""Reduce query rows for an opt-in approximate backward pass through image self-attention.

The caller retains the original forward output and log normalizer, and every key and value.
Q is head-major, O and dO are sequence-major. Each SIMD group handles one 128-channel row.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx


@dataclass(frozen=True, slots=True)
class Reduction:
    """Geometry and method are part of the differentiated function's cache key."""

    grid: tuple[int, int]
    paired: bool

    def __post_init__(self):
        if (
            not isinstance(self.grid, tuple) or len(self.grid) != 2 or type(self.paired) is not bool
            or any(type(n) is not int or n <= 0 for n in self.grid)
            or self.grid[0] * self.grid[1] % 64
        ):
            raise ValueError("query reduction requires a positive 64-aligned image grid and a boolean policy")


_INDEX = """
    uint lane = thread_position_in_grid.x % 32;
    uint dst = thread_position_in_grid.x / 32;
    uint bh = dst / R;
    uint b = bh / H, h = bh % H, t = dst % R;
    uint sd = (b * R + t) * H + h;
"""
_GATHER = """
    uint id = ids[dst];
    uint src = bh * (2 * R) + id;
    uint row = (b * (2 * R) + id) * H + h;
    ((device float4*)pq)[dst * 32 + lane] = ((const device float4*)q)[src * 32 + lane];
    ((device float4*)po)[sd * 32 + lane] = ((const device float4*)o)[row * 32 + lane];
    ((device float4*)pg)[sd * 32 + lane] = ((const device float4*)g)[row * 32 + lane];
    if (!lane) pl[dst] = lse[src];
"""
_SCATTER = """
    uint src = bh * (2 * R) + ids[dst];
    ((device float4*)full)[src * 32 + lane] = ((const device float4*)dq)[dst * 32 + lane];
"""
_NEIGHBORS = """
    uint first = (t / S) * (2 * S) + t % S;
    uint src = bh * (2 * R) + first;
"""
_PAIR = """
    uint row = (b * (2 * R) + first) * H + h;
    float4 a = ((const device float4*)g)[row * 32 + lane], c = ((const device float4*)g)[(row + H * S) * 32 + lane];
    float x = simd_sum(dot(a, a)), y = simd_sum(dot(c, c)), xy = simd_sum(dot(a, c));
    bool second = x < y;
    uint jump = second ? uint(S) : 0u;

    // Project the two dO rows onto their dominant direction. Normalize the
    // discriminant before squaring so small incoming derivatives survive.
    float delta = abs(x - y), twice = 2.f * xy;
    float m = max(delta, abs(twice));
    float d = m > 0.f ? delta / m : 0.f, s = m > 0.f ? twice / m : 0.f;
    float ratio = m > 0.f ? s / (d + sqrt(d*d + s*s)) : 0.f;
    float A = second ? ratio : 1.f, B = second ? 1.f : ratio;
    float4 direction = A * a + B * c;
    float norm = simd_sum(dot(direction, direction));
    float u = norm > 0.f ? (A*x + B*xy) / norm : 0.f;
    float v = norm > 0.f ? (B*y + A*xy) / norm : 0.f;

    // Use the higher energy query. Keep the true sum for dV, even when
    // projection onto the dominant direction cancels one component.
    float4 query = ((const device float4*)q)[(src + jump) * 32 + lane];
    ((device float4*)pq)[dst * 32 + lane] = query;
    ((device float4*)po)[sd * 32 + lane] = ((const device float4*)o)[(row + H * jump) * 32 + lane];
    ((device float4*)pg)[sd * 32 + lane] = direction;
    ((device bfloat4*)dkq)[dst * 32 + lane] = bfloat4((u + v) * query);
    ((device bfloat4*)dvg)[sd * 32 + lane] = bfloat4(a + c);
    if (!lane) {
        pl[dst] = lse[src + jump];
        coeff[2 * dst] = u;
        coeff[2 * dst + 1] = v;
    }
"""
_LIFT = """
    float4 z = ((const device float4*)dq)[dst * 32 + lane];
    ((device float4*)full)[src * 32 + lane] = coeff[2 * dst] * z;
    ((device float4*)full)[(src + S) * 32 + lane] = coeff[2 * dst + 1] * z;
"""


@lru_cache(maxsize=4)
def _kernel(paired: bool, lift: bool):
    index = "coeff" if paired else "ids"
    if lift:
        inputs, outputs = [index, "dq"], ["full"]
        source = _LIFT if paired else _SCATTER
    else:
        inputs = ["q", "o", "lse", "g"] + ([] if paired else [index])
        outputs = ["pq", "po", "pl", "pg"] + ([index, "dkq", "dvg"] if paired else [])
        source = _PAIR if paired else _GATHER
    return mx.fast.metal_kernel(
        name=f"attention_query_{'pairs' if paired else 'energy'}_{'lift' if lift else 'pack'}",
        input_names=inputs,
        output_names=outputs,
        source=_INDEX + (_NEIGHBORS if paired else "") + source,
        ensure_row_contiguous=True,
    )


def _launch(b, h, r, stride):
    return dict(
        template=[("H", h), ("R", r), ("S", stride)],
        grid=(32 * b * h * r, 1, 1),
        threadgroup=(256, 1, 1),
    )


@dataclass(frozen=True, slots=True)
class _QueryRows:
    q: mx.array
    output: mx.array
    lse: mx.array
    grad: mx.array
    index: mx.array
    stride: int
    key_operand: mx.array | None = None
    value_operand: mx.array | None = None

    def expand(self, dq: mx.array) -> mx.array:
        """Scatter individual dQ rows or project the common dQ back to both original positions."""
        if dq.shape != self.q.shape or dq.dtype != mx.float32:
            raise ValueError("query gradient must match the packed FP32 queries")
        b, h, r, d = dq.shape
        paired = self.stride != 0
        (full,) = _kernel(paired, True)(
            inputs=[self.index, dq],
            output_shapes=[(b, h, 2 * r, d)],
            output_dtypes=[mx.float32],
            **({} if paired else {"init_value": 0}),
            **_launch(b, h, r, self.stride),
        )
        return full


def pack(q, output, lse, grad, grid: tuple[int, int], *, paired: bool) -> _QueryRows:
    """Keep half the rows per head. Pair horizontally, or vertically on odd widths."""
    if q.ndim != 4 or len(grid) != 2 or any(type(x) is not int or x <= 0 for x in grid):
        raise ValueError("expected head-major queries and a positive image grid")
    b, h, n, d = q.shape
    height, width = grid
    if (
        d != 128 or min(b, h) <= 0 or n != height * width or n % 64 or q.size >= 2**32
        or output.shape != (b, n, h, d) or grad.shape != output.shape or lse.shape != (b, h, n)
        or any(x.dtype != mx.float32 for x in (q, output, lse, grad))
    ):
        raise ValueError("expected aligned FP32 image attention with 128 channels")
    r = n // 2
    rows, seq = (b, h, r, d), (b, r, h, d)
    shapes = [rows, seq, (b, h, r), seq]
    args = [q, output, lse, grad]
    types = [mx.float32] * 4
    if paired:
        stride = width if width % 2 else 1
        pq, po, pl, pg, coeff, dkq, dvg = _kernel(True, False)(
            inputs=args,
            output_shapes=[*shapes, (b, h, r, 2), rows, seq],
            output_dtypes=[*types, mx.float32, mx.bfloat16, mx.bfloat16],
            **_launch(b, h, r, stride),
        )
        return _QueryRows(pq, po, pl, pg, coeff, stride, dkq, dvg)

    energy = mx.sum(grad * grad, axis=-1).transpose(0, 2, 1)
    ids = mx.sort(mx.argsort(energy, axis=-1)[:, :, -r:], axis=-1)
    pq, po, pl, pg = _kernel(False, False)(
        inputs=[*args, ids], output_shapes=shapes, output_dtypes=types, **_launch(b, h, r, 0)
    )
    return _QueryRows(pq, po, pl, pg, ids, 0)
