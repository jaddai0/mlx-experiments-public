from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache, wraps

import mlx.core as mx
from mlx import nn

from . import mixed_backward

_ORDERED = ContextVar("mflux_ordered_embedding", default=False)


def with_ordered_gradients(fn):
    """Use a fixed sum for repeated tokens while tracing this loss, including eager fallback."""
    @wraps(fn)
    def run(*args, **kwargs):
        token = _ORDERED.set(True)
        try:
            return fn(*args, **kwargs)
        finally:
            _ORDERED.reset(token)

    return run


def lookup(layer: nn.Embedding, ids: mx.array) -> mx.array:
    # Preserve overrides and the ordinary embedding path outside a verified training graph.
    if (
        (mixed_backward.use_m3_principal() or (_ORDERED.get() and mixed_backward.m3_tiles_available()))
        and type(layer) is nn.Embedding and layer.weight.shape in ((32128, 32), (32128, 1024))
        and layer.weight.dtype == mx.float32 and ids.dtype == mx.int32 and 0 < ids.size <= 8192
    ):
        return _lookup()(layer.weight, ids)
    return layer(ids)


@lru_cache(maxsize=1)
def _lookup():
    @mx.custom_function
    def embed(weight, ids):
        return weight[ids]

    @embed.vjp
    def backward(primals, cotangents, outputs):
        weight, ids = primals
        grad = cotangents[0] if isinstance(cotangents, (tuple, list)) else cotangents
        mixed_backward.record("ordered_embed")
        return _reduce(ids, grad, weight.shape), mx.zeros_like(ids)

    return embed


def _reduce(ids, grad, shape):
    vocab, d = shape
    count = ids.size
    tokens = ids.reshape(-1)
    tokens = mx.where(tokens < 0, tokens + vocab, tokens)
    # A unique key per occurrence fixes the order even on an unstable sort.
    order = mx.argsort(tokens * count + mx.arange(count, dtype=mx.int32))
    return _kernel()(
        inputs=[tokens, order, grad.astype(mx.float32), mx.array([count], dtype=mx.int32)],
        template=[("V", vocab), ("D", d), ("P", 8)],
        grid=(count * (d // 4), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[shape], output_dtypes=[mx.float32], init_value=0,
    )[0]


@lru_cache(maxsize=1)
def _kernel():
    # Only the first occurrence writes the row. Absent tokens retain the zero initialization.
    return mx.fast.metal_kernel(
        name="ordered_embedding_gradient",
        input_names=["tokens", "order", "grad", "size"],
        output_names=["dw"],
        ensure_row_contiguous=True,
        source="""
            uint first = thread_position_in_grid.x / (D/4);
            uint col = thread_position_in_grid.x % (D/4);
            int token = tokens[order[first]];
            if (token < 0 || token >= V || (first && tokens[order[first-1]] == token)) return;
            uint end = uint(size[0]);
            const device float4* src = (const device float4*)grad;
            device float4* out = (device float4*)dw;
            float4 sums[P] = {};
            for (uint j=first; j<end; j+=P) {
                if (tokens[order[j]] != token) break;
                #pragma clang loop unroll(full)
                for (uint p=0; p<P; ++p) {
                    if (j+p<end && (p==0 || tokens[order[j+p]]==token))
                        sums[p] += src[order[j+p]*(D/4)+col];
                }
            }
            #pragma clang loop unroll(full)
            for (uint stride=P/2; stride>0; stride/=2)
                for (uint p=0; p<stride; ++p) sums[p] += sums[p+stride];
            out[token*(D/4)+col] = sums[0];
        """,
    )
