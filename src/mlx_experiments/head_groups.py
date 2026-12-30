"""Schedule independent attention heads in groups and return sequence-major output."""

import mlx.core as mx


def attention_output(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    group_size: int,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Compute dense attention for (batch, heads, tokens, width) inputs.

    Keep complete groups of queries that share a KV head. Flatten each result before
    joining so the following projection reads (batch, query tokens, channels).
    Use native dispatch for masks, including those with a separate mask per head.
    """
    if group_size < 0:
        raise ValueError("group_size must be non-negative")
    batch, heads, tokens, _ = q.shape
    kv_heads = k.shape[1]

    def flatten(y):
        return y.transpose(0, 2, 1, 3).reshape(batch, tokens, -1)

    if (
        mask is not None
        or not 0 < group_size < heads
        or heads % group_size
        or not kv_heads
        or heads % kv_heads
        or v.shape[1] != kv_heads
        or group_size % (heads // kv_heads)
    ):
        return flatten(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask))

    ratio = heads // kv_heads
    parts = []
    for start in range(0, heads, group_size):
        stop = start + group_size
        kv = slice(start // ratio, stop // ratio)
        # MLX 0.32.5 Metal can return nonfinite gradients on cropped head
        # views even when the forward matches full attention.
        y = mx.fast.scaled_dot_product_attention(
            mx.contiguous(q[:, start:stop]), mx.contiguous(k[:, kv]), mx.contiguous(v[:, kv]), scale=scale
        )
        parts.append(flatten(y))
    return mx.concatenate(parts, axis=-1)
