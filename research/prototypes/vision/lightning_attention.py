# Historical prototype. Performance estimates in comments are unverified.
"""
Lightning Attention Implementation for MLX

Linear O(n) attention mechanism used by MiniMax M2.1 and similar architectures.
Instead of O(n²) softmax attention, uses kernel feature maps to achieve O(n) complexity.

Key insight:
    Standard: softmax(QK^T/sqrt(d)) @ V        [O(n²)]
    Linear:   (φ(Q) @ (φ(K)^T @ V)) / norm     [O(n)]

Where φ is a feature map that approximates softmax's exponential behavior.

MiniMax M2.1 Pattern:
    - 7/8 layers use Lightning Attention (linear, O(n))
    - 1/8 layers use standard Softmax Attention (anchor points for quality)

References:
    - Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention
    - Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths
    - MiniMax M2.1 Technical Overview

Performance Characteristics:
    - 10-100x speedup for 100K+ context windows vs softmax attention
    - Memory: O(n) vs O(n²) for attention computation
    - Critical for enabling 204K+ token context windows
"""

import math
from typing import Optional, Literal, Tuple
from functools import partial

import mlx.core as mx
import mlx.nn as nn


# =============================================================================
# Feature Maps for Linear Attention
# =============================================================================

@mx.compile
def elu_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """ELU + 1 feature map for linear attention.

    This is the most common feature map, ensuring non-negative values like softmax.
    φ(x) = elu(x) + 1 = max(0, x) + min(0, exp(x) - 1) + 1

    Args:
        x: Input tensor of shape [..., d]
        eps: Small constant for numerical stability

    Returns:
        Transformed tensor with non-negative values
    """
    return mx.maximum(x, 0) + mx.minimum(mx.exp(x) - 1, 0) + 1 + eps


@mx.compile
def relu_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """ReLU feature map for linear attention.

    Simple but effective. May have dead neurons.
    φ(x) = relu(x) + eps

    Args:
        x: Input tensor
        eps: Small constant for numerical stability

    Returns:
        Transformed tensor
    """
    return mx.maximum(x, 0) + eps


@mx.compile
def softmax_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """Softmax kernel feature map.

    Approximates exp kernel: k(x, y) ≈ exp(x) @ exp(y)
    φ(x) = exp(x / sqrt(d))

    Args:
        x: Input tensor
        eps: Small constant for numerical stability

    Returns:
        Transformed tensor
    """
    scale = math.sqrt(x.shape[-1])
    return mx.exp(x / scale) + eps


def cos_sin_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """Cosine-sine random Fourier feature map.

    Better approximation to softmax but requires 2x dimension.
    φ(x) = [cos(Wx), sin(Wx)] / sqrt(m)

    For simplicity, we use deterministic features here.
    """
    d = x.shape[-1]
    scale = math.sqrt(d)
    return mx.concatenate([mx.cos(x / scale), mx.sin(x / scale)], axis=-1) + eps


# =============================================================================
# Core Linear Attention Computation
# =============================================================================

@mx.compile
def linear_attention_forward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> mx.array:
    """Core linear attention computation with O(n) complexity.

    Instead of:     softmax(QK^T/sqrt(d)) @ V    [O(n² * d)]
    We compute:     (φ(Q) @ (φ(K)^T @ V)) / Z    [O(n * d²)]

    This is efficient when d << n (typical for long sequences).

    Args:
        q: Query tensor [batch, heads, seq_len, dim]
        k: Key tensor [batch, heads, seq_len, dim]
        v: Value tensor [batch, heads, seq_len, v_dim]
        feature_map_fn: Which feature map to use ("elu", "relu", "softmax")
        eps: Numerical stability constant

    Returns:
        Output tensor [batch, heads, seq_len, v_dim]
    """
    # Apply feature map to queries and keys
    if feature_map_fn == "elu":
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)
    elif feature_map_fn == "relu":
        q_prime = relu_feature_map(q, eps)
        k_prime = relu_feature_map(k, eps)
    elif feature_map_fn == "softmax":
        q_prime = softmax_feature_map(q, eps)
        k_prime = softmax_feature_map(k, eps)
    else:
        # Default to ELU
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)

    # Compute K^T @ V first (the key insight for O(n) complexity)
    # k_prime: [batch, heads, seq, d]
    # v: [batch, heads, seq, v_dim]
    # kv: [batch, heads, d, v_dim]
    kv = mx.einsum('bhsd,bhsv->bhdv', k_prime, v)

    # Then Q @ (K^T @ V)
    # q_prime: [batch, heads, seq, d]
    # kv: [batch, heads, d, v_dim]
    # qkv: [batch, heads, seq, v_dim]
    qkv = mx.einsum('bhsd,bhdv->bhsv', q_prime, kv)

    # Compute normalizer: sum over keys for each query
    # z[b,h,s] = sum_t(q_prime[b,h,s,:] . k_prime[b,h,t,:])
    # Efficiently: z = q_prime @ sum(k_prime, dim=seq)
    k_sum = k_prime.sum(axis=2, keepdims=True)  # [batch, heads, 1, d]
    normalizer = mx.einsum('bhsd,bhrd->bhs', q_prime, k_sum)  # [batch, heads, seq]

    # Normalize output
    normalizer = mx.maximum(normalizer, eps)  # Prevent division by zero
    output = qkv / normalizer[..., None]

    return output


@mx.compile
def causal_linear_attention_forward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> mx.array:
    """Causal linear attention using cumulative sum.

    For autoregressive models, we need causal masking. With linear attention,
    this can be done efficiently using cumulative sums (RNN-style).

    Args:
        q: Query tensor [batch, heads, seq_len, dim]
        k: Key tensor [batch, heads, seq_len, dim]
        v: Value tensor [batch, heads, seq_len, v_dim]
        feature_map_fn: Which feature map to use
        eps: Numerical stability constant

    Returns:
        Output tensor [batch, heads, seq_len, v_dim]
    """
    # Apply feature map
    if feature_map_fn == "elu":
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)
    elif feature_map_fn == "relu":
        q_prime = relu_feature_map(q, eps)
        k_prime = relu_feature_map(k, eps)
    else:
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)

    # For causal, we compute cumulative KV and cumulative K
    # This gives us "all keys up to position t" for each query at position t

    # kv_t = sum_{i<=t} k_i^T @ v_i
    # We can compute this via cumsum over the sequence dimension

    # k_prime: [batch, heads, seq, d]
    # v: [batch, heads, seq, v_dim]
    # Outer product: kv_outer[b,h,s,d,v] = k_prime[b,h,s,d] * v[b,h,s,v]
    kv_outer = k_prime[..., :, None] * v[..., None, :]  # [B, H, S, D, V]
    kv_cumsum = mx.cumsum(kv_outer, axis=2)  # [B, H, S, D, V]

    # Similarly for normalizer
    k_cumsum = mx.cumsum(k_prime, axis=2)  # [B, H, S, D]

    # Compute output: q @ cumulative_kv
    # q_prime: [B, H, S, D]
    # kv_cumsum: [B, H, S, D, V]
    output = mx.einsum('bhsd,bhsdv->bhsv', q_prime, kv_cumsum)

    # Normalizer
    normalizer = mx.einsum('bhsd,bhsd->bhs', q_prime, k_cumsum)
    normalizer = mx.maximum(normalizer, eps)

    output = output / normalizer[..., None]

    return output


# =============================================================================
# Chunked Linear Attention (for very long sequences)
# =============================================================================

def chunked_linear_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    chunk_size: int = 2048,
    causal: bool = True,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> mx.array:
    """Chunked linear attention for streaming/very long sequences.

    Processes sequence in chunks, maintaining state between chunks.
    Useful for memory efficiency on extremely long sequences (100K+).

    Args:
        q, k, v: Input tensors [batch, heads, seq_len, dim]
        chunk_size: Size of each chunk
        causal: Whether to apply causal masking
        feature_map_fn: Feature map to use
        eps: Numerical stability

    Returns:
        Output tensor [batch, heads, seq_len, v_dim]
    """
    batch, heads, seq_len, dim = q.shape
    v_dim = v.shape[-1]

    # Feature map
    if feature_map_fn == "elu":
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)
    else:
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)

    outputs = []

    # Running state for causal attention
    # kv_state: [batch, heads, dim, v_dim] - accumulated K^T @ V
    # k_state: [batch, heads, dim] - accumulated sum of K
    kv_state = mx.zeros((batch, heads, dim, v_dim))
    k_state = mx.zeros((batch, heads, dim))

    for i in range(0, seq_len, chunk_size):
        end_idx = min(i + chunk_size, seq_len)

        q_chunk = q_prime[:, :, i:end_idx]
        k_chunk = k_prime[:, :, i:end_idx]
        v_chunk = v[:, :, i:end_idx]

        if causal:
            # Within-chunk causal attention
            chunk_len = q_chunk.shape[2]
            kv_outer = k_chunk[..., :, None] * v_chunk[..., None, :]
            kv_chunk_cumsum = mx.cumsum(kv_outer, axis=2)
            k_chunk_cumsum = mx.cumsum(k_chunk, axis=2)

            # Add previous state
            kv_with_state = kv_chunk_cumsum + kv_state[..., None, :, :]
            k_with_state = k_chunk_cumsum + k_state[..., None, :]

            # Compute output
            chunk_out = mx.einsum('bhsd,bhsdv->bhsv', q_chunk, kv_with_state)
            normalizer = mx.einsum('bhsd,bhsd->bhs', q_chunk, k_with_state)
            normalizer = mx.maximum(normalizer, eps)
            chunk_out = chunk_out / normalizer[..., None]

            # Update state with this chunk's contribution
            kv_state = kv_state + mx.einsum('bhsd,bhsv->bhdv', k_chunk, v_chunk)
            k_state = k_state + k_chunk.sum(axis=2)
        else:
            # Non-causal: standard linear attention per chunk
            kv = mx.einsum('bhsd,bhsv->bhdv', k_chunk, v_chunk)
            chunk_out = mx.einsum('bhsd,bhdv->bhsv', q_chunk, kv)
            normalizer = mx.einsum('bhsd,bhsd->bhs', q_chunk, k_chunk.sum(axis=2, keepdims=True))
            normalizer = mx.maximum(normalizer, eps)
            chunk_out = chunk_out / normalizer[..., None]

        outputs.append(chunk_out)

    return mx.concatenate(outputs, axis=2)


# =============================================================================
# Multi-Head Linear Attention Module
# =============================================================================

class MultiHeadLinearAttention(nn.Module):
    """Multi-head linear attention module (Lightning Attention style).

    Drop-in replacement for standard multi-head attention with O(n) complexity.

    Args:
        dims: Model dimensions
        num_heads: Number of attention heads
        query_input_dims: Input dims for queries (default: dims)
        key_input_dims: Input dims for keys (default: dims)
        value_input_dims: Input dims for values (default: key_input_dims)
        value_dims: Dims for values after projection (default: dims)
        value_output_dims: Output projection dims (default: dims)
        bias: Whether to use bias in projections
        feature_map: Feature map type ("elu", "relu", "softmax")
        causal: Whether to use causal attention
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        query_input_dims: Optional[int] = None,
        key_input_dims: Optional[int] = None,
        value_input_dims: Optional[int] = None,
        value_dims: Optional[int] = None,
        value_output_dims: Optional[int] = None,
        bias: bool = False,
        feature_map: str = "elu",
        causal: bool = True,
    ):
        super().__init__()

        if (dims % num_heads) != 0:
            raise ValueError(
                f"dims ({dims}) must be divisible by num_heads ({num_heads})"
            )

        query_input_dims = query_input_dims or dims
        key_input_dims = key_input_dims or dims
        value_input_dims = value_input_dims or key_input_dims
        value_dims = value_dims or dims
        value_output_dims = value_output_dims or dims

        self.num_heads = num_heads
        self.dims = dims
        self.feature_map = feature_map
        self.causal = causal

        self.query_proj = nn.Linear(query_input_dims, dims, bias=bias)
        self.key_proj = nn.Linear(key_input_dims, dims, bias=bias)
        self.value_proj = nn.Linear(value_input_dims, value_dims, bias=bias)
        self.out_proj = nn.Linear(value_dims, value_output_dims, bias=bias)

    def __call__(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        mask: Optional[mx.array] = None,  # Ignored for linear attention
    ) -> mx.array:
        """Forward pass.

        Args:
            queries: [batch, q_seq, dims]
            keys: [batch, k_seq, dims]
            values: [batch, v_seq, dims]
            mask: Ignored (causal masking built into the computation)

        Returns:
            Output tensor [batch, q_seq, output_dims]
        """
        # Project
        queries = self.query_proj(queries)
        keys = self.key_proj(keys)
        values = self.value_proj(values)

        # Reshape for multi-head: [batch, seq, dims] -> [batch, heads, seq, head_dim]
        num_heads = self.num_heads
        queries = mx.unflatten(queries, -1, (num_heads, -1)).transpose(0, 2, 1, 3)
        keys = mx.unflatten(keys, -1, (num_heads, -1)).transpose(0, 2, 1, 3)
        values = mx.unflatten(values, -1, (num_heads, -1)).transpose(0, 2, 1, 3)

        # Linear attention
        if self.causal:
            output = causal_linear_attention_forward(
                queries, keys, values,
                feature_map_fn=self.feature_map,
            )
        else:
            output = linear_attention_forward(
                queries, keys, values,
                feature_map_fn=self.feature_map,
            )

        # Reshape back: [batch, heads, seq, head_dim] -> [batch, seq, dims]
        output = output.transpose(0, 2, 1, 3).flatten(-2, -1)

        return self.out_proj(output)


# =============================================================================
# Hybrid Attention (MiniMax M2.1 Pattern: 7 Lightning + 1 Softmax)
# =============================================================================

class HybridAttention(nn.Module):
    """Hybrid attention using both Lightning (linear) and Softmax attention.

    MiniMax M2.1 uses 7/8 Lightning Attention layers and 1/8 Softmax layers.
    The softmax layers act as "anchor points" maintaining attention quality.

    This module can be configured for the ratio of linear vs softmax attention
    based on the layer index.

    Args:
        dims: Model dimensions
        num_heads: Number of attention heads
        use_linear: Whether this layer uses linear attention (True) or softmax (False)
        bias: Whether to use bias in projections
        feature_map: Feature map for linear attention
        causal: Whether to use causal masking
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        use_linear: bool = True,
        bias: bool = False,
        feature_map: str = "elu",
        causal: bool = True,
    ):
        super().__init__()

        if (dims % num_heads) != 0:
            raise ValueError(
                f"dims ({dims}) must be divisible by num_heads ({num_heads})"
            )

        self.num_heads = num_heads
        self.dims = dims
        self.use_linear = use_linear
        self.causal = causal
        self.feature_map = feature_map

        self.query_proj = nn.Linear(dims, dims, bias=bias)
        self.key_proj = nn.Linear(dims, dims, bias=bias)
        self.value_proj = nn.Linear(dims, dims, bias=bias)
        self.out_proj = nn.Linear(dims, dims, bias=bias)

    def __call__(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        """Forward pass with automatic selection of attention type."""
        # Project
        queries = self.query_proj(queries)
        keys = self.key_proj(keys)
        values = self.value_proj(values)

        # Reshape for multi-head
        num_heads = self.num_heads
        queries = mx.unflatten(queries, -1, (num_heads, -1)).transpose(0, 2, 1, 3)
        keys = mx.unflatten(keys, -1, (num_heads, -1)).transpose(0, 2, 1, 3)
        values = mx.unflatten(values, -1, (num_heads, -1)).transpose(0, 2, 1, 3)

        if self.use_linear:
            # Lightning Attention (O(n))
            if self.causal:
                output = causal_linear_attention_forward(
                    queries, keys, values,
                    feature_map_fn=self.feature_map,
                )
            else:
                output = linear_attention_forward(
                    queries, keys, values,
                    feature_map_fn=self.feature_map,
                )
        else:
            # Standard Softmax Attention (O(n²))
            scale = math.sqrt(1 / queries.shape[-1])
            output = mx.fast.scaled_dot_product_attention(
                queries, keys, values,
                scale=scale,
                mask=mask,
            )

        # Reshape back
        output = output.transpose(0, 2, 1, 3).flatten(-2, -1)

        return self.out_proj(output)


def create_hybrid_attention_pattern(
    num_layers: int,
    linear_ratio: float = 7/8,
) -> list[bool]:
    """Create attention pattern for hybrid model (MiniMax M2.1 style).

    Args:
        num_layers: Total number of layers
        linear_ratio: Ratio of layers using linear attention (default: 7/8)

    Returns:
        List of booleans indicating whether each layer uses linear attention
    """
    pattern = []
    softmax_interval = int(1 / (1 - linear_ratio)) if linear_ratio < 1 else num_layers + 1

    for i in range(num_layers):
        # Place softmax attention layers at regular intervals
        use_linear = (i + 1) % softmax_interval != 0
        pattern.append(use_linear)

    return pattern


# =============================================================================
# Transformer Layer with Lightning Attention
# =============================================================================

class LightningTransformerLayer(nn.Module):
    """Transformer layer using Lightning Attention.

    Drop-in replacement for standard TransformerEncoderLayer/DecoderLayer
    with O(n) attention complexity.

    Args:
        dims: Model dimensions
        num_heads: Number of attention heads
        mlp_dims: MLP hidden dimensions (default: 4 * dims)
        dropout: Dropout rate
        use_linear: Whether to use linear attention (default: True)
        feature_map: Feature map for linear attention
        norm_first: Pre-norm vs post-norm
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        mlp_dims: Optional[int] = None,
        dropout: float = 0.0,
        use_linear: bool = True,
        feature_map: str = "elu",
        norm_first: bool = True,
    ):
        super().__init__()

        mlp_dims = mlp_dims or dims * 4

        self.attention = HybridAttention(
            dims=dims,
            num_heads=num_heads,
            use_linear=use_linear,
            feature_map=feature_map,
        )

        self.ln1 = nn.LayerNorm(dims)
        self.ln2 = nn.LayerNorm(dims)
        self.linear1 = nn.Linear(dims, mlp_dims)
        self.linear2 = nn.Linear(mlp_dims, dims)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm_first = norm_first

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        if self.norm_first:
            y = self.ln1(x)
            y = self.attention(y, y, y, mask)
            y = self.dropout1(y)
            x = x + y

            y = self.ln2(x)
            y = self.linear1(y)
            y = nn.silu(y)  # SwiGLU-style activation
            y = self.dropout2(y)
            y = self.linear2(y)
            x = x + y
        else:
            y = self.attention(x, x, x, mask)
            y = self.dropout1(y)
            x = self.ln1(x + y)

            y = self.linear1(x)
            y = nn.silu(y)
            y = self.dropout2(y)
            y = self.linear2(y)
            x = self.ln2(x + y)

        return x


class LightningTransformerEncoder(nn.Module):
    """Transformer encoder with Lightning Attention.

    Uses hybrid attention pattern (7 Lightning + 1 Softmax by default).

    Args:
        num_layers: Number of encoder layers
        dims: Model dimensions
        num_heads: Number of attention heads
        mlp_dims: MLP hidden dimensions
        dropout: Dropout rate
        linear_ratio: Ratio of layers using linear attention
        feature_map: Feature map for linear attention
        norm_first: Pre-norm vs post-norm
    """

    def __init__(
        self,
        num_layers: int,
        dims: int,
        num_heads: int,
        mlp_dims: Optional[int] = None,
        dropout: float = 0.0,
        linear_ratio: float = 7/8,
        feature_map: str = "elu",
        norm_first: bool = True,
    ):
        super().__init__()

        # Create attention pattern
        attention_pattern = create_hybrid_attention_pattern(num_layers, linear_ratio)

        self.layers = [
            LightningTransformerLayer(
                dims=dims,
                num_heads=num_heads,
                mlp_dims=mlp_dims,
                dropout=dropout,
                use_linear=use_linear,
                feature_map=feature_map,
                norm_first=norm_first,
            )
            for use_linear in attention_pattern
        ]
        self.ln = nn.LayerNorm(dims)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        for layer in self.layers:
            x = layer(x, mask)
        return self.ln(x)


# =============================================================================
# Utility Functions
# =============================================================================

def attention_memory_comparison(seq_len: int, dims: int, num_heads: int) -> dict:
    """Compare memory requirements: linear vs softmax attention.

    Args:
        seq_len: Sequence length
        dims: Model dimensions
        num_heads: Number of heads

    Returns:
        Dictionary with memory estimates
    """
    head_dim = dims // num_heads
    bytes_per_float = 4  # FP32

    # Softmax attention: stores full attention matrix
    softmax_attention_matrix = seq_len * seq_len * num_heads * bytes_per_float

    # Linear attention: stores KV state
    linear_kv_state = head_dim * head_dim * num_heads * bytes_per_float

    return {
        "sequence_length": seq_len,
        "softmax_attention_bytes": softmax_attention_matrix,
        "softmax_attention_mb": softmax_attention_matrix / (1024 * 1024),
        "linear_attention_bytes": linear_kv_state,
        "linear_attention_mb": linear_kv_state / (1024 * 1024),
        "memory_ratio": softmax_attention_matrix / linear_kv_state,
        "linear_is_better_when_seq_gt": head_dim,  # Crossover point
    }


if __name__ == "__main__":
    # Quick test
    print("Testing Lightning Attention...")

    batch_size = 2
    seq_len = 1024
    dims = 512
    num_heads = 8

    # Create random inputs
    x = mx.random.normal((batch_size, seq_len, dims))

    # Test MultiHeadLinearAttention
    linear_attn = MultiHeadLinearAttention(dims, num_heads)
    out = linear_attn(x, x, x)
    print(f"MultiHeadLinearAttention output shape: {out.shape}")

    # Test HybridAttention
    hybrid_linear = HybridAttention(dims, num_heads, use_linear=True)
    hybrid_softmax = HybridAttention(dims, num_heads, use_linear=False)

    out_linear = hybrid_linear(x, x, x)
    out_softmax = hybrid_softmax(x, x, x)
    print(f"HybridAttention (linear) output shape: {out_linear.shape}")
    print(f"HybridAttention (softmax) output shape: {out_softmax.shape}")

    # Test LightningTransformerEncoder
    encoder = LightningTransformerEncoder(
        num_layers=8,
        dims=dims,
        num_heads=num_heads,
        linear_ratio=7/8,
    )
    out = encoder(x)
    print(f"LightningTransformerEncoder output shape: {out.shape}")

    # Memory comparison
    print("\nMemory comparison at different sequence lengths:")
    for seq in [1024, 4096, 16384, 65536, 204800]:
        mem = attention_memory_comparison(seq, dims, num_heads)
        print(f"  seq={seq:>6}: softmax={mem['softmax_attention_mb']:>8.1f}MB, "
              f"linear={mem['linear_attention_mb']:>6.2f}MB, "
              f"ratio={mem['memory_ratio']:>6.0f}x")

    print("\nLightning Attention implementation complete!")
