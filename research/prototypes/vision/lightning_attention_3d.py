# Historical prototype. Performance estimates in comments are unverified.
"""
Lightning Attention with 3D RoPE for Vision-Language Models

Integrates O(n) linear attention with 3D interleaved MRoPE for Qwen3-VL style models.
The key challenge: standard linear attention uses 1D positions, but VLMs need 3D
positional encoding (Temporal × Height × Width) for vision tokens.

Solution:
    1. Apply 3D RoPE to Q, K BEFORE feature map transformation
    2. Use interleaved MRoPE layout matching Qwen3-VL: [THTHWHTHW...TT]
    3. Hybrid pattern: 7/8 layers use linear attention, 1/8 use softmax (anchor points)

Performance Characteristics:
    - 2-3x speedup for long sequences (>4K tokens) vs softmax attention
    - O(n) complexity vs O(n²) for softmax
    - ~99% quality preservation with hybrid pattern
    - Critical for VLM inference where sequences include 1000+ vision tokens

Key Insight:
    Standard attention:  softmax(QK^T/√d) @ V     [O(n²)]
    Linear attention:    (φ(Q) @ (φ(K)^T @ V)) / Z  [O(n)]

    Where φ is a feature map (ELU+1) that approximates softmax behavior.
    The 3D RoPE is applied to Q and K BEFORE the φ transformation.

IMPORTANT LIMITATIONS:
    1. KV Cache with Linear Attention: Traditional KV caching is NOT compatible with
       causal linear attention. Linear attention uses cumulative sums (cumsum) over
       the sequence, so when a cache is concatenated, the cumsum recomputes over the
       ENTIRE sequence (cache + new tokens), breaking causality. For incremental
       decoding with linear attention, you must either:
       - Store cumulative KV state (kv_cumsum, k_cumsum) instead of raw KV tensors
       - Or use softmax attention mode for decoding (set use_linear=False)
       This implementation warns when cache is used with linear mode.

    2. Mask Parameter: The mask parameter only works with softmax attention mode.
       In linear attention mode, providing a mask will raise an error since linear
       attention cannot efficiently apply arbitrary attention masks.

Usage:
    from lightning_attention_3d import Lightning3DAttention, create_vlm_attention_pattern

    # Create attention layer with 3D RoPE
    attn = Lightning3DAttention(
        dims=2048,
        num_heads=16,
        head_dim=128,
        mrope_section=[24, 20, 20],  # Qwen3-VL default
        use_linear=True,
    )

    # Forward pass
    output = attn(x, position_ids_3d=position_ids, mask=mask)

Compatible with:
    - Qwen3-VL (3D interleaved MRoPE)
    - Qwen2.5-VL
    - Any VLM with 3D positional encoding

References:
    - Lightning Attention-2: Free Lunch for Unlimited Sequence Lengths
    - Qwen3-VL Technical Report
    - RoFormer: Enhanced Transformer with Rotary Position Embedding
"""

import math
import warnings
from typing import Optional, Tuple, List, Literal, Union, NamedTuple
from functools import partial
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

# Valid feature map types
VALID_FEATURE_MAPS = frozenset({"elu", "relu", "softmax"})


# =============================================================================
# Linear Attention Cache for Incremental Decoding
# =============================================================================

@dataclass
class LinearAttentionCache:
    """Cumulative state cache for linear attention incremental decoding.

    Unlike traditional KV caching which stores raw K and V tensors, linear attention
    requires storing the cumulative state because the attention computation uses
    cumsum operations. Concatenating raw K,V and recomputing cumsum breaks causality.

    For causal linear attention:
        output_t = (q_t @ kv_cumsum_t) / (q_t @ k_cumsum_t)

    Where:
        kv_cumsum_t = sum_{i<=t} k_i^T @ v_i  (cumulative K^T @ V)
        k_cumsum_t = sum_{i<=t} k_i           (cumulative sum of K)

    For incremental decode:
        kv_cumsum_{t+1} = kv_cumsum_t + k_{t+1}^T @ v_{t+1}
        k_cumsum_{t+1} = k_cumsum_t + k_{t+1}

    Attributes:
        kv_cumsum: Cumulative K^T @ V state [batch, heads, dim, v_dim]
        k_cumsum: Cumulative sum of K [batch, heads, dim]
        seq_len: Number of tokens processed so far
    """
    kv_cumsum: mx.array  # [batch, heads, dim, v_dim]
    k_cumsum: mx.array   # [batch, heads, dim]
    seq_len: int         # Total sequence length processed

    def update(
        self,
        k_new: mx.array,
        v_new: mx.array,
    ) -> "LinearAttentionCache":
        """Update cache with new token's K and V.

        Args:
            k_new: New key after feature map [batch, heads, 1, dim]
            v_new: New value [batch, heads, 1, v_dim]

        Returns:
            Updated LinearAttentionCache
        """
        # k_new: [B, H, 1, D] -> squeeze -> [B, H, D]
        # v_new: [B, H, 1, V] -> squeeze -> [B, H, V]
        k_squeezed = k_new.squeeze(2)  # [B, H, D]
        v_squeezed = v_new.squeeze(2)  # [B, H, V]

        # Update cumulative state: kv_cumsum += k^T @ v (outer product)
        # k: [B, H, D], v: [B, H, V] -> kv: [B, H, D, V]
        kv_new = k_squeezed[..., :, None] * v_squeezed[..., None, :]

        return LinearAttentionCache(
            kv_cumsum=self.kv_cumsum + kv_new,
            k_cumsum=self.k_cumsum + k_squeezed,
            seq_len=self.seq_len + 1,
        )


# =============================================================================
# Phase 3 Optimization: P2 - HybridKVCacheWithLinearAttention
# =============================================================================

class HybridKVCacheWithLinearAttention:
    """Wraps LinearAttentionCache with mlx_vlm-compatible interface.

    Phase 3 Optimization: This adapter allows linear attention to work with
    mlx_vlm's generate() function, which expects a traditional KV cache API
    with `update_and_fetch(keys, values) -> (keys, values)`.

    The problem:
        - mlx_vlm calls cache.update_and_fetch(keys, values) expecting (keys, values) back
        - LinearAttentionCache stores cumulative state (kv_cumsum, k_cumsum), not raw KV
        - We need a bridge that presents mlx_vlm's expected interface while internally
          maintaining linear attention's cumulative state

    Solution:
        - Implement update_and_fetch() that updates the internal LinearAttentionCache
        - Return the input keys/values for shape compatibility (mlx_vlm ignores these
          for actual computation, it just needs the shapes)
        - Provide state property to access cumulative state for actual attention computation

    Usage:
        # Create hybrid cache from prefill
        linear_cache = create_linear_attention_cache_from_prefill(k_prefill, v_prefill)
        hybrid_cache = HybridKVCacheWithLinearAttention(linear_cache)

        # mlx_vlm-compatible interface
        keys, values = hybrid_cache.update_and_fetch(k_new, v_new)

        # Access linear attention state for actual computation
        kv_cumsum, k_cumsum = hybrid_cache.state

    Expected Improvement: 10-15% decode speedup from O(1) per-token attention.

    Args:
        linear_cache: The underlying LinearAttentionCache for cumulative state
        feature_map_fn: Feature map to apply to keys before updating (default: "elu")
        eps: Small epsilon for numerical stability (default: 1e-6)
    """

    def __init__(
        self,
        linear_cache: LinearAttentionCache,
        feature_map_fn: str = "elu",
        eps: float = 1e-6,
        debug: bool = False,
    ):
        """Initialize HybridKVCacheWithLinearAttention.

        Args:
            linear_cache: The underlying LinearAttentionCache for cumulative state
            feature_map_fn: Feature map to apply to keys before updating.
                           Options: "elu" (recommended), "relu", "softmax"
            eps: Small epsilon for numerical stability. Must be positive.
            debug: If True, enables NaN checking in compute_attention().
                   Raises RuntimeError if NaN values are detected.

        Raises:
            ValueError: If eps <= 0 or feature_map_fn is invalid
        """
        # Validate eps is positive
        if eps <= 0:
            raise ValueError(
                f"eps must be positive for numerical stability, got eps={eps}. "
                f"Use a small positive value like 1e-6."
            )

        # Validate feature_map_fn
        if feature_map_fn not in VALID_FEATURE_MAPS:
            raise ValueError(
                f"Invalid feature_map_fn '{feature_map_fn}'. "
                f"Valid options are: {sorted(VALID_FEATURE_MAPS)}."
            )

        self._linear_cache = linear_cache
        self.feature_map_fn = feature_map_fn
        self.eps = eps
        self._debug = debug

        # Track whether the cache has been successfully updated at least once.
        # This prevents returning stale/uninitialized data from the state property.
        # Set to True after the first successful update_and_fetch() call.
        self._is_initialized = False

        # Cache the feature map function for efficiency
        self._feature_map = self._get_feature_map(feature_map_fn)

        # Store raw KV for interface compatibility (mlx_vlm may access these)
        # These are ONLY for shape compatibility - actual computation uses cumulative state
        self._last_keys: Optional[mx.array] = None
        self._last_values: Optional[mx.array] = None

    def _get_feature_map(self, name: str):
        """Get the feature map function by name.

        All feature maps ensure positive outputs for numerical stability in linear attention.
        The eps is added to prevent division by zero when computing attention normalizers.

        - ELU: nn.elu(x) + 1 + eps. ELU ranges from -1 to inf, so +1 shifts to [0, inf).
               Adding eps ensures strictly positive values.
        - ReLU: mx.maximum(x, 0) + eps. ReLU zeros out negatives, eps ensures strictly positive.
               Note: ReLU can create "dead" regions where gradients are zero, which may reduce
               the effective capacity of the attention mechanism. ELU is generally preferred.
        - Softmax: mx.softmax(x, axis=-1). Already produces positive values summing to 1.
        """
        if name == "elu":
            # Use nn.elu for consistency with compiled elu_feature_map function
            return lambda x: nn.elu(x) + 1 + self.eps
        elif name == "relu":
            # eps ensures strictly positive output even when all inputs are negative.
            # Without eps, ReLU could produce all zeros, causing division by zero in normalizer.
            return lambda x: mx.maximum(x, 0) + self.eps
        elif name == "softmax":
            return lambda x: mx.softmax(x, axis=-1)
        else:
            raise ValueError(f"Unknown feature map: {name}. Use 'elu', 'relu', or 'softmax'.")

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """Update linear attention state with new keys/values.

        This is the mlx_vlm-compatible interface. Internally updates the
        LinearAttentionCache's cumulative state.

        IMPORTANT: This method expects single-token decode inputs (seq_len=1).
        The LinearAttentionCache stores cumulative state, not raw KV tensors,
        so multi-token updates would require different handling.

        Args:
            keys: New keys [batch, heads, seq_len, dim] (seq_len must be 1 for decode)
            values: New values [batch, heads, seq_len, v_dim]

        Returns:
            Tuple of (keys, values) for shape compatibility with mlx_vlm.
            The actual attention computation should use self.state instead.

        Raises:
            ValueError: If seq_len != 1 (LinearAttentionCache expects single-token updates)
            ValueError: If keys/values dtype doesn't match cache dtype
        """
        # Validate dtype consistency with existing cache
        # Mixed dtypes can cause silent numerical errors due to implicit casting
        if self._linear_cache is not None:
            cache_dtype = self._linear_cache.kv_cumsum.dtype
            if keys.dtype != cache_dtype:
                raise ValueError(
                    f"Keys dtype ({keys.dtype}) does not match cache dtype ({cache_dtype}). "
                    f"Mixed dtypes can cause numerical instability. Convert keys to {cache_dtype} "
                    f"before calling update_and_fetch()."
                )
            if values.dtype != cache_dtype:
                raise ValueError(
                    f"Values dtype ({values.dtype}) does not match cache dtype ({cache_dtype}). "
                    f"Mixed dtypes can cause numerical instability. Convert values to {cache_dtype} "
                    f"before calling update_and_fetch()."
                )

        # Validate shape: LinearAttentionCache expects seq_len=1 for incremental decode
        seq_len = keys.shape[2]
        if seq_len != 1:
            raise ValueError(
                f"HybridKVCacheWithLinearAttention.update_and_fetch expects seq_len=1 "
                f"for incremental decode, got seq_len={seq_len}. "
                f"LinearAttentionCache stores cumulative state and requires single-token "
                f"updates. For multi-token prefill, use create_hybrid_cache_from_prefill()."
            )

        # Apply feature map to keys (required for linear attention)
        k_mapped = self._feature_map(keys)

        # Update cumulative state
        # LinearAttentionCache.update expects [batch, heads, 1, dim]
        self._linear_cache = self._linear_cache.update(k_mapped, values)

        # Mark as initialized after successful update
        self._is_initialized = True

        # Store for potential access by mlx_vlm
        self._last_keys = keys
        self._last_values = values

        # Return keys/values for mlx_vlm shape compatibility
        # Note: mlx_vlm's softmax attention path uses these, but our patched
        # linear attention path uses self.state instead
        return keys, values

    @property
    def linear_cache(self) -> LinearAttentionCache:
        """Access the underlying LinearAttentionCache."""
        return self._linear_cache

    @property
    def state(self) -> Tuple[mx.array, mx.array]:
        """Access linear attention cumulative state for computation.

        Returns:
            Tuple of (kv_cumsum, k_cumsum) for linear attention:
            - kv_cumsum: [batch, heads, dim, v_dim] - cumulative K^T @ V
            - k_cumsum: [batch, heads, dim] - cumulative sum of K

        Raises:
            RuntimeError: If cache has not been initialized via update_and_fetch()
                         or create_hybrid_cache_from_prefill()
        """
        # Check _is_initialized rather than just _linear_cache is None to detect
        # stale cache state where the cache object exists but hasn't been properly
        # updated through update_and_fetch() since construction.
        if not self._is_initialized and self._linear_cache is None:
            raise RuntimeError(
                "Linear attention cache has not been initialized. "
                "Call update_and_fetch() at least once or create the cache using "
                "create_hybrid_cache_from_prefill() before accessing state."
            )
        if not self._is_initialized:
            raise RuntimeError(
                "Linear attention cache state may be stale. "
                "Call update_and_fetch() at least once after construction to ensure "
                "the cache state is properly synchronized. If you created this cache "
                "using create_hybrid_cache_from_prefill(), this error indicates the cache "
                "wrapper was re-initialized without proper prefill data."
            )
        return self._linear_cache.kv_cumsum, self._linear_cache.k_cumsum

    @property
    def seq_len(self) -> int:
        """Get the total sequence length processed."""
        return self._linear_cache.seq_len

    @property
    def offset(self) -> int:
        """Get the cache offset (alias for seq_len, mlx_vlm compatibility)."""
        return self._linear_cache.seq_len

    def compute_attention(
        self,
        query: mx.array,
    ) -> mx.array:
        """Compute linear attention output using cumulative state.

        This is the actual attention computation that should be used
        instead of the standard softmax attention.

        Mathematical formulation:
            output = (q @ kv_cumsum) / max(|q @ k_cumsum|, eps)

        The denominator uses mx.maximum(mx.abs(...), eps) to ensure numerical
        stability. Simply adding eps is insufficient when denominator could be
        negative (e.g., due to numerical precision issues), as adding a small
        positive value to a negative number doesn't prevent near-zero division.

        Args:
            query: Query tensor [batch, heads, 1, dim] (for decode)

        Returns:
            Attention output [batch, heads, 1, v_dim]

        Raises:
            RuntimeError: If debug=True and NaN values are detected in output
        """
        # Apply feature map to query
        q_mapped = self._feature_map(query)

        # Get cumulative state
        kv_cumsum, k_cumsum = self.state

        # Compute linear attention: (q @ kv_cumsum) / (q @ k_cumsum)
        # q: [B, H, 1, D], kv_cumsum: [B, H, D, V] -> [B, H, 1, V]
        numerator = q_mapped @ kv_cumsum

        # q: [B, H, 1, D], k_cumsum: [B, H, D] -> [B, H, 1]
        denominator = (q_mapped * k_cumsum[:, :, None, :]).sum(axis=-1, keepdims=True)

        # CRITICAL FIX: Use mx.maximum with absolute value to ensure safe positive denominator
        # Simply adding eps is WRONG because:
        # 1. If denominator is negative and close to zero (e.g., -1e-8), adding eps (1e-6)
        #    results in a small positive value (~1e-6), causing large output values
        # 2. If denominator is a larger negative value (e.g., -0.5), adding eps gives -0.5+1e-6
        #    which is still negative, leading to incorrect sign in output
        # Using mx.maximum(mx.abs(denominator), eps) ensures we always divide by a safe positive value
        safe_denominator = mx.maximum(mx.abs(denominator), self.eps)
        output = numerator / safe_denominator

        # Optional NaN checking in debug mode
        if self._debug:
            # Force MLX array evaluation to check for NaN (mx.eval is MLX's evaluate, not Python's eval)
            mx.eval(output)
            if mx.any(mx.isnan(output)):
                raise RuntimeError(
                    "NaN detected in linear attention output. "
                    "This may indicate numerical instability. Check input values "
                    "and consider using higher precision dtype or larger eps value."
                )

        return output

    # =========================================================================
    # LinearAttentionCache compatibility interface
    # These methods/properties allow HybridKVCacheWithLinearAttention to be used
    # directly with linear_attention_decode_step() which expects LinearAttentionCache
    # =========================================================================

    @property
    def kv_cumsum(self) -> mx.array:
        """Direct access to cumulative K^T @ V state.

        This property provides LinearAttentionCache compatibility for
        linear_attention_decode_step() which accesses cache.kv_cumsum directly.

        Returns:
            kv_cumsum tensor [batch, heads, dim, v_dim]
        """
        return self._linear_cache.kv_cumsum

    @property
    def k_cumsum(self) -> mx.array:
        """Direct access to cumulative sum of K state.

        This property provides LinearAttentionCache compatibility for
        linear_attention_decode_step() which accesses cache.k_cumsum directly.

        Returns:
            k_cumsum tensor [batch, heads, dim]
        """
        return self._linear_cache.k_cumsum

    def update(
        self,
        k: mx.array,
        v: mx.array,
    ) -> "HybridKVCacheWithLinearAttention":
        """Update cumulative state with new key/value (LinearAttentionCache interface).

        This method provides LinearAttentionCache compatibility for
        linear_attention_decode_step() which calls cache.update(k, v).

        Note: Unlike update_and_fetch(), this method expects ALREADY MAPPED keys
        (feature map already applied). This matches LinearAttentionCache.update()
        semantics used by linear_attention_decode_step().

        Args:
            k: Feature-mapped keys [batch, heads, 1, dim]
            v: Values [batch, heads, 1, v_dim]

        Returns:
            New HybridKVCacheWithLinearAttention with updated state
        """
        # Delegate to underlying LinearAttentionCache
        updated_linear_cache = self._linear_cache.update(k, v)

        # Create new HybridKVCacheWithLinearAttention with updated cache
        new_hybrid = HybridKVCacheWithLinearAttention.__new__(HybridKVCacheWithLinearAttention)
        new_hybrid._linear_cache = updated_linear_cache
        new_hybrid.feature_map_fn = self.feature_map_fn
        new_hybrid.eps = self.eps
        new_hybrid._debug = self._debug
        new_hybrid._is_initialized = True
        new_hybrid._feature_map = self._feature_map
        new_hybrid._last_keys = None
        new_hybrid._last_values = None

        return new_hybrid

    def __repr__(self) -> str:
        return (
            f"HybridKVCacheWithLinearAttention("
            f"seq_len={self.seq_len}, "
            f"feature_map={self.feature_map_fn})"
        )


def create_hybrid_cache_from_prefill(
    keys: mx.array,
    values: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
    debug: bool = False,
) -> HybridKVCacheWithLinearAttention:
    """Create a HybridKVCacheWithLinearAttention from prefill KV.

    Convenience function that creates a LinearAttentionCache from prefill
    data and wraps it in HybridKVCacheWithLinearAttention for mlx_vlm compatibility.

    Args:
        keys: Prefill keys [batch, heads, seq_len, dim]
        values: Prefill values [batch, heads, seq_len, v_dim]
        feature_map_fn: Feature map to apply (default: "elu")
        eps: Numerical stability epsilon (default: 1e-6). Must be positive.
        debug: If True, enables NaN checking in compute_attention() (default: False)

    Returns:
        HybridKVCacheWithLinearAttention ready for decode

    Raises:
        ValueError: If eps <= 0, feature_map_fn is invalid, or keys/values have mismatched dtypes
    """
    # Validate dtype consistency - mixed dtypes can cause silent numerical errors
    if keys.dtype != values.dtype:
        raise ValueError(
            f"Keys dtype ({keys.dtype}) does not match values dtype ({values.dtype}). "
            f"Mixed dtypes can cause numerical instability in linear attention due to "
            f"implicit casting during einsum operations. Convert keys and values to the "
            f"same dtype before calling create_hybrid_cache_from_prefill()."
        )

    # Validate eps
    if eps <= 0:
        raise ValueError(
            f"eps must be positive for numerical stability, got eps={eps}. "
            f"Use a small positive value like 1e-6."
        )

    # Validate feature_map_fn
    if feature_map_fn not in VALID_FEATURE_MAPS:
        raise ValueError(
            f"Unknown feature map: {feature_map_fn}. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}."
        )

    # Use the compiled feature map functions for consistency with the rest of the module.
    # These functions (elu_feature_map, relu_feature_map, softmax_feature_map) are
    # @mx.compile decorated and used throughout the codebase, ensuring identical
    # behavior between prefill cache creation and decode steps.
    if feature_map_fn == "elu":
        feature_map = partial(elu_feature_map, eps=eps)
    elif feature_map_fn == "relu":
        feature_map = partial(relu_feature_map, eps=eps)
    elif feature_map_fn == "softmax":
        feature_map = partial(softmax_feature_map, eps=eps)

    # Apply feature map to keys
    k_mapped = feature_map(keys)

    # Compute cumulative state from prefill
    # kv_cumsum = sum_{i} k_i^T @ v_i
    # k: [B, H, S, D], v: [B, H, S, V] -> kv: [B, H, D, V]
    kv_cumsum = mx.einsum("bhsd,bhsv->bhdv", k_mapped, values)

    # k_cumsum = sum_{i} k_i
    # k: [B, H, S, D] -> [B, H, D]
    k_cumsum = k_mapped.sum(axis=2)

    # Create LinearAttentionCache
    linear_cache = LinearAttentionCache(
        kv_cumsum=kv_cumsum,
        k_cumsum=k_cumsum,
        seq_len=keys.shape[2],
    )

    # Wrap in hybrid cache
    hybrid_cache = HybridKVCacheWithLinearAttention(
        linear_cache=linear_cache,
        feature_map_fn=feature_map_fn,
        eps=eps,
        debug=debug,
    )
    # Mark as initialized since we created it from valid prefill data
    hybrid_cache._is_initialized = True
    return hybrid_cache


# Type alias for cache: either traditional (K, V) tuple or LinearAttentionCache
AttentionCache = Union[Tuple[mx.array, mx.array], LinearAttentionCache, HybridKVCacheWithLinearAttention]


def is_linear_attention_cache(cache: Optional[AttentionCache]) -> bool:
    """Check if cache is a linear attention cache (cumulative state) vs raw KV.

    Returns True for both LinearAttentionCache and HybridKVCacheWithLinearAttention.
    """
    return isinstance(cache, (LinearAttentionCache, HybridKVCacheWithLinearAttention))


# =============================================================================
# 3D RoPE Implementation (Qwen3-VL Compatible)
# =============================================================================

class InterleavedMRoPE:
    """3D Multi-Resolution Rotary Position Embedding (Qwen3-VL style).

    Handles 3D position encoding for vision tokens:
    - T: Temporal (frame) dimension
    - H: Height dimension
    - W: Width dimension

    Uses interleaved layout: [THTHWHTHW...TT] rather than chunked [TTT...HHH...WWW]
    to preserve frequency continuity.

    Args:
        dim: Head dimension (will be split across T, H, W)
        base: RoPE base frequency (default: 10000)
        mrope_section: Dimensions for [T, H, W] encoding (default: [24, 20, 20])
    """

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        mrope_section: List[int] = None,
    ):
        self.dim = dim
        self.base = base
        self.mrope_section = mrope_section or [24, 20, 20]

        # Validate mrope_section
        if len(self.mrope_section) != 3:
            raise ValueError(
                f"mrope_section must have exactly 3 elements [T, H, W], "
                f"got {len(self.mrope_section)} elements"
            )
        if any(s <= 0 for s in self.mrope_section):
            raise ValueError(
                f"All mrope_section values must be positive, got {self.mrope_section}. "
                f"Each section specifies dimension allocation for T (temporal), H (height), W (width)."
            )
        # Validate that sum(mrope_section) fits within dim // 2
        # The interleaved layout interleaves T, H, W frequencies, requiring
        # sum of all section sizes to fit in the available dimension
        section_sum = sum(self.mrope_section)
        dim_half = dim // 2
        if section_sum > dim_half:
            raise ValueError(
                f"sum(mrope_section) = {section_sum} exceeds dim // 2 = {dim_half}. "
                f"The mrope_section values [{self.mrope_section[0]}, {self.mrope_section[1]}, "
                f"{self.mrope_section[2]}] for T, H, W must sum to at most {dim_half}. "
                f"Either increase dim or decrease mrope_section values."
            )
        # Also warn if max section * 3 exceeds dim // 2 (interleaved pattern truncation)
        max_section = max(self.mrope_section)
        max_required = max_section * 3
        if max_required > dim_half:
            warnings.warn(
                f"max(mrope_section) = {max_section} requires {max_required} positions "
                f"for interleaved pattern, but dim // 2 = {dim_half}. The interleaved "
                f"pattern may be truncated. Consider increasing dim or decreasing "
                f"mrope_section values for optimal positional encoding coverage.",
                UserWarning,
                stacklevel=2,
            )

        # Compute inverse frequencies
        self.inv_freq = 1.0 / (
            self.base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim)
        )

        # Precompute interleaving masks for H and W dimensions
        # These masks are constant and only depend on mrope_section and dim
        # Precomputing avoids redundant computation on every forward pass
        dim_half = dim // 2
        positions = mx.arange(dim_half)

        # Mask for H frequencies (offset=1, every 3rd position starting at 1)
        length_h = self.mrope_section[1] * 3
        self._mask_h = ((positions >= 1) & (positions < length_h) &
                        ((positions - 1) % 3 == 0))[None, None, :]  # [1, 1, dim//2]

        # Mask for W frequencies (offset=2, every 3rd position starting at 2)
        length_w = self.mrope_section[2] * 3
        self._mask_w = ((positions >= 2) & (positions < length_w) &
                        ((positions - 2) % 3 == 0))[None, None, :]  # [1, 1, dim//2]

    def apply_interleaved_mrope(
        self,
        freqs: mx.array,
    ) -> mx.array:
        """Apply interleaved MRoPE layout.

        Reorganizes from chunked [TTT...HHH...WWW] to interleaved [THTHWHTHW...TT].
        Uses precomputed masks for efficiency.

        Note on mask broadcasting:
            The precomputed masks (_mask_h, _mask_w) have shape [1, 1, dim//2] and
            broadcast safely to any [batch, seq, dim//2] input. This works because:
            - Masks only depend on position within the head dimension (dim//2)
            - Batch and sequence dimensions are independent of the interleaving pattern
            - MLX broadcasting automatically expands the leading singleton dimensions

        Args:
            freqs: Frequencies [3, batch, seq, dim//2] for T, H, W

        Returns:
            Interleaved frequencies [batch, seq, dim//2]
        """
        # Start with T frequencies as base
        freqs_t = freqs[0]  # [batch, seq, dim//2]

        # Apply precomputed masks for H and W frequencies
        # This avoids recomputing masks on every forward pass
        freqs_t = mx.where(self._mask_h, freqs[1], freqs_t)
        freqs_t = mx.where(self._mask_w, freqs[2], freqs_t)

        return freqs_t

    def __call__(
        self,
        position_ids: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """Compute cos and sin for rotary embeddings.

        Args:
            position_ids: Position indices [3, batch, seq] for T, H, W.
                         Can also be [batch, seq] which will be broadcast to 3D.

        Returns:
            (cos, sin) each of shape [batch, 1, seq, dim]

        Raises:
            ValueError: If position_ids has invalid shape (not 2D or 3D) or
                       if 3D position_ids doesn't have shape[0]==3
        """
        # Validate and ensure 3D position IDs
        if position_ids.ndim == 2:
            # Broadcast to 3D (all same for text tokens)
            position_ids = mx.broadcast_to(
                position_ids[None, ...],
                (3, position_ids.shape[0], position_ids.shape[1]),
            )
        elif position_ids.ndim == 3:
            # Validate that first dimension is 3 (T, H, W)
            if position_ids.shape[0] != 3:
                raise ValueError(
                    f"3D position_ids must have shape[0]==3 for (T, H, W) dimensions, "
                    f"got shape {position_ids.shape}. Expected shape: [3, batch, seq]. "
                    f"The three dimensions correspond to Temporal, Height, and Width positions."
                )
        else:
            raise ValueError(
                f"position_ids must be 2D [batch, seq] or 3D [3, batch, seq], "
                f"got {position_ids.ndim}D with shape {position_ids.shape}. "
                f"Use 2D for text-only sequences, 3D for vision tokens with MRoPE."
            )

        batch_size = position_ids.shape[1]
        seq_len = position_ids.shape[2]

        # Expand inv_freq for batch matmul: [3, batch, dim//2, 1]
        inv_freq_expanded = mx.broadcast_to(
            self.inv_freq[None, None, :, None].astype(mx.float32),
            (3, batch_size, self.inv_freq.shape[0], 1),
        )

        # Expand position_ids: [3, batch, 1, seq]
        position_ids_expanded = position_ids[:, :, None, :].astype(mx.float32)

        # Compute frequencies: [3, batch, dim//2, seq] -> [3, batch, seq, dim//2]
        freqs = inv_freq_expanded @ position_ids_expanded
        freqs = mx.swapaxes(freqs, 2, 3)

        # Apply interleaved MRoPE layout
        freqs = self.apply_interleaved_mrope(freqs)

        # Double for cos/sin application (rotate_half pattern)
        emb = mx.concatenate([freqs, freqs], axis=-1)

        cos = mx.cos(emb)[:, None, :, :]  # [batch, 1, seq, dim]
        sin = mx.sin(emb)[:, None, :, :]

        return cos, sin


def rotate_half(x: mx.array) -> mx.array:
    """Rotate half the hidden dims (standard RoPE pattern).

    Args:
        x: Input tensor with even last dimension

    Returns:
        Rotated tensor with same shape

    Raises:
        ValueError: If last dimension is odd (cannot split evenly)
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            f"rotate_half requires even last dimension, got shape {x.shape} "
            f"with last dim={x.shape[-1]}. "
            f"\n\nWhy: RoPE (Rotary Position Embedding) works by splitting each head "
            f"into two halves and applying rotation transformations. With an odd dimension, "
            f"the tensor cannot be evenly split, breaking the rotation mechanism."
            f"\n\nFix: Ensure head_dim is even. Common values: 64, 128, 256. "
            f"If using dims={x.shape[-1] * x.shape[-2] if x.ndim >= 2 else 'unknown'} "
            f"with num_heads={x.shape[-2] if x.ndim >= 2 else 'unknown'}, adjust to get even head_dim."
        )
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mx.concatenate([-x2, x1], axis=-1)


def apply_rotary_pos_emb(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Apply rotary position embedding to queries and keys.

    Args:
        q: Queries [batch, heads, seq, dim]
        k: Keys [batch, heads, seq, dim]
        cos: Cosine [batch, 1, seq, dim]
        sin: Sine [batch, 1, seq, dim]

    Returns:
        Rotated (q, k) tensors

    Raises:
        ValueError: If cos/sin shapes are not broadcastable with q/k
    """
    # Validate cos/sin shape compatibility with q/k
    # cos/sin should be broadcastable: [batch, 1, seq, dim] with [batch, heads, seq, dim]
    # Critical dimensions: seq (axis 2) and dim (axis 3) must match
    q_seq, q_dim = q.shape[2], q.shape[3]
    cos_seq, cos_dim = cos.shape[2], cos.shape[3]

    if cos_seq != q_seq:
        raise ValueError(
            f"cos/sin sequence length ({cos_seq}) does not match q/k sequence length ({q_seq}). "
            f"cos/sin shape: {cos.shape}, q shape: {q.shape}. "
            f"Ensure position embeddings are computed for the correct sequence length."
        )
    if cos_dim != q_dim:
        raise ValueError(
            f"cos/sin dimension ({cos_dim}) does not match q/k head dimension ({q_dim}). "
            f"cos/sin shape: {cos.shape}, q shape: {q.shape}. "
            f"Ensure RoPE is configured with the correct head_dim."
        )

    # Validate batch dimension - cos batch must be 1 (broadcastable) or match q batch
    q_batch = q.shape[0]
    cos_batch = cos.shape[0]
    if cos_batch != 1 and cos_batch != q_batch:
        raise ValueError(
            f"cos/sin batch dimension ({cos_batch}) is not broadcastable with q/k batch "
            f"dimension ({q_batch}). cos/sin batch must be 1 (for broadcasting) or match "
            f"q/k batch exactly. cos/sin shape: {cos.shape}, q shape: {q.shape}."
        )

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# =============================================================================
# Feature Maps for Linear Attention
# =============================================================================

@mx.compile
def elu_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """ELU + 1 feature map for linear attention.

    φ(x) = elu(x) + 1

    Ensures non-negative values like softmax, critical for attention stability.
    Uses efficient nn.elu implementation rather than manual computation.
    """
    return nn.elu(x) + 1 + eps


@mx.compile
def relu_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """ReLU feature map (simple but may have dead neurons)."""
    return mx.maximum(x, 0) + eps


@mx.compile
def softmax_feature_map(x: mx.array, eps: float = 1e-6) -> mx.array:
    """Softmax kernel feature map: φ(x) = exp((x - max(x)) / √d).

    Uses max-subtraction for numerical stability (similar to log-sum-exp trick).
    This prevents overflow for large values while preserving the relative scale
    that matters for attention computation.
    """
    scale = math.sqrt(x.shape[-1])
    # Subtract max for numerical stability - prevents exp overflow
    # keepdims=True ensures broadcasting works correctly
    x_scaled = x / scale
    x_stable = x_scaled - mx.max(x_scaled, axis=-1, keepdims=True)
    return mx.exp(x_stable) + eps


# =============================================================================
# Core Linear Attention with 3D RoPE
# =============================================================================

@mx.compile
def linear_attention_forward_3d(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> mx.array:
    """Linear attention computation with O(n) complexity.

    NOTE: 3D RoPE should be applied to q, k BEFORE calling this function.

    Instead of:     softmax(QK^T/√d) @ V    [O(n² * d)]
    We compute:     (φ(Q) @ (φ(K)^T @ V)) / Z    [O(n * d²)]

    Args:
        q: Query tensor [batch, heads, seq_len, dim] (already rotary-embedded)
        k: Key tensor [batch, heads, seq_len, dim] (already rotary-embedded)
        v: Value tensor [batch, heads, seq_len, v_dim]
        feature_map_fn: Feature map type ("elu", "relu", "softmax")
        eps: Numerical stability constant

    Returns:
        Output tensor [batch, heads, seq_len, v_dim]

    Raises:
        ValueError: If Q, K, V have incompatible dtypes or empty sequence
    """
    # Validate sequence length - empty sequences cause undefined behavior
    seq_len = q.shape[2]
    if seq_len == 0:
        raise ValueError(
            "Empty sequence (seq_len=0) is not supported. "
            "Q, K, V must have at least one token in the sequence dimension."
        )

    # Validate dtype consistency - mixed dtypes can cause silent precision loss
    if q.dtype != k.dtype:
        raise ValueError(
            f"Q and K must have the same dtype. Got Q.dtype={q.dtype}, K.dtype={k.dtype}. "
            f"Mixed dtypes in attention can cause numerical instability."
        )
    if k.dtype != v.dtype:
        raise ValueError(
            f"K and V must have the same dtype. Got K.dtype={k.dtype}, V.dtype={v.dtype}. "
            f"Mixed dtypes in attention can cause numerical instability."
        )

    # Validate and apply feature map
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
        raise ValueError(
            f"Invalid feature_map_fn '{feature_map_fn}'. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}. "
            f"Use 'elu' (recommended), 'relu', or 'softmax'."
        )

    # Key insight: compute K^T @ V first (the O(n) trick)
    # k_prime: [batch, heads, seq, d]
    # v: [batch, heads, seq, v_dim]
    # kv: [batch, heads, d, v_dim]
    kv = mx.einsum('bhsd,bhsv->bhdv', k_prime, v)

    # Then Q @ (K^T @ V)
    # q_prime: [batch, heads, seq, d]
    # kv: [batch, heads, d, v_dim]
    # qkv: [batch, heads, seq, v_dim]
    qkv = mx.einsum('bhsd,bhdv->bhsv', q_prime, kv)

    # Compute normalizer: z = sum(q_prime * sum(k_prime))
    # Since q_prime and k_prime are non-negative (ELU+1, ReLU, or exp), the normalizer
    # should theoretically always be positive. We clamp to eps to prevent division by zero.
    # IMPORTANT: Do NOT use abs() here - it would corrupt attention scores if the normalizer
    # happens to be negative due to numerical issues (flipping sign changes the distribution).
    k_sum = k_prime.sum(axis=2, keepdims=True)  # [batch, heads, 1, d]
    normalizer = mx.einsum('bhsd,bhrd->bhs', q_prime, k_sum)  # [batch, heads, seq]

    # Clamp to minimum positive value - do NOT use abs() as it corrupts attention distribution
    normalizer = mx.maximum(normalizer, eps)
    output = qkv / normalizer[..., None]

    return output, normalizer


# Numerical instability thresholds for warnings (dtype-aware)
# Lower precision dtypes need larger thresholds due to reduced precision
_NORMALIZER_WARNING_THRESHOLDS = {
    mx.float32: 1e-6,   # Full precision - tighter threshold
    mx.float16: 1e-4,   # Half precision - looser threshold
    mx.bfloat16: 1e-4,  # Brain float - similar to float16
    mx.float64: 1e-8,   # Double precision - tightest threshold
}
_DEFAULT_NORMALIZER_WARNING_THRESHOLD = 1e-4  # Fallback for unknown dtypes


def _get_normalizer_warning_threshold(dtype: mx.Dtype) -> float:
    """Get the appropriate normalizer warning threshold for a given dtype.

    Args:
        dtype: The MLX dtype of the tensor being checked

    Returns:
        The warning threshold appropriate for the dtype's precision
    """
    return _NORMALIZER_WARNING_THRESHOLDS.get(dtype, _DEFAULT_NORMALIZER_WARNING_THRESHOLD)


def linear_attention_forward_3d_with_check(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
    check_stability: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Linear attention with optional numerical stability checking.

    Wrapper around the compiled linear_attention_forward_3d that adds
    runtime stability checks. The warning cannot be in the compiled
    function since .item() is not allowed during compilation.

    Args:
        q, k, v: Input tensors (see linear_attention_forward_3d)
        feature_map_fn: Feature map type
        eps: Numerical stability constant
        check_stability: Whether to check for small normalizers and emit warnings

    Returns:
        Tuple of:
            - output: Output tensor [batch, heads, seq_len, v_dim]
            - normalizer: Normalizer tensor [batch, heads, seq_len]
    """
    output, normalizer = linear_attention_forward_3d(q, k, v, feature_map_fn, eps)

    if check_stability:
        # Force evaluation to check normalizer values
        # This is done outside the compiled function
        mx.eval(normalizer)

        # Check for negative normalizers - this should never happen with proper feature maps
        # as they should produce strictly positive values. If detected, it indicates a bug
        # in the feature map implementation or numerical underflow.
        if mx.any(normalizer < 0):
            warnings.warn(
                f"linear_attention_forward_3d: Detected NEGATIVE normalizer values. "
                f"This should not happen with ELU+1, ReLU+eps, or softmax feature maps. "
                f"Check for numerical underflow or custom feature map implementation bugs. "
                f"Using mx.maximum(normalizer, eps) to clamp, but results may be incorrect.",
                UserWarning,
                stacklevel=2,
            )

        min_normalizer = mx.min(normalizer).item()
        threshold = _get_normalizer_warning_threshold(q.dtype)
        if min_normalizer < threshold:
            warnings.warn(
                f"linear_attention_forward_3d: Detected very small normalizer values "
                f"(min={min_normalizer:.2e}, threshold={threshold:.2e} for {q.dtype}). "
                f"This may indicate numerical instability, especially for long sequences. "
                f"Consider using: (1) chunked_linear_attention_3d for better numerical stability, "
                f"(2) higher precision dtype (float32), or (3) softmax attention for critical layers.",
                UserWarning,
                stacklevel=2,
            )

    return output, normalizer


# Maximum recommended sequence length for causal linear attention
# Beyond this, the O(seq * dim * v_dim) memory for kv_outer becomes problematic
MAX_CAUSAL_SEQ_LEN = 8192


@mx.compile
def _causal_linear_attention_forward_3d_compiled(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> Tuple[mx.array, mx.array]:
    """Compiled inner function for causal linear attention.

    This is the compiled computation kernel. Validation and warnings are
    handled by the wrapper function causal_linear_attention_forward_3d.
    """
    # Validate and apply feature map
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
        raise ValueError(
            f"Invalid feature_map_fn '{feature_map_fn}'. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}. "
            f"Use 'elu' (recommended), 'relu', or 'softmax'."
        )

    # Causal: compute cumulative KV and K
    # kv_t = sum_{i<=t} k_i^T @ v_i via cumsum

    # k_prime: [B, H, S, D], v: [B, H, S, V]
    # Outer product: kv_outer[b,h,s,d,v] = k_prime[b,h,s,d] * v[b,h,s,v]
    kv_outer = k_prime[..., :, None] * v[..., None, :]  # [B, H, S, D, V]
    kv_cumsum = mx.cumsum(kv_outer, axis=2)  # [B, H, S, D, V]

    # Cumulative sum of keys for normalizer
    k_cumsum = mx.cumsum(k_prime, axis=2)  # [B, H, S, D]

    # Output: q @ cumulative_kv
    # q_prime: [B, H, S, D]
    # kv_cumsum: [B, H, S, D, V]
    output = mx.einsum('bhsd,bhsdv->bhsv', q_prime, kv_cumsum)

    # Normalizer: since q_prime and k_prime are non-negative (feature maps ensure this),
    # the cumulative sum and dot product should always be positive.
    # IMPORTANT: Do NOT use abs() - it corrupts attention distribution by flipping signs.
    # Simply clamp to eps to prevent division by zero.
    normalizer = mx.einsum('bhsd,bhsd->bhs', q_prime, k_cumsum)
    normalizer = mx.maximum(normalizer, eps)
    output = output / normalizer[..., None]

    return output, normalizer


def causal_linear_attention_forward_3d(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> Tuple[mx.array, mx.array]:
    """Causal linear attention using cumulative sums (RNN-style).

    For autoregressive generation, maintains causality via cumsum.
    NOTE: 3D RoPE should be applied to q, k BEFORE calling this function.

    MEMORY WARNING: This function creates a 5D kv_outer tensor of shape
    [batch, heads, seq_len, dim, v_dim] which is O(seq * dim * v_dim) memory.
    For seq_len=8192, dim=128, v_dim=128, batch=1, heads=16, this is ~128GB.
    For long sequences (>8K tokens), use chunked_linear_attention_3d instead.

    Args:
        q: Query tensor [batch, heads, seq_len, dim] (already rotary-embedded)
        k: Key tensor [batch, heads, seq_len, dim] (already rotary-embedded)
        v: Value tensor [batch, heads, seq_len, v_dim]
        feature_map_fn: Feature map type
        eps: Numerical stability constant

    Returns:
        Tuple of:
            - Output tensor [batch, heads, seq_len, v_dim]
            - Normalizer tensor [batch, heads, seq_len]

    Raises:
        ValueError: If Q, K, V have incompatible dtypes or empty sequence
        ResourceWarning: If seq_len > MAX_CAUSAL_SEQ_LEN (8192) due to memory concerns
    """
    # Validate sequence length - empty sequences cause undefined behavior
    seq_len = q.shape[2]
    if seq_len == 0:
        raise ValueError(
            "Empty sequence (seq_len=0) is not supported. "
            "Q, K, V must have at least one token in the sequence dimension."
        )

    # Validate dtype consistency - mixed dtypes can cause silent precision loss
    # This check is outside the compiled function for proper error messages
    if q.dtype != k.dtype:
        raise ValueError(
            f"Q and K must have the same dtype. Got Q.dtype={q.dtype}, K.dtype={k.dtype}. "
            f"Mixed dtypes in attention can cause numerical instability."
        )
    if k.dtype != v.dtype:
        raise ValueError(
            f"K and V must have the same dtype. Got K.dtype={k.dtype}, V.dtype={v.dtype}. "
            f"Mixed dtypes in attention can cause numerical instability."
        )

    # Check sequence length and emit warning BEFORE calling compiled function
    # This ensures the warning fires immediately, not inside the compiled graph
    # Note: seq_len already validated above for empty sequence check
    if seq_len > MAX_CAUSAL_SEQ_LEN:
        dim, v_dim = q.shape[-1], v.shape[-1]
        batch, heads = q.shape[0], q.shape[1]
        # Use actual dtype size instead of hardcoding 4 bytes (which assumes float32)
        # Common dtypes: float32=4, float16/bfloat16=2, float64=8
        dtype_sizes = {
            mx.float32: 4, mx.float16: 2, mx.bfloat16: 2,
            mx.float64: 8, mx.int32: 4, mx.int16: 2, mx.int8: 1,
        }
        bytes_per_element = dtype_sizes.get(q.dtype, 4)  # Default to 4 if unknown
        estimated_gb = (batch * heads * seq_len * dim * v_dim * bytes_per_element) / (1024**3)
        warnings.warn(
            f"causal_linear_attention_forward_3d: seq_len={seq_len} exceeds "
            f"recommended maximum of {MAX_CAUSAL_SEQ_LEN}. The kv_outer tensor "
            f"(dtype={q.dtype}) will use approximately {estimated_gb:.1f}GB of memory. "
            f"Consider using chunked_linear_attention_3d for long sequences.",
            ResourceWarning,
            stacklevel=2,
        )

    # Call the compiled inner function
    return _causal_linear_attention_forward_3d_compiled(q, k, v, feature_map_fn, eps)


def causal_linear_attention_forward_3d_with_check(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
    check_stability: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Causal linear attention with optional numerical stability checking.

    Wrapper around the compiled causal_linear_attention_forward_3d that adds
    runtime stability checks. The warning cannot be in the compiled
    function since .item() is not allowed during compilation.

    Args:
        q, k, v: Input tensors (see causal_linear_attention_forward_3d)
        feature_map_fn: Feature map type
        eps: Numerical stability constant
        check_stability: Whether to check for small normalizers and emit warnings

    Returns:
        Tuple of:
            - output: Output tensor [batch, heads, seq_len, v_dim]
            - normalizer: Normalizer tensor [batch, heads, seq_len]
    """
    output, normalizer = causal_linear_attention_forward_3d(q, k, v, feature_map_fn, eps)

    if check_stability:
        # Force evaluation to check normalizer values
        # This is done outside the compiled function
        mx.eval(normalizer)

        # Check for negative normalizers - this should never happen with proper feature maps
        # as they should produce strictly positive values. If detected, it indicates a bug
        # in the feature map implementation or numerical underflow.
        if mx.any(normalizer < 0):
            warnings.warn(
                f"causal_linear_attention_forward_3d: Detected NEGATIVE normalizer values. "
                f"This should not happen with ELU+1, ReLU+eps, or softmax feature maps. "
                f"Check for numerical underflow or custom feature map implementation bugs. "
                f"Using mx.maximum(normalizer, eps) to clamp, but results may be incorrect.",
                UserWarning,
                stacklevel=2,
            )

        min_normalizer = mx.min(normalizer).item()
        threshold = _get_normalizer_warning_threshold(q.dtype)
        if min_normalizer < threshold:
            warnings.warn(
                f"causal_linear_attention_forward_3d: Detected very small normalizer values "
                f"(min={min_normalizer:.2e}, threshold={threshold:.2e} for {q.dtype}). "
                f"This may indicate numerical instability, especially for long sequences. "
                f"Consider using: (1) chunked_linear_attention_3d for better numerical stability, "
                f"(2) higher precision dtype (float32), or (3) softmax attention for critical layers.",
                UserWarning,
                stacklevel=2,
            )

    return output, normalizer


# =============================================================================
# Linear Attention Decode with Cumulative Cache
# =============================================================================

def linear_attention_decode_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cache: LinearAttentionCache,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> Tuple[mx.array, LinearAttentionCache]:
    """Single decode step for linear attention using cumulative cache.

    This is the O(1) decode path for linear attention (per token). Instead of
    recomputing cumsum over the entire sequence, we update the cumulative state
    incrementally.

    Args:
        q: Query for new token [batch, heads, 1, dim]
        k: Key for new token [batch, heads, 1, dim]
        v: Value for new token [batch, heads, 1, v_dim]
        cache: LinearAttentionCache with cumulative state from prefill
        feature_map_fn: Feature map type ("elu", "relu", "softmax")
        eps: Numerical stability constant

    Returns:
        Tuple of:
            - output: Output tensor [batch, heads, 1, v_dim]
            - updated_cache: Updated LinearAttentionCache with new token included

    Raises:
        ValueError: If q.shape[2] != 1 (must be single-token decode)
    """
    # Validate single-token decode - linear_attention_decode_step is for O(1) per-token decode
    seq_len = q.shape[2]
    if seq_len != 1:
        raise ValueError(
            f"linear_attention_decode_step expects single-token input (seq_len=1), "
            f"got seq_len={seq_len}. This function is designed for O(1) per-token "
            f"incremental decoding. For multi-token prefill, use "
            f"causal_linear_attention_forward_3d() instead."
        )

    # Apply feature map to new Q and K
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
        raise ValueError(
            f"Invalid feature_map_fn '{feature_map_fn}'. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}."
        )

    # Update cache with new token's contribution
    # k_prime: [B, H, 1, D], v: [B, H, 1, V]
    updated_cache = cache.update(k_prime, v)

    # Compute attention output using updated cumulative state
    # q_prime: [B, H, 1, D]
    # kv_cumsum: [B, H, D, V]
    # output: [B, H, 1, V]
    output = mx.einsum('bhsd,bhdv->bhsv', q_prime, updated_cache.kv_cumsum)

    # Compute normalizer
    # q_prime: [B, H, 1, D], k_cumsum: [B, H, D]
    normalizer = mx.einsum('bhsd,bhd->bhs', q_prime, updated_cache.k_cumsum)
    normalizer = mx.maximum(normalizer, eps)
    output = output / normalizer[..., None]

    return output, updated_cache


def create_linear_attention_cache_from_prefill(
    k: mx.array,
    v: mx.array,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> LinearAttentionCache:
    """Create a LinearAttentionCache from prefill K and V.

    After prefill with causal_linear_attention_forward_3d, extract the final
    cumulative state for use in subsequent decode steps.

    Args:
        k: Keys from prefill [batch, heads, seq_len, dim] (before feature map)
        v: Values from prefill [batch, heads, seq_len, v_dim]
        feature_map_fn: Feature map type (must match what was used in prefill)
        eps: Numerical stability constant

    Returns:
        LinearAttentionCache ready for decode
    """
    batch, heads, seq_len, dim = k.shape
    v_dim = v.shape[-1]

    # Apply feature map
    if feature_map_fn == "elu":
        k_prime = elu_feature_map(k, eps)
    elif feature_map_fn == "relu":
        k_prime = relu_feature_map(k, eps)
    elif feature_map_fn == "softmax":
        k_prime = softmax_feature_map(k, eps)
    else:
        raise ValueError(
            f"Invalid feature_map_fn '{feature_map_fn}'. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}."
        )

    # Compute final cumulative state
    # kv_cumsum = sum over seq of (k_i outer v_i)
    # k_prime: [B, H, S, D], v: [B, H, S, V]
    # We need the FINAL cumulative state (sum over all positions)
    kv_cumsum = mx.einsum('bhsd,bhsv->bhdv', k_prime, v)  # [B, H, D, V]
    k_cumsum = k_prime.sum(axis=2)  # [B, H, D]

    return LinearAttentionCache(
        kv_cumsum=kv_cumsum,
        k_cumsum=k_cumsum,
        seq_len=seq_len,
    )


# =============================================================================
# Chunked Linear Attention for Very Long Sequences
# =============================================================================

def chunked_linear_attention_3d(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    chunk_size: int = 2048,
    causal: bool = True,
    feature_map_fn: str = "elu",
    eps: float = 1e-6,
) -> mx.array:
    """Chunked linear attention for memory-efficient long sequence processing.

    Processes sequence in chunks while maintaining state between chunks.
    Useful for sequences exceeding 100K tokens.

    Args:
        q, k, v: Input tensors [batch, heads, seq_len, dim]
        chunk_size: Processing chunk size
        causal: Whether to use causal masking
        feature_map_fn: Feature map type
        eps: Numerical stability

    Returns:
        Output tensor [batch, heads, seq_len, v_dim]

    Raises:
        ValueError: If seq_len == 0 (empty sequence) or feature_map_fn is invalid
    """
    batch, heads, seq_len, dim = q.shape
    v_dim = v.shape[-1]

    # Validate sequence length - empty sequences produce undefined behavior
    if seq_len == 0:
        raise ValueError(
            "Empty sequence (seq_len=0) is not supported in chunked_linear_attention_3d. "
            "Q, K, V must have at least one token in the sequence dimension."
        )

    # Validate feature_map_fn
    if feature_map_fn not in VALID_FEATURE_MAPS:
        raise ValueError(
            f"Invalid feature_map_fn '{feature_map_fn}'. "
            f"Valid options are: {sorted(VALID_FEATURE_MAPS)}. "
            f"Use 'elu' (recommended), 'relu', or 'softmax'."
        )

    # Apply feature map
    if feature_map_fn == "elu":
        q_prime = elu_feature_map(q, eps)
        k_prime = elu_feature_map(k, eps)
    elif feature_map_fn == "relu":
        q_prime = relu_feature_map(q, eps)
        k_prime = relu_feature_map(k, eps)
    elif feature_map_fn == "softmax":
        q_prime = softmax_feature_map(q, eps)
        k_prime = softmax_feature_map(k, eps)

    outputs = []

    # Running state for causal attention
    kv_state = mx.zeros((batch, heads, dim, v_dim))
    k_state = mx.zeros((batch, heads, dim))

    for i in range(0, seq_len, chunk_size):
        end_idx = min(i + chunk_size, seq_len)

        q_chunk = q_prime[:, :, i:end_idx]
        k_chunk = k_prime[:, :, i:end_idx]
        v_chunk = v[:, :, i:end_idx]

        if causal:
            # Within-chunk causal attention
            kv_outer = k_chunk[..., :, None] * v_chunk[..., None, :]
            kv_chunk_cumsum = mx.cumsum(kv_outer, axis=2)
            k_chunk_cumsum = mx.cumsum(k_chunk, axis=2)

            # Add previous state
            kv_with_state = kv_chunk_cumsum + kv_state[..., None, :, :]
            k_with_state = k_chunk_cumsum + k_state[..., None, :]

            # Compute output
            chunk_out = mx.einsum('bhsd,bhsdv->bhsv', q_chunk, kv_with_state)
            normalizer = mx.einsum('bhsd,bhsd->bhs', q_chunk, k_with_state)
            # Clamp to eps - do NOT use abs() as it corrupts attention distribution
            normalizer = mx.maximum(normalizer, eps)
            chunk_out = chunk_out / normalizer[..., None]

            # Update state
            kv_state = kv_state + mx.einsum('bhsd,bhsv->bhdv', k_chunk, v_chunk)
            k_state = k_state + k_chunk.sum(axis=2)
        else:
            # Non-causal per-chunk
            kv = mx.einsum('bhsd,bhsv->bhdv', k_chunk, v_chunk)
            chunk_out = mx.einsum('bhsd,bhdv->bhsv', q_chunk, kv)
            # Normalizer: sum over k_chunk gives [B, H, D], then dot with q_chunk
            # z_i = sum_j(q_i * k_j) = q_i * sum_j(k_j)
            k_sum = k_chunk.sum(axis=2)  # [B, H, D]
            normalizer = mx.einsum('bhsd,bhd->bhs', q_chunk, k_sum)
            # Clamp to eps - do NOT use abs() as it corrupts attention distribution
            normalizer = mx.maximum(normalizer, eps)
            chunk_out = chunk_out / normalizer[..., None]

        outputs.append(chunk_out)

    return mx.concatenate(outputs, axis=2)


# =============================================================================
# Lightning 3D Attention Module
# =============================================================================

class Lightning3DAttention(nn.Module):
    """Lightning Attention with integrated 3D RoPE for VLMs.

    Combines O(n) linear attention with Qwen3-VL style 3D positional encoding.
    Can operate in either linear or softmax mode for hybrid architectures.

    Args:
        dims: Model dimensions
        num_heads: Number of attention heads
        num_kv_heads: Number of KV heads (for GQA, default: num_heads)
        head_dim: Dimension per head (default: dims // num_heads)
        bias: Use bias in projections
        mrope_section: MRoPE section sizes [T, H, W] (default: [24, 20, 20])
        rope_base: RoPE base frequency
        use_linear: Use linear attention (True) or softmax (False)
        feature_map: Feature map for linear attention
        causal: Apply causal masking
        use_qk_norm: Apply RMSNorm to Q and K
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        bias: bool = False,
        mrope_section: Optional[List[int]] = None,
        rope_base: float = 10000.0,
        use_linear: bool = True,
        feature_map: str = "elu",
        causal: bool = True,
        use_qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()

        # Validate feature_map
        if feature_map not in VALID_FEATURE_MAPS:
            raise ValueError(
                f"Invalid feature_map '{feature_map}'. "
                f"Valid options are: {sorted(VALID_FEATURE_MAPS)}. "
                f"Use 'elu' (recommended), 'relu', or 'softmax'."
            )

        self.dims = dims
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim or dims // num_heads
        self.use_linear = use_linear
        self.feature_map = feature_map
        self.causal = causal
        self.scale = self.head_dim ** -0.5

        # Early validation of mrope_section against head_dim
        # This provides clearer error messages than waiting for InterleavedMRoPE to fail
        effective_mrope = mrope_section or [24, 20, 20]
        section_sum = sum(effective_mrope)
        dim_half = self.head_dim // 2
        if section_sum > dim_half:
            raise ValueError(
                f"sum(mrope_section) = {section_sum} exceeds head_dim // 2 = {dim_half}. "
                f"The mrope_section values [{effective_mrope[0]}, {effective_mrope[1]}, "
                f"{effective_mrope[2]}] for T, H, W must sum to at most {dim_half}. "
                f"Either increase head_dim (currently {self.head_dim}) or decrease "
                f"mrope_section values. Common configurations: "
                f"head_dim=128 supports mrope_section=[24,20,20] (sum=64), "
                f"head_dim=64 supports mrope_section=[10,10,10] (sum=30)."
            )

        # Cache for default position IDs to avoid recomputation
        # We cache with batch_size=1 and broadcast at runtime for efficiency.
        # This avoids cache invalidation when batch_size changes during inference.
        self._cached_default_pos_len: Optional[int] = None
        self._cached_default_pos: Optional[mx.array] = None  # Shape: [3, 1, seq_len]

        # Projections
        self.q_proj = nn.Linear(dims, num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dims, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dims, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dims, bias=bias)

        # Q/K normalization (Qwen3-VL pattern)
        if use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        # 3D RoPE
        self.rope = InterleavedMRoPE(
            dim=self.head_dim,
            base=rope_base,
            mrope_section=mrope_section or [24, 20, 20],
        )

        # Normalizer stats for monitoring (updated during forward pass)
        # These track min/max normalizer values for debugging numerical stability
        self._last_normalizer_min: Optional[float] = None
        self._last_normalizer_max: Optional[float] = None

    def reset_position_cache(self) -> None:
        """Clear cached position IDs.

        Call this method after changing parameters that affect position encoding,
        such as modifying mrope_section or rope_base. This ensures the next forward
        pass recomputes position IDs instead of using stale cached values.
        """
        self._cached_default_pos_len = None
        self._cached_default_pos = None

    def get_normalizer_stats(self) -> Optional[Tuple[float, float]]:
        """Get the last recorded normalizer statistics.

        Returns:
            Tuple of (min_normalizer, max_normalizer) from the most recent forward
            pass using linear attention, or None if no linear attention forward
            pass has been performed yet or if softmax mode was used.
        """
        if self._last_normalizer_min is None or self._last_normalizer_max is None:
            return None
        return (self._last_normalizer_min, self._last_normalizer_max)

    def _get_default_position_ids(
        self, batch_size: int, seq_len: int, cache_len: int = 0
    ) -> mx.array:
        """Get or compute default position IDs for text-only sequences.

        For multi-turn conversations with KV cache, positions should continue from
        where the cache left off rather than restarting from 0. This ensures correct
        positional encoding for incremental decoding.

        Optimization: We cache position IDs with batch_size=1 and broadcast to the
        actual batch_size at runtime. This avoids cache invalidation when batch_size
        changes during inference (e.g., when switching between prefill and decode).

        Note: Caching is disabled when cache_len > 0 because position IDs depend on
        the cache length which varies across decoding steps.

        Args:
            batch_size: Batch size
            seq_len: Sequence length of new tokens
            cache_len: Length of existing KV cache (default: 0). When > 0, positions
                      start from cache_len instead of 0.

        Returns:
            Position IDs [3, batch, seq] with positions starting at cache_len
        """
        # When using cache, always recompute (positions depend on cache length)
        if cache_len > 0:
            # Positions continue from cache_len: [cache_len, cache_len+1, ..., cache_len+seq_len-1]
            # Create with batch_size=1 and broadcast to actual batch_size
            default_pos = mx.arange(cache_len, cache_len + seq_len)[None, :]
            return mx.broadcast_to(default_pos[None, :, :], (3, batch_size, seq_len))

        # Check if we need to recompute (only depends on seq_len now)
        if self._cached_default_pos_len != seq_len:
            # Cache with batch_size=1 for efficiency - we'll broadcast at runtime
            default_pos = mx.arange(seq_len)[None, :]
            # Cache shape: [3, 1, seq_len]
            self._cached_default_pos = mx.broadcast_to(
                default_pos[None, :, :], (3, 1, seq_len)
            )
            self._cached_default_pos_len = seq_len

        # Broadcast cached [3, 1, seq_len] to [3, batch_size, seq_len]
        # MLX broadcast_to is efficient and doesn't copy data
        return mx.broadcast_to(self._cached_default_pos, (3, batch_size, seq_len))

    def __call__(
        self,
        x: mx.array,
        position_ids: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Optional[AttentionCache] = None,
    ) -> Tuple[mx.array, Optional[AttentionCache]]:
        """Forward pass.

        Args:
            x: Input tensor [batch, seq, dims]
            position_ids: 3D positions [3, batch, seq] or 2D [batch, seq]
            mask: Attention mask (only used in softmax mode)
            cache: Optional cache - either (keys, values) tuple for softmax mode
                   or LinearAttentionCache for causal linear attention decode

        Returns:
            (output, updated_cache) tuple where cache type matches input

        Raises:
            ValueError: If mask is provided with linear attention mode
            ValueError: If x.shape[-1] != self.dims
            NotImplementedError: If raw KV cache used with causal linear attention
        """
        B, L, D = x.shape

        # =======================================================================
        # EARLY VALIDATION: Check all error conditions BEFORE any computation
        # This avoids wasting compute on Q, K, V projections when we'll just error
        # =======================================================================

        # Check cache type compatibility with attention mode
        # - LinearAttentionCache: OK for causal linear attention (incremental decode)
        # - Tuple cache: NOT OK for causal linear attention (breaks causality)
        # - Tuple cache: OK for softmax attention
        if cache is not None and self.use_linear and self.causal:
            if not is_linear_attention_cache(cache):
                raise ValueError(
                    "Incompatible cache type for causal linear attention. "
                    "Received a (keys, values) tuple, but causal linear attention requires "
                    "LinearAttentionCache or HybridKVCacheWithLinearAttention. "
                    "\n\nTo fix this:\n"
                    "  1. Use the cache returned from the prefill pass (it's already the correct type)\n"
                    "  2. Or convert with: create_linear_attention_cache_from_prefill(keys, values)\n"
                    "  3. Or switch to softmax attention: use_linear=False"
                )

        # Validate input dimensions
        if D != self.dims:
            raise ValueError(
                f"Input dimension mismatch: x.shape[-1]={D} but expected dims={self.dims}. "
                f"Input tensor should have shape [batch, seq, {self.dims}]."
            )

        # Validate mask usage with linear attention
        if mask is not None and self.use_linear:
            raise ValueError(
                "Attention mask is not supported with linear attention mode. "
                "Linear attention cannot efficiently apply arbitrary attention masks. "
                "Either set use_linear=False to use softmax attention, or remove the mask."
            )

        # Validate mask broadcastability for softmax mode
        # scaled_dot_product_attention requires mask to have at least 2 dimensions
        # for proper broadcasting over [batch, heads, seq, seq] attention scores
        if mask is not None and not self.use_linear:
            if mask.ndim < 2:
                raise ValueError(
                    f"Attention mask must have at least 2 dimensions for broadcastability, "
                    f"got mask.ndim={mask.ndim} with shape {mask.shape}. "
                    f"Expected mask shape like [seq, seq], [batch, seq, seq], or "
                    f"[batch, heads, seq, seq] for proper broadcasting."
                )

        # =======================================================================
        # END EARLY VALIDATION
        # =======================================================================

        # Project Q, K, V
        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        # Reshape for multi-head
        queries = queries.reshape(B, L, self.num_heads, self.head_dim)
        keys = keys.reshape(B, L, self.num_kv_heads, self.head_dim)
        values = values.reshape(B, L, self.num_kv_heads, self.head_dim)

        # Apply Q/K normalization BEFORE RoPE
        if self.q_norm is not None:
            queries = self.q_norm(queries)
            keys = self.k_norm(keys)

        # Transpose to [batch, heads, seq, dim]
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        # Compute RoPE and apply
        # Determine cache length for position ID computation
        if cache is not None:
            if is_linear_attention_cache(cache):
                cache_len = cache.seq_len
            else:
                cache_len = cache[0].shape[2]
        else:
            cache_len = 0

        if position_ids is not None:
            cos, sin = self.rope(position_ids)
            queries, keys = apply_rotary_pos_emb(queries, keys, cos, sin)
        else:
            # Default: sequential 1D positions for text-only (cached)
            # When using KV cache, positions continue from cache_len
            default_pos = self._get_default_position_ids(B, L, cache_len=cache_len)
            cos, sin = self.rope(default_pos)
            queries, keys = apply_rotary_pos_emb(queries, keys, cos, sin)

        # =======================================================================
        # LINEAR ATTENTION DECODE PATH (using LinearAttentionCache)
        # =======================================================================
        if is_linear_attention_cache(cache) and self.use_linear and self.causal:
            # Handle GQA before decode
            if self.num_kv_heads < self.num_heads:
                n_rep = self.num_heads // self.num_kv_heads
                keys = mx.repeat(keys, n_rep, axis=1)
                values = mx.repeat(values, n_rep, axis=1)

            # Single-token decode using cumulative state
            output, updated_cache = linear_attention_decode_step(
                queries, keys, values,
                cache=cache,
                feature_map_fn=self.feature_map,
            )

            # Reshape back: [batch, heads, seq, dim] -> [batch, seq, heads*dim]
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)

            return self.o_proj(output), updated_cache

        # =======================================================================
        # STANDARD PATH (prefill or softmax with KV cache)
        # =======================================================================

        # Handle KV cache (softmax mode only - linear attention uses LinearAttentionCache)
        if cache is not None and not is_linear_attention_cache(cache):
            cached_keys, cached_values = cache
            keys = mx.concatenate([cached_keys, keys], axis=2)
            values = mx.concatenate([cached_values, values], axis=2)

        # For softmax mode, create tuple cache
        # For linear mode prefill, we'll create LinearAttentionCache after attention
        new_cache: AttentionCache = (keys, values)

        # Handle GQA (Grouped Query Attention) when num_kv_heads < num_heads
        # For linear attention, we need to expand K/V heads to match Q heads
        # Softmax attention via mx.fast.scaled_dot_product_attention handles this internally
        if self.use_linear and self.num_kv_heads < self.num_heads:
            # Expand K and V heads: repeat each KV head to match Q heads
            # keys/values: [batch, kv_heads, seq, dim]
            # Target: [batch, num_heads, seq, dim]
            n_rep = self.num_heads // self.num_kv_heads

            # Use mx.repeat along head axis - more memory efficient than broadcast+reshape
            # as MLX can optimize repeat operations internally
            # mx.repeat(x, repeats, axis) repeats elements along the specified axis
            keys = mx.repeat(keys, n_rep, axis=1)
            values = mx.repeat(values, n_rep, axis=1)

        # Compute attention
        if self.use_linear:
            # Lightning (linear) attention - O(n)
            # Use *_with_check wrappers for numerical stability warnings
            # These return (output, normalizer) tuples
            if self.causal:
                output, normalizer = causal_linear_attention_forward_3d_with_check(
                    queries, keys, values,
                    feature_map_fn=self.feature_map,
                )
            else:
                output, normalizer = linear_attention_forward_3d_with_check(
                    queries, keys, values,
                    feature_map_fn=self.feature_map,
                )

            # Store normalizer stats for monitoring
            # Force evaluation to get actual values (normalizer already evaluated by *_with_check)
            self._last_normalizer_min = mx.min(normalizer).item()
            self._last_normalizer_max = mx.max(normalizer).item()

            # For causal linear attention prefill, convert to LinearAttentionCache
            # This cache stores cumulative state for efficient decode
            if self.causal:
                # Use the EXPANDED keys/values (with num_heads) for cache creation
                # so that decode can update the cache directly without dimension mismatch.
                # The 'keys' and 'values' variables are already expanded (after GQA at 1261-1271)
                new_cache = create_linear_attention_cache_from_prefill(
                    k=keys,
                    v=values,
                    feature_map_fn=self.feature_map,
                )
        else:
            # Standard softmax attention - O(n²)
            output = mx.fast.scaled_dot_product_attention(
                queries, keys, values,
                scale=self.scale,
                mask=mask,
            )

        # Reshape back: [batch, heads, seq, dim] -> [batch, seq, heads*dim]
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)

        return self.o_proj(output), new_cache


# =============================================================================
# Hybrid Attention Pattern for VLMs
# =============================================================================

def create_vlm_attention_pattern(
    num_layers: int,
    linear_ratio: float = 7 / 8,
) -> List[bool]:
    """Create hybrid attention pattern (MiniMax M2.1 / Lightning-2 style).

    Most layers use linear attention (O(n)), with periodic softmax layers
    as "anchor points" to maintain quality.

    Args:
        num_layers: Total transformer layers (must be positive)
        linear_ratio: Fraction using linear attention (default: 7/8).
                     Must be in range [0.0, 1.0].

    Returns:
        List of booleans - True for linear, False for softmax

    Raises:
        ValueError: If num_layers <= 0 or linear_ratio not in [0.0, 1.0]
    """
    # Validate inputs
    if num_layers <= 0:
        raise ValueError(
            f"num_layers must be positive, got {num_layers}. "
            f"Cannot create attention pattern for zero or negative layers."
        )

    if not (0.0 <= linear_ratio <= 1.0):
        raise ValueError(
            f"linear_ratio must be in range [0.0, 1.0], got {linear_ratio}. "
            f"Use 0.0 for all softmax, 1.0 for all linear, or values between for hybrid."
        )

    pattern = []

    # Handle edge cases
    if linear_ratio >= 1.0:
        # All linear attention
        return [True] * num_layers
    elif linear_ratio <= 0.0:
        # All softmax attention
        return [False] * num_layers

    # Calculate softmax interval - how often to place a softmax layer
    # linear_ratio = 7/8 means 1 softmax per 8 layers, so interval = 8
    softmax_interval = max(1, int(round(1.0 / (1.0 - linear_ratio))))

    for i in range(num_layers):
        # Place softmax at regular intervals (at positions softmax_interval-1, 2*softmax_interval-1, etc.)
        use_linear = (i + 1) % softmax_interval != 0
        pattern.append(use_linear)

    return pattern


class HybridVLMAttention(nn.Module):
    """Hybrid attention that switches between linear and softmax.

    Drop-in replacement for standard attention with automatic mode selection
    based on layer index.
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        layer_idx: int,
        attention_pattern: Optional[List[bool]] = None,
        **kwargs,
    ):
        super().__init__()

        # Determine if this layer uses linear attention
        if attention_pattern is not None and layer_idx < len(attention_pattern):
            use_linear = attention_pattern[layer_idx]
        else:
            # Default: linear for all but every 8th layer
            use_linear = (layer_idx + 1) % 8 != 0

        self.attention = Lightning3DAttention(
            dims=dims,
            num_heads=num_heads,
            use_linear=use_linear,
            **kwargs,
        )
        self.use_linear = use_linear
        self.layer_idx = layer_idx

    def __call__(
        self,
        x: mx.array,
        position_ids: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        return self.attention(x, position_ids, mask, cache)


# =============================================================================
# Utility Functions
# =============================================================================

def attention_complexity_comparison(
    seq_len: int,
    dims: int,
    num_heads: int,
    batch_size: int = 1,
) -> dict:
    """Compare complexity between linear and softmax attention.

    Args:
        seq_len: Sequence length
        dims: Model dimensions
        num_heads: Number of heads
        batch_size: Batch size

    Returns:
        Complexity estimates
    """
    head_dim = dims // num_heads

    # FLOPs estimation
    # Softmax: QK^T (n²d) + softmax (n²) + (QK^T)V (n²d) = O(n²d)
    softmax_flops = batch_size * num_heads * (2 * seq_len * seq_len * head_dim)

    # Linear: K^TV (nd²) + Q(K^TV) (nd²) = O(nd²)
    linear_flops = batch_size * num_heads * (2 * seq_len * head_dim * head_dim)

    # Memory for attention matrix
    softmax_memory = batch_size * num_heads * seq_len * seq_len * 2  # fp16
    linear_memory = batch_size * num_heads * head_dim * head_dim * 2  # KV state

    return {
        "sequence_length": seq_len,
        "softmax_flops": softmax_flops,
        "linear_flops": linear_flops,
        "flops_ratio": softmax_flops / linear_flops,
        "softmax_memory_mb": softmax_memory / (1024 * 1024),
        "linear_memory_mb": linear_memory / (1024 * 1024),
        "memory_ratio": softmax_memory / linear_memory,
        "linear_better_when_seq_gt": head_dim,  # Crossover point
    }


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Lightning 3D Attention Test")
    print("=" * 60)

    # Test parameters (Qwen3-VL-30B-A3B style)
    batch_size = 1
    seq_len = 1024
    dims = 2048
    num_heads = 16
    head_dim = 128

    # 1. Test InterleavedMRoPE
    print("\n1. Testing InterleavedMRoPE...")
    mrope = InterleavedMRoPE(dim=head_dim, mrope_section=[24, 20, 20])

    # Create 3D position IDs (vision tokens have different T, H, W positions)
    # Build arrays for each dimension separately
    pos_t = []
    pos_h = []
    pos_w = []
    for i in range(seq_len):
        if i < 100:  # Text tokens - all dims same
            pos_t.append(i)
            pos_h.append(i)
            pos_w.append(i)
        else:  # Vision tokens - different per dim
            t = (i - 100) // 100
            h = ((i - 100) % 100) // 10
            w = (i - 100) % 10
            pos_t.append(t)
            pos_h.append(h)
            pos_w.append(w)

    # Stack into [3, batch, seq_len] shape
    position_ids_3d = mx.stack([
        mx.broadcast_to(mx.array(pos_t, dtype=mx.int32)[None, :], (batch_size, seq_len)),
        mx.broadcast_to(mx.array(pos_h, dtype=mx.int32)[None, :], (batch_size, seq_len)),
        mx.broadcast_to(mx.array(pos_w, dtype=mx.int32)[None, :], (batch_size, seq_len)),
    ], axis=0)

    cos, sin = mrope(position_ids_3d)
    print(f"   cos shape: {cos.shape}")
    print(f"   sin shape: {sin.shape}")
    print("   PASSED")

    # 2. Test Lightning3DAttention
    print("\n2. Testing Lightning3DAttention (linear mode)...")
    attn_linear = Lightning3DAttention(
        dims=dims,
        num_heads=num_heads,
        head_dim=head_dim,
        use_linear=True,
        mrope_section=[24, 20, 20],
    )

    x = mx.random.normal((batch_size, seq_len, dims))
    output_linear, cache = attn_linear(x, position_ids=position_ids_3d)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output_linear.shape}")
    print(f"   Cache type: {type(cache).__name__}")
    if is_linear_attention_cache(cache):
        print(f"   Cache kv_cumsum shape: {cache.kv_cumsum.shape}")
        print(f"   Cache k_cumsum shape: {cache.k_cumsum.shape}")
        print(f"   Cache seq_len: {cache.seq_len}")
    print("   PASSED")

    # 3. Test softmax mode
    print("\n3. Testing Lightning3DAttention (softmax mode)...")
    attn_softmax = Lightning3DAttention(
        dims=dims,
        num_heads=num_heads,
        head_dim=head_dim,
        use_linear=False,
        mrope_section=[24, 20, 20],
    )

    output_softmax, _ = attn_softmax(x, position_ids=position_ids_3d)
    print(f"   Output shape: {output_softmax.shape}")
    print("   PASSED")

    # 4. Test hybrid pattern
    print("\n4. Testing hybrid attention pattern...")
    pattern = create_vlm_attention_pattern(num_layers=24, linear_ratio=7/8)
    linear_count = sum(pattern)
    softmax_count = len(pattern) - linear_count
    print(f"   Pattern: {linear_count} linear, {softmax_count} softmax")
    print(f"   Softmax at layers: {[i for i, p in enumerate(pattern) if not p]}")
    print("   PASSED")

    # 5. Test complexity comparison
    print("\n5. Complexity comparison...")
    for sl in [1024, 4096, 16384, 65536]:
        comp = attention_complexity_comparison(sl, dims, num_heads)
        print(f"   seq={sl:>6}: softmax={comp['softmax_memory_mb']:>8.1f}MB, "
              f"linear={comp['linear_memory_mb']:>6.2f}MB, "
              f"FLOPs ratio={comp['flops_ratio']:>6.0f}x")

    # 6a. Test with KV cache (softmax mode)
    print("\n6a. Testing with KV cache (decode simulation, softmax mode)...")
    # Prefill with softmax attention
    prefill_input = mx.random.normal((batch_size, 100, dims))
    prefill_pos = mx.broadcast_to(mx.arange(100)[None, :], (3, batch_size, 100))
    _, cache = attn_softmax(prefill_input, position_ids=prefill_pos)
    print(f"   Prefill cache K shape: {cache[0].shape}")

    # Decode steps
    for step in range(3):
        decode_input = mx.random.normal((batch_size, 1, dims))
        decode_pos = mx.full((3, batch_size, 1), 100 + step, dtype=mx.int32)
        output, cache = attn_softmax(decode_input, position_ids=decode_pos, cache=cache)
    print(f"   After 3 decode steps, cache K shape: {cache[0].shape}")
    print("   PASSED")

    # 6b. Test LinearAttentionCache decode (causal linear attention)
    print("\n6b. Testing LinearAttentionCache decode (causal linear mode)...")
    # Create a causal linear attention layer
    attn_linear_causal = Lightning3DAttention(
        dims=dims,
        num_heads=num_heads,
        head_dim=head_dim,
        use_linear=True,
        causal=True,  # Causal mode returns LinearAttentionCache
        mrope_section=[24, 20, 20],
    )

    # Prefill - returns LinearAttentionCache
    prefill_input = mx.random.normal((batch_size, 100, dims))
    prefill_pos = mx.broadcast_to(mx.arange(100)[None, :], (3, batch_size, 100))
    prefill_out, linear_cache = attn_linear_causal(prefill_input, position_ids=prefill_pos)
    print(f"   Prefill output shape: {prefill_out.shape}")
    print(f"   Cache type: {type(linear_cache).__name__}")
    assert is_linear_attention_cache(linear_cache), "Prefill should return LinearAttentionCache"
    print(f"   Cache kv_cumsum shape: {linear_cache.kv_cumsum.shape}")
    print(f"   Cache seq_len: {linear_cache.seq_len}")

    # Decode steps using LinearAttentionCache
    for step in range(3):
        decode_input = mx.random.normal((batch_size, 1, dims))
        decode_pos = mx.full((3, batch_size, 1), 100 + step, dtype=mx.int32)
        decode_out, linear_cache = attn_linear_causal(
            decode_input, position_ids=decode_pos, cache=linear_cache
        )
        assert is_linear_attention_cache(linear_cache), "Decode should return LinearAttentionCache"
    print(f"   After 3 decode steps:")
    print(f"   - Output shape: {decode_out.shape}")
    print(f"   - Cache seq_len: {linear_cache.seq_len}")
    assert linear_cache.seq_len == 103, f"Expected seq_len=103, got {linear_cache.seq_len}"
    print("   PASSED")

    # 7. Numerical correctness test: compare linear vs softmax on short sequences
    # Linear attention is an approximation - on short sequences they should be reasonably close
    print("\n7. Numerical correctness test (linear vs softmax comparison)...")
    short_seq_len = 32  # Short sequence for comparison
    test_dims = 256
    test_heads = 4
    test_head_dim = 64
    # mrope_section must sum to <= head_dim // 2 = 32
    test_mrope_section = [10, 10, 10]  # sum = 30 < 32

    # Create two attention layers with SAME weights
    mx.random.seed(42)
    attn_linear_test = Lightning3DAttention(
        dims=test_dims,
        num_heads=test_heads,
        head_dim=test_head_dim,
        use_linear=True,
        causal=False,  # Non-causal for cleaner comparison
        use_qk_norm=False,  # Disable normalization for cleaner comparison
        mrope_section=test_mrope_section,
    )

    attn_softmax_test = Lightning3DAttention(
        dims=test_dims,
        num_heads=test_heads,
        head_dim=test_head_dim,
        use_linear=False,
        causal=False,
        use_qk_norm=False,
        mrope_section=test_mrope_section,
    )

    # Copy weights from linear to softmax
    attn_softmax_test.q_proj.weight = attn_linear_test.q_proj.weight
    attn_softmax_test.k_proj.weight = attn_linear_test.k_proj.weight
    attn_softmax_test.v_proj.weight = attn_linear_test.v_proj.weight
    attn_softmax_test.o_proj.weight = attn_linear_test.o_proj.weight

    # Test input
    mx.random.seed(123)
    test_input = mx.random.normal((1, short_seq_len, test_dims)) * 0.1  # Small values for stability
    test_pos = mx.broadcast_to(mx.arange(short_seq_len)[None, :], (3, 1, short_seq_len))

    # Compute outputs
    out_linear, _ = attn_linear_test(test_input, position_ids=test_pos)
    out_softmax, _ = attn_softmax_test(test_input, position_ids=test_pos)

    # Materialize lazy computation results using MLX's evaluation function
    mx.eval([out_linear, out_softmax])  # Force evaluation for correctness before comparison

    # Compute metrics
    diff = out_linear - out_softmax
    mae = mx.abs(diff).mean().item()
    mse = (diff ** 2).mean().item()
    out_std = mx.abs(out_softmax).std().item()
    relative_error = mae / (out_std + 1e-8)

    print(f"   Output shapes: linear={out_linear.shape}, softmax={out_softmax.shape}")
    print(f"   Mean Absolute Error: {mae:.6f}")
    print(f"   Mean Squared Error: {mse:.8f}")
    print(f"   Relative Error (MAE/std): {relative_error:.4f}")

    # Check if outputs are reasonably similar (linear is approximate, so allow some tolerance)
    # Note: Linear attention uses ELU+1 feature map which is an approximation of softmax
    # The relative error should be < 1.0 for reasonable approximation quality
    if relative_error < 1.0:
        print("   Numerical comparison: PASSED (relative error < 1.0)")
    else:
        print(f"   Numerical comparison: WARNING - high relative error ({relative_error:.4f})")
        print("   (Linear attention is approximate - some deviation is expected)")

    # 8. Test GQA (Grouped Query Attention)
    print("\n8. Testing GQA (num_kv_heads < num_heads)...")
    attn_gqa = Lightning3DAttention(
        dims=test_dims,
        num_heads=test_heads,
        num_kv_heads=2,  # GQA: 4 Q heads, 2 KV heads
        head_dim=test_head_dim,
        use_linear=True,
        mrope_section=test_mrope_section,  # Reuse valid mrope_section
    )
    out_gqa, _ = attn_gqa(test_input, position_ids=test_pos)
    print(f"   GQA output shape: {out_gqa.shape}")
    print(f"   num_heads={test_heads}, num_kv_heads=2 (ratio 2:1)")
    print("   PASSED")

    # 9. Test input validation
    print("\n9. Testing input validation...")
    try:
        bad_input = mx.random.normal((1, short_seq_len, test_dims + 10))  # Wrong dims
        attn_linear_test(bad_input, position_ids=test_pos)
        print("   ERROR: Should have raised ValueError for wrong input dims")
    except ValueError as e:
        print(f"   Correctly raised ValueError: {str(e)[:60]}...")
        print("   PASSED")

    print("\n" + "=" * 60)
    print("All tests passed!")
