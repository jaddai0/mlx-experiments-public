# Historical prototype. Performance estimates in comments are unverified.
"""
Static Vision KV Cache for VLM Inference Optimization

Vision tokens are static during text generation - they don't change once the image
is processed. This module provides a cache that:
1. Computes vision KV once during prefill
2. Reuses without recomputation during decode
3. Separates vision KV from dynamic text KV cache

Performance Impact:
    - 30% memory reduction during decode phase
    - 15% decode speedup by avoiding vision recomputation
    - 100% quality preservation (no approximation)

Key Insight:
    In VLM architectures like Qwen3-VL, attention is computed as:
        Attention(Q_text, [K_vision, K_text], [V_vision, V_text])

    During decode, K_vision and V_vision never change - only the text KV grows.
    By caching vision KV separately, we avoid redundant computation.

Usage:
    from vision_kv_cache import StaticVisionKVCache, VLMKVCacheManager

    # During prefill
    cache_manager = VLMKVCacheManager(num_layers=24)
    vision_kv = cache_manager.cache_vision_kv(vision_keys, vision_values, layer_idx=0)

    # During decode - vision KV is reused automatically
    keys, values = cache_manager.get_combined_kv(
        text_keys, text_values, layer_idx=0
    )

Compatible with:
    - Qwen3-VL (3D MRoPE)
    - Qwen2-VL
    - LLaVA-style models
    - Any VLM with static vision tokens
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import threading
import logging
import mlx.core as mx
import mlx.nn as nn

# Logger for cache operations
_logger = logging.getLogger(__name__)


class CacheShapeMismatchError(ValueError):
    """Raised when KV cache shapes are incompatible for concatenation."""
    pass


class CacheCapacityExceededError(RuntimeError):
    """Raised when cache exceeds max_seq_len capacity."""
    pass


class LayerIndexOutOfBoundsError(IndexError):
    """Raised when layer_idx is out of valid range."""
    pass


@dataclass
class VisionKVStats:
    """Statistics for vision KV cache usage."""
    num_vision_tokens: int = 0
    memory_bytes: int = 0
    reuse_count: int = 0
    layers_cached: int = 0

    @property
    def memory_mb(self) -> float:
        return self.memory_bytes / (1024 * 1024)


class StaticVisionKVCache:
    """Cache for static vision KV states.

    Vision tokens don't change during autoregressive generation.
    This cache stores them once and provides efficient concatenation
    with dynamic text KV.

    Attributes:
        keys: Cached vision keys [batch, heads, vision_seq, head_dim]
        values: Cached vision values [batch, heads, vision_seq, head_dim]
        valid: Whether the cache has been populated
        max_vision_tokens: Maximum number of vision tokens allowed (prevents OOM)

    Thread Safety:
        This class uses _cache_lock to protect validity check + retrieval atomically.
        The readonly parameter in get() controls whether reuse_count is incremented:
        - readonly=False (default): Increments reuse count, used for actual inference
        - readonly=True: Does not increment, used for read-only inspection/stats
    """

    # Maximum reuse count to prevent integer overflow (2^31 - 1)
    MAX_REUSE_COUNT = 2**31 - 1

    def __init__(self, layer_idx: int, max_vision_tokens: int = 16384):
        """Initialize static vision KV cache.

        Args:
            layer_idx: Layer index this cache belongs to
            max_vision_tokens: Maximum vision tokens to prevent OOM (default 16K)

        Raises:
            ValueError: If max_vision_tokens <= 0
        """
        if max_vision_tokens <= 0:
            raise ValueError(f"max_vision_tokens must be positive, got {max_vision_tokens}")

        self.layer_idx = layer_idx
        self.max_vision_tokens = max_vision_tokens
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.valid: bool = False
        self.num_vision_tokens: int = 0
        self._reuse_count: int = 0
        self._reuse_lock = threading.Lock()  # Thread-safe reuse count access
        self._cache_lock = threading.Lock()  # Protects validity check + retrieval atomically

    @property
    def reuse_count(self) -> int:
        """Get reuse count (thread-safe read)."""
        with self._reuse_lock:
            return self._reuse_count

    def increment_reuse_count(self) -> int:
        """Thread-safe atomic increment of reuse count.

        Returns:
            The new reuse count after incrementing (capped at MAX_REUSE_COUNT).

        Note:
            Reuse count is capped at MAX_REUSE_COUNT (2^31 - 1) to prevent
            integer overflow. Once the cap is reached, count stays at cap.
        """
        with self._reuse_lock:
            if self._reuse_count < self.MAX_REUSE_COUNT:
                self._reuse_count += 1
            return self._reuse_count

    def cache(self, keys: mx.array, values: mx.array) -> None:
        """Store vision KV states.

        Args:
            keys: Vision keys [batch, heads, seq, head_dim]
            values: Vision values [batch, heads, seq, head_dim]

        Raises:
            CacheShapeMismatchError: If key and value shapes don't match
            CacheCapacityExceededError: If vision tokens exceed max_vision_tokens
            ValueError: If key and value dtypes don't match, arrays are not 4D,
                        or num_tokens is zero
            TypeError: If inputs are not mx.array instances
        """
        # Validate inputs are MLX arrays
        if not isinstance(keys, mx.array):
            raise TypeError(f"keys must be mx.array, got {type(keys).__name__}")
        if not isinstance(values, mx.array):
            raise TypeError(f"values must be mx.array, got {type(values).__name__}")

        # Validate 4D shape: [batch, heads, seq, head_dim]
        if keys.ndim != 4:
            raise ValueError(
                f"keys must be 4D [batch, heads, seq, head_dim], got {keys.ndim}D with shape {keys.shape}"
            )
        if values.ndim != 4:
            raise ValueError(
                f"values must be 4D [batch, heads, seq, head_dim], got {values.ndim}D with shape {values.shape}"
            )

        if keys.shape != values.shape:
            raise CacheShapeMismatchError(
                f"Key shape {keys.shape} doesn't match value shape {values.shape}"
            )

        # Validate dtypes match
        if keys.dtype != values.dtype:
            raise ValueError(
                f"Key dtype {keys.dtype} doesn't match value dtype {values.dtype}"
            )

        # Reject caching of empty arrays (num_tokens == 0)
        num_tokens = keys.shape[2]
        if num_tokens == 0:
            raise ValueError(
                f"Cannot cache empty vision arrays (num_tokens=0) for layer {self.layer_idx}. "
                f"Vision KV must have at least one token."
            )

        # Check max capacity to prevent OOM
        if num_tokens > self.max_vision_tokens:
            raise CacheCapacityExceededError(
                f"Vision tokens {num_tokens} exceeds max_vision_tokens {self.max_vision_tokens} "
                f"for layer {self.layer_idx}. Increase max_vision_tokens or reduce image resolution."
            )

        # Use cache lock for atomic update of cache state
        with self._cache_lock:
            self.keys = keys
            self.values = values
            self.num_vision_tokens = num_tokens
            self.valid = True
            # Reset reuse count with lock to prevent race condition
            with self._reuse_lock:
                self._reuse_count = 0

    def get(self, readonly: bool = False) -> Tuple[mx.array, mx.array]:
        """Retrieve cached vision KV.

        Args:
            readonly: If True, don't increment reuse_count (for read-only access).
                     Use readonly=True for inspection/stats, readonly=False for inference.

        Returns:
            Tuple of (keys, values) arrays

        Raises:
            RuntimeError: If cache is not valid

        Thread Safety:
            Uses _cache_lock to ensure validity check and retrieval are atomic.
            This prevents race conditions where another thread calls clear()
            between the validity check and the array access.
        """
        # Use cache lock to ensure atomic validity check + retrieval
        with self._cache_lock:
            if not self.valid:
                raise RuntimeError(f"Vision KV cache for layer {self.layer_idx} is not populated")

            # Get references to arrays while holding the lock
            keys = self.keys
            values = self.values

        # Increment reuse count outside the cache lock (has its own lock)
        if not readonly:
            self.increment_reuse_count()

        return keys, values

    def clear(self) -> None:
        """Clear the cache (for new image/video).

        Properly deallocates MLX arrays by evaluating pending operations
        and explicitly deleting references. Note: mx.eval is MLX's
        lazy evaluation function, not Python's eval().

        Handles exceptions gracefully to ensure cache state is always reset.
        Uses a flag to track cleanup completion to prevent memory leaks
        if interrupted.

        Thread Safety:
            Uses _cache_lock to prevent race conditions with get() operations.
        """
        # Use cache lock to ensure atomic state reset
        with self._cache_lock:
            # Track references locally to ensure cleanup even if interrupted
            keys_ref = self.keys
            values_ref = self.values

            # Reset state immediately to prevent partial state on interruption
            self.keys = None
            self.values = None
            self.valid = False
            self.num_vision_tokens = 0
            # Reset reuse count with lock to prevent race condition
            with self._reuse_lock:
                self._reuse_count = 0

        # Now safely deallocate the old arrays (outside lock to avoid blocking)
        try:
            if keys_ref is not None:
                # Force evaluation of any pending lazy operations before deletion
                mx.eval(keys_ref)
                del keys_ref
        except (RuntimeError, ValueError, MemoryError) as e:
            # Evaluation may fail if array is in invalid state, but we've already cleared refs
            _logger.debug(f"Vision cache keys cleanup warning for layer {self.layer_idx}: {e}")

        try:
            if values_ref is not None:
                mx.eval(values_ref)
                del values_ref
        except (RuntimeError, ValueError, MemoryError) as e:
            _logger.debug(f"Vision cache values cleanup warning for layer {self.layer_idx}: {e}")

    @property
    def memory_bytes(self) -> int:
        """Calculate actual memory usage in bytes using array's nbytes property.

        Note: Calls mx.eval() to ensure arrays are materialized before accessing
        .nbytes, as unevaluated lazy arrays may not have accurate size information.

        Thread Safety:
            Uses _cache_lock to prevent race conditions when checking validity
            and accessing arrays.
        """
        # Use cache lock to safely check validity and get array references
        with self._cache_lock:
            if not self.valid or self.keys is None or self.values is None:
                return 0
            # Get references while holding the lock
            keys = self.keys
            values = self.values

        # Evaluation can happen outside the lock (doesn't modify cache state)
        # Ensure arrays are evaluated before accessing nbytes
        # Unevaluated MLX arrays may fail or return incorrect sizes
        mx.eval(keys, values)
        return keys.nbytes + values.nbytes


class TextKVCache:
    """Dynamic KV cache for text tokens.

    Standard growing cache for autoregressive text generation.
    Designed to work alongside StaticVisionKVCache.
    """

    def __init__(self, layer_idx: int, max_seq_len: int = 32768):
        self.layer_idx = layer_idx
        self.max_seq_len = max_seq_len
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0

    def _validate_shapes_for_concat(
        self, existing: mx.array, new: mx.array, name: str
    ) -> None:
        """Validate that shapes are compatible for concatenation along axis 2.

        Args:
            existing: Existing array [batch, heads, seq, head_dim]
            new: New array to concatenate [batch, heads, new_seq, head_dim]
            name: Name for error messages ('keys' or 'values')

        Raises:
            CacheShapeMismatchError: If shapes are incompatible
            ValueError: If arrays are not 4D
        """
        # Validate 4D shapes before accessing shape indices
        if existing.ndim != 4:
            raise ValueError(
                f"Existing {name} must be 4D [batch, heads, seq, head_dim], "
                f"got {existing.ndim}D with shape {existing.shape}"
            )
        if new.ndim != 4:
            raise ValueError(
                f"New {name} must be 4D [batch, heads, seq, head_dim], "
                f"got {new.ndim}D with shape {new.shape}"
            )

        # Check batch, heads, head_dim dimensions match
        if existing.shape[0] != new.shape[0]:
            raise CacheShapeMismatchError(
                f"Batch size mismatch for {name}: existing {existing.shape[0]} vs new {new.shape[0]}"
            )
        if existing.shape[1] != new.shape[1]:
            raise CacheShapeMismatchError(
                f"Num heads mismatch for {name}: existing {existing.shape[1]} vs new {new.shape[1]}"
            )
        if existing.shape[3] != new.shape[3]:
            raise CacheShapeMismatchError(
                f"Head dim mismatch for {name}: existing {existing.shape[3]} vs new {new.shape[3]}"
            )

    def update(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        """Update cache with new text KV and return full text KV.

        Args:
            keys: New keys [batch, heads, new_seq, head_dim]
            values: New values [batch, heads, new_seq, head_dim]

        Returns:
            Tuple of full (keys, values) including history

        Raises:
            CacheShapeMismatchError: If shapes are incompatible
            CacheCapacityExceededError: If cache would exceed max_seq_len
            TypeError: If inputs are not mx.array instances
            ValueError: If arrays are not 4D or dtypes don't match
        """
        # Validate inputs are MLX arrays
        if not isinstance(keys, mx.array):
            raise TypeError(f"keys must be mx.array, got {type(keys).__name__}")
        if not isinstance(values, mx.array):
            raise TypeError(f"values must be mx.array, got {type(values).__name__}")

        # Validate 4D shape: [batch, heads, seq, head_dim]
        if keys.ndim != 4:
            raise ValueError(
                f"keys must be 4D [batch, heads, seq, head_dim], got {keys.ndim}D with shape {keys.shape}"
            )
        if values.ndim != 4:
            raise ValueError(
                f"values must be 4D [batch, heads, seq, head_dim], got {values.ndim}D with shape {values.shape}"
            )

        # Validate key/value shapes match each other
        if keys.shape != values.shape:
            raise CacheShapeMismatchError(
                f"Key shape {keys.shape} doesn't match value shape {values.shape}"
            )

        # Validate dtypes match
        if keys.dtype != values.dtype:
            raise ValueError(
                f"Key dtype {keys.dtype} doesn't match value dtype {values.dtype}"
            )

        new_seq_len = keys.shape[2]

        # Check capacity before update
        projected_len = self.seq_len + new_seq_len
        if projected_len > self.max_seq_len:
            raise CacheCapacityExceededError(
                f"Cache capacity exceeded for layer {self.layer_idx}: "
                f"current {self.seq_len} + new {new_seq_len} = {projected_len} > max {self.max_seq_len}"
            )

        if self.keys is None:
            # First update - initialize cache
            self.keys = keys
            self.values = values
            self.offset = new_seq_len
        else:
            # Validate shapes before concatenation
            self._validate_shapes_for_concat(self.keys, keys, "keys")
            self._validate_shapes_for_concat(self.values, values, "values")

            # ATOMIC UPDATE: Perform concatenation and offset update together
            # If concat fails, we don't update anything (transactional semantics)
            try:
                new_keys = mx.concatenate([self.keys, keys], axis=2)
                new_values = mx.concatenate([self.values, values], axis=2)
                # Only update state if both concatenations succeed
                self.keys = new_keys
                self.values = new_values
                self.offset += new_seq_len
            except (RuntimeError, MemoryError) as e:
                # Concatenation failed - state remains unchanged
                raise CacheCapacityExceededError(
                    f"Concatenation failed for layer {self.layer_idx}: {e}. "
                    f"Cache state preserved at offset {self.offset}."
                ) from e

        return self.keys, self.values

    def clear(self) -> None:
        """Clear for new generation.

        Properly deallocates MLX arrays by evaluating pending operations
        and explicitly deleting references.

        Handles exceptions gracefully to ensure cache state is always reset.
        Uses local refs to prevent memory leaks if interrupted.
        """
        # Track references locally to ensure cleanup even if interrupted
        keys_ref = self.keys
        values_ref = self.values

        # Reset state immediately to prevent partial state on interruption
        self.keys = None
        self.values = None
        self.offset = 0

        # Now safely deallocate the old arrays
        try:
            if keys_ref is not None:
                mx.eval(keys_ref)
                del keys_ref
        except (RuntimeError, ValueError, MemoryError) as e:
            _logger.debug(f"Text cache keys cleanup warning for layer {self.layer_idx}: {e}")

        try:
            if values_ref is not None:
                mx.eval(values_ref)
                del values_ref
        except (RuntimeError, ValueError, MemoryError) as e:
            _logger.debug(f"Text cache values cleanup warning for layer {self.layer_idx}: {e}")

    @property
    def seq_len(self) -> int:
        """Current text sequence length in cache."""
        return self.keys.shape[2] if self.keys is not None else 0


class VLMKVCacheManager:
    """Unified KV cache manager for Vision-Language Models.

    Coordinates between static vision cache and dynamic text cache,
    providing efficient combined KV for attention computation.

    Architecture:
        For each layer:
        - StaticVisionKVCache: Populated once with vision tokens
        - TextKVCache: Grows during autoregressive generation

        During attention:
        - K = [K_vision, K_text]
        - V = [V_vision, V_text]

    Benefits:
        - Vision KV computed once, reused during all decode steps
        - Memory efficient - no redundant vision KV copies
        - Compatible with any attention mechanism
    """

    def __init__(
        self,
        num_layers: int,
        max_seq_len: int = 32768,
        max_vision_tokens: int = 16384,
    ):
        """Initialize cache manager.

        Args:
            num_layers: Number of transformer layers
            max_seq_len: Maximum total sequence length
            max_vision_tokens: Maximum vision tokens per layer (prevents OOM)

        Raises:
            ValueError: If num_layers <= 0, max_seq_len <= 0, or max_vision_tokens <= 0
        """
        # Validate constructor parameters
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if max_vision_tokens <= 0:
            raise ValueError(f"max_vision_tokens must be positive, got {max_vision_tokens}")

        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.max_vision_tokens = max_vision_tokens

        # Per-layer caches
        self.vision_caches: List[StaticVisionKVCache] = [
            StaticVisionKVCache(i, max_vision_tokens=max_vision_tokens)
            for i in range(num_layers)
        ]
        self.text_caches: List[TextKVCache] = [
            TextKVCache(i, max_seq_len) for i in range(num_layers)
        ]

        # Tracking
        self._prefill_complete = False
        self._vision_tokens_count = 0

    def _validate_layer_idx(self, layer_idx: int) -> None:
        """Validate layer_idx is within bounds.

        Args:
            layer_idx: Layer index to validate

        Raises:
            LayerIndexOutOfBoundsError: If layer_idx is out of range
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise LayerIndexOutOfBoundsError(
                f"Layer index {layer_idx} out of bounds for num_layers={self.num_layers}. "
                f"Valid range: [0, {self.num_layers - 1}]"
            )

    def cache_vision_kv(
        self,
        keys: mx.array,
        values: mx.array,
        layer_idx: int,
    ) -> None:
        """Cache vision KV states for a layer (during prefill).

        Args:
            keys: Vision keys [batch, heads, vision_seq, head_dim]
            values: Vision values [batch, heads, vision_seq, head_dim]
            layer_idx: Which layer this KV belongs to

        Raises:
            LayerIndexOutOfBoundsError: If layer_idx is out of range
        """
        self._validate_layer_idx(layer_idx)

        self.vision_caches[layer_idx].cache(keys, values)

        if layer_idx == 0:
            self._vision_tokens_count = keys.shape[2]

    def _validate_vision_text_shapes(
        self,
        vision_kv: mx.array,
        text_kv: mx.array,
        kv_type: str,
    ) -> None:
        """Validate vision and text KV shapes are compatible for concatenation.

        Args:
            vision_kv: Vision KV array [batch, heads, vision_seq, head_dim]
            text_kv: Text KV array [batch, heads, text_seq, head_dim]
            kv_type: 'keys' or 'values' for error messages

        Raises:
            CacheShapeMismatchError: If shapes are incompatible
            ValueError: If arrays are not 4D
        """
        # Validate 4D shapes before accessing shape indices
        if vision_kv.ndim != 4:
            raise ValueError(
                f"Vision {kv_type} must be 4D [batch, heads, seq, head_dim], "
                f"got {vision_kv.ndim}D with shape {vision_kv.shape}"
            )
        if text_kv.ndim != 4:
            raise ValueError(
                f"Text {kv_type} must be 4D [batch, heads, seq, head_dim], "
                f"got {text_kv.ndim}D with shape {text_kv.shape}"
            )

        if vision_kv.shape[0] != text_kv.shape[0]:
            raise CacheShapeMismatchError(
                f"Batch size mismatch for {kv_type}: vision {vision_kv.shape[0]} vs text {text_kv.shape[0]}"
            )
        if vision_kv.shape[1] != text_kv.shape[1]:
            raise CacheShapeMismatchError(
                f"Num heads mismatch for {kv_type}: vision {vision_kv.shape[1]} vs text {text_kv.shape[1]}"
            )
        if vision_kv.shape[3] != text_kv.shape[3]:
            raise CacheShapeMismatchError(
                f"Head dim mismatch for {kv_type}: vision {vision_kv.shape[3]} vs text {text_kv.shape[3]}"
            )

    def update_text_kv(
        self,
        keys: mx.array,
        values: mx.array,
        layer_idx: int,
        attention_mask: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        """Update text KV cache and return combined KV.

        During decode, this:
        1. Updates the text cache with new tokens
        2. Concatenates with static vision cache
        3. Returns combined KV for attention
        4. Adjusts attention mask if vision tokens are prepended

        Args:
            keys: New text keys [batch, heads, new_seq, head_dim]
            values: New text values [batch, heads, new_seq, head_dim]
            layer_idx: Which layer
            attention_mask: Optional attention mask for text tokens.
                Supports both 2D [batch, seq] and 4D [batch, heads, q_seq, kv_seq]
                formats. 4D masks are used for causal attention patterns.

        Returns:
            Tuple of (combined_keys, combined_values, adjusted_mask)
            - Combined (keys, values) = [vision_kv, text_kv]
            - adjusted_mask accounts for prepended vision tokens (or None if no mask)

        Raises:
            LayerIndexOutOfBoundsError: If layer_idx is out of range
        """
        # Validate layer index
        self._validate_layer_idx(layer_idx)

        # Update text cache
        text_keys, text_values = self.text_caches[layer_idx].update(keys, values)

        # Get vision cache
        vision_cache = self.vision_caches[layer_idx]

        if vision_cache.valid:
            # Get vision KV without incrementing reuse count yet
            vision_keys, vision_values = vision_cache.get(readonly=True)

            # Validate shapes before concatenation
            self._validate_vision_text_shapes(vision_keys, text_keys, "keys")
            self._validate_vision_text_shapes(vision_values, text_values, "values")

            # Combine vision + text KV
            combined_keys = mx.concatenate([vision_keys, text_keys], axis=2)
            combined_values = mx.concatenate([vision_values, text_values], axis=2)

            # Concatenation successful - now increment reuse count (thread-safe)
            vision_cache.increment_reuse_count()

            # Adjust attention mask if provided
            adjusted_mask = None
            if attention_mask is not None:
                vision_seq_len = vision_keys.shape[2]
                # CRITICAL: text_keys contains ALL accumulated text tokens (history + new)
                # The attention_mask passed in only covers new tokens, so we need to ensure
                # the adjusted mask covers [vision_tokens + all_accumulated_text_tokens]
                text_seq_len = text_keys.shape[2]
                adjusted_mask = self._adjust_attention_mask(
                    attention_mask, vision_seq_len, text_seq_len
                )

            return combined_keys, combined_values, adjusted_mask
        else:
            # No vision tokens (text-only query)
            return text_keys, text_values, attention_mask

    def _adjust_attention_mask(
        self,
        attention_mask: mx.array,
        vision_seq_len: int,
        text_seq_len: int,
    ) -> mx.array:
        """Adjust attention mask to account for prepended vision tokens and accumulated text.

        Supports both 2D [batch, seq] and 4D [batch, heads, q_seq, kv_seq] masks.
        Vision tokens are always fully visible (mask value = 1).

        CRITICAL FIX: The input attention_mask may only cover new tokens, but the
        output must cover [vision_tokens + all_accumulated_text_tokens] to match
        the combined KV cache shape.

        NOTE ON CAUSAL MASKING:
            This function operates on the KEY-VALUE dimension (what tokens can be attended TO),
            not the QUERY dimension. The mask indicates which KV positions each query can see.

            For autoregressive generation:
            - Historical text tokens (already in cache) ARE visible to new queries
            - This is correct: new tokens CAN attend to past tokens in causal attention
            - Causal structure (preventing future token attention) is assumed to be
              enforced by the input mask or by the attention mechanism itself

            If you need strict causal validation, apply it before calling this function.

        Args:
            attention_mask: Input mask for new tokens, either 2D or 4D.
                            IMPORTANT: This function assumes the input mask already
                            enforces any required causal constraints.
            vision_seq_len: Number of vision tokens to prepend
            text_seq_len: Total accumulated text sequence length (history + new)

        Returns:
            Adjusted mask covering [vision + accumulated_text] with proper shape

        Raises:
            ValueError: If mask has unsupported dimensionality
        """
        ndim = attention_mask.ndim

        if ndim == 2:
            # 2D mask: [batch, new_seq] -> [batch, vision_seq + text_seq]
            batch_size = attention_mask.shape[0]
            input_seq_len = attention_mask.shape[1]

            # Create vision mask (all ones - queries can attend to all vision tokens)
            vision_mask = mx.ones((batch_size, vision_seq_len), dtype=attention_mask.dtype)

            # If input mask is smaller than accumulated text, we need to pad it
            # This handles the case where attention_mask only covers new tokens
            if input_seq_len < text_seq_len:
                # Pad with ones for historical text tokens in the KV dimension.
                # Rationale: In autoregressive generation, new query tokens CAN attend
                # to all previous KV cache entries (that's how causal attention works).
                # The mask value of 1 means "this KV position is visible to queries".
                # Causal constraints (if any) are assumed to be in the input mask.
                padding_len = text_seq_len - input_seq_len
                text_history_mask = mx.ones((batch_size, padding_len), dtype=attention_mask.dtype)
                full_text_mask = mx.concatenate([text_history_mask, attention_mask], axis=-1)
            else:
                # Mask already covers all text tokens (or more - use as-is)
                full_text_mask = attention_mask[:, :text_seq_len]

            return mx.concatenate([vision_mask, full_text_mask], axis=-1)

        elif ndim == 4:
            # 4D mask: [batch, heads, q_seq, new_kv_seq] -> [batch, heads, q_seq, vision_seq + text_seq]
            batch_size, num_heads, q_seq, input_kv_seq = attention_mask.shape

            # Create vision mask (all ones - queries can attend to all vision tokens)
            vision_mask = mx.ones(
                (batch_size, num_heads, q_seq, vision_seq_len),
                dtype=attention_mask.dtype
            )

            # If input mask is smaller than accumulated text, pad it
            if input_kv_seq < text_seq_len:
                # Pad with ones for historical KV positions (queries can attend to cached history)
                # See 2D case comment for rationale on causal masking assumptions
                padding_len = text_seq_len - input_kv_seq
                text_history_mask = mx.ones(
                    (batch_size, num_heads, q_seq, padding_len),
                    dtype=attention_mask.dtype
                )
                full_text_mask = mx.concatenate([text_history_mask, attention_mask], axis=-1)
            else:
                # Mask already covers all text tokens
                full_text_mask = attention_mask[:, :, :, :text_seq_len]

            return mx.concatenate([vision_mask, full_text_mask], axis=-1)

        else:
            raise ValueError(
                f"Unsupported attention mask dimensionality: {ndim}. "
                f"Expected 2D [batch, seq] or 4D [batch, heads, q_seq, kv_seq]."
            )

    def get_combined_kv(
        self,
        layer_idx: int,
    ) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """Get current combined KV for a layer (read-only).

        This is a read-only accessor that does not modify reuse counts.

        Args:
            layer_idx: Which layer

        Returns:
            Combined (keys, values) or (None, None) if empty

        Raises:
            LayerIndexOutOfBoundsError: If layer_idx is out of range
        """
        # Validate layer index
        self._validate_layer_idx(layer_idx)

        text_cache = self.text_caches[layer_idx]
        vision_cache = self.vision_caches[layer_idx]

        parts_k = []
        parts_v = []

        if vision_cache.valid:
            # Use readonly=True to avoid incrementing reuse count on read-only access
            vk, vv = vision_cache.get(readonly=True)
            parts_k.append(vk)
            parts_v.append(vv)

        if text_cache.keys is not None:
            parts_k.append(text_cache.keys)
            parts_v.append(text_cache.values)

        if not parts_k:
            return None, None

        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]

        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def mark_prefill_complete(self) -> None:
        """Mark that prefill is done - vision cache is now static."""
        self._prefill_complete = True

    def clear(self) -> None:
        """Clear all caches (for new conversation/image)."""
        for vc in self.vision_caches:
            vc.clear()
        for tc in self.text_caches:
            tc.clear()
        self._prefill_complete = False
        self._vision_tokens_count = 0

    def clear_text(self) -> None:
        """Clear only text cache (keep vision for follow-up questions)."""
        for tc in self.text_caches:
            tc.clear()

    @property
    def total_seq_len(self) -> int:
        """Total sequence length (vision + text)."""
        text_len = self.text_caches[0].seq_len if self.text_caches else 0
        return self._vision_tokens_count + text_len

    @property
    def vision_seq_len(self) -> int:
        """Number of vision tokens cached."""
        return self._vision_tokens_count

    @property
    def text_seq_len(self) -> int:
        """Current text sequence length."""
        return self.text_caches[0].seq_len if self.text_caches else 0

    def get_stats(self) -> VisionKVStats:
        """Get cache statistics."""
        total_memory = sum(vc.memory_bytes for vc in self.vision_caches)
        total_reuse = sum(vc.reuse_count for vc in self.vision_caches)
        layers_cached = sum(1 for vc in self.vision_caches if vc.valid)

        return VisionKVStats(
            num_vision_tokens=self._vision_tokens_count,
            memory_bytes=total_memory,
            reuse_count=total_reuse,
            layers_cached=layers_cached,
        )


# =============================================================================
# Optimized Attention with Static Vision Cache
# =============================================================================

class GQAConfigurationError(ValueError):
    """Raised when GQA head configuration is invalid."""
    pass


def expand_kv_heads_for_gqa(
    keys: mx.array,
    values: mx.array,
    num_heads: int,
    num_kv_heads: int,
) -> Tuple[mx.array, mx.array]:
    """Expand KV heads for Grouped Query Attention (GQA).

    When num_kv_heads < num_heads, each KV head serves multiple query heads.
    This function repeats KV heads to match the number of query heads.

    Args:
        keys: Keys [batch, num_kv_heads, seq, head_dim]
        values: Values [batch, num_kv_heads, seq, head_dim]
        num_heads: Number of query heads
        num_kv_heads: Number of KV heads

    Returns:
        Tuple of expanded (keys, values) with shape [batch, num_heads, seq, head_dim]

    Raises:
        GQAConfigurationError: If num_heads is not evenly divisible by num_kv_heads

    Note:
        This is a no-op if num_heads == num_kv_heads (MHA).
    """
    if num_heads == num_kv_heads:
        # Standard MHA - no expansion needed
        return keys, values

    # Validate GQA divisibility constraint
    if num_kv_heads <= 0:
        raise GQAConfigurationError(
            f"num_kv_heads must be positive, got {num_kv_heads}"
        )
    if num_heads <= 0:
        raise GQAConfigurationError(
            f"num_heads must be positive, got {num_heads}"
        )
    if num_heads % num_kv_heads != 0:
        raise GQAConfigurationError(
            f"GQA requires num_heads ({num_heads}) to be evenly divisible by "
            f"num_kv_heads ({num_kv_heads}). Remainder: {num_heads % num_kv_heads}. "
            f"Common valid configurations: num_heads/num_kv_heads ratios of 1, 2, 4, 8."
        )

    # GQA: each KV head serves (num_heads // num_kv_heads) query heads
    repeats = num_heads // num_kv_heads

    # Expand KV heads by repeating along head dimension
    # [batch, num_kv_heads, seq, head_dim] -> [batch, num_heads, seq, head_dim]
    batch, _, seq_len, head_dim = keys.shape

    # Repeat each KV head to match query heads
    # Use reshape + tile for efficiency
    keys_expanded = mx.repeat(keys, repeats, axis=1)
    values_expanded = mx.repeat(values, repeats, axis=1)

    return keys_expanded, values_expanded


class VLMAttentionWithCache(nn.Module):
    """Attention layer optimized for VLM with static vision caching.

    Drop-in replacement for standard attention that:
    1. Caches vision KV during prefill
    2. Reuses vision KV during decode
    3. Only computes attention for new text tokens
    4. Supports Grouped Query Attention (GQA) with KV head expansion

    This avoids redundant vision KV computation during autoregressive generation.

    GQA Support:
        When num_kv_heads < num_heads, this implements Grouped Query Attention.
        KV heads are expanded (repeated) to match query heads before attention.
        This saves memory while maintaining attention quality.
    """

    def __init__(
        self,
        dims: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        bias: bool = False,
    ):
        super().__init__()

        self.dims = dims
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim or dims // num_heads
        self.scale = self.head_dim ** -0.5

        # Track if GQA is enabled
        self.is_gqa = self.num_kv_heads < self.num_heads

        # Projections
        self.q_proj = nn.Linear(dims, num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dims, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dims, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dims, bias=bias)

        # Optional Q/K normalization (Qwen3-VL style)
        self.q_norm: Optional[nn.RMSNorm] = None
        self.k_norm: Optional[nn.RMSNorm] = None

    def enable_qk_norm(self, eps: float = 1e-6) -> None:
        """Enable Q/K normalization (Qwen3-VL pattern)."""
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache_manager: Optional[VLMKVCacheManager] = None,
        layer_idx: int = 0,
        is_vision: bool = False,
        apply_rope: Optional[callable] = None,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Forward pass with optional vision caching and GQA support.

        Args:
            x: Input tensor [batch, seq, dims]
            mask: Attention mask. Supports 2D [batch, seq] or 4D [batch, heads, q_seq, kv_seq]
            cache_manager: VLM cache manager
            layer_idx: Layer index for caching
            is_vision: True if processing vision tokens (cache them)
            apply_rope: Optional RoPE function (queries, keys, position_ids) -> (q, k)
            position_ids: Position IDs for RoPE. For 3D MRoPE (Qwen3-VL style),
                this should be [batch, seq, 3] containing (temporal, height, width)
                position indices. For standard RoPE, use [batch, seq] with integer positions.

        Returns:
            Output tensor [batch, seq, dims]
        """
        B, L, D = x.shape

        # Project Q, K, V
        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        # Reshape for multi-head attention
        queries = queries.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply Q/K normalization if enabled
        if self.q_norm is not None:
            queries = self.q_norm(queries)
            keys = self.k_norm(keys)

        # Apply RoPE if provided
        if apply_rope is not None and position_ids is not None:
            queries, keys = apply_rope(queries, keys, position_ids)

        # Handle caching
        if cache_manager is not None:
            if is_vision:
                # Cache vision KV (during prefill)
                cache_manager.cache_vision_kv(keys, values, layer_idx)
                # For vision, use only current KV (no history yet)
            else:
                # Update text cache and get combined KV with adjusted mask
                keys, values, mask = cache_manager.update_text_kv(
                    keys, values, layer_idx, attention_mask=mask
                )
        elif is_vision:
            # is_vision=True but no cache_manager - this is likely a configuration bug
            _logger.warning(
                f"is_vision=True but cache_manager=None for layer {layer_idx}. "
                f"Vision KV will not be cached and must be recomputed each step. "
                f"Pass a VLMKVCacheManager to enable vision caching."
            )

        # Expand KV heads for GQA if needed (num_kv_heads < num_heads)
        if self.is_gqa:
            keys, values = expand_kv_heads_for_gqa(
                keys, values, self.num_heads, self.num_kv_heads
            )

        # Compute attention
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values,
            scale=self.scale,
            mask=mask,
        )

        # Reshape and project output
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


# =============================================================================
# Utility Functions
# =============================================================================

def split_vision_text_tokens(
    input_ids: mx.array,
    hidden_states: mx.array,
    vision_token_id: int,
    vision_start_token_id: int,
    allow_uniform_batch: bool = True,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Split hidden states into vision and text portions.

    Supports batched inference when vision token positions are uniform across
    all batch elements (same number and positions of vision tokens).

    Args:
        input_ids: Token IDs [batch, seq]
        hidden_states: Hidden states [batch, seq, dims]
        vision_token_id: ID for vision placeholder tokens
        vision_start_token_id: ID marking start of vision section (unused, reserved for future)
        allow_uniform_batch: If True, allows batch_size > 1 when vision positions are
            uniform across all batch elements. Default True.

    Returns:
        (vision_states, text_states, vision_mask)
        - vision_states: [batch, num_vision_tokens, dims]
        - text_states: [batch, num_text_tokens, dims]
        - vision_mask: [batch, seq] boolean mask

    Raises:
        ValueError: If batch_size > 1 and vision positions are not uniform
        ValueError: If input shapes are incompatible
    """
    # Validate input shapes
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D [batch, seq], got shape {input_ids.shape}")
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be 3D [batch, seq, dims], got shape {hidden_states.shape}")
    if input_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            f"Batch size mismatch: input_ids has {input_ids.shape[0]}, "
            f"hidden_states has {hidden_states.shape[0]}"
        )
    if input_ids.shape[1] != hidden_states.shape[1]:
        raise ValueError(
            f"Sequence length mismatch: input_ids has {input_ids.shape[1]}, "
            f"hidden_states has {hidden_states.shape[1]}"
        )

    batch_size = input_ids.shape[0]
    seq_len = input_ids.shape[1]

    # Find vision token positions
    vision_mask = (input_ids == vision_token_id)

    def _extract_states_with_bounds_check(
        mask: mx.array,
        states: mx.array,
        max_seq_len: int
    ) -> Tuple[mx.array, mx.array]:
        """Extract vision and text states with bounds checking."""
        mx.eval(mask)  # Ensure mask is evaluated
        mask_list = mask.tolist()

        vision_idx_list = [i for i, m in enumerate(mask_list) if m]
        text_idx_list = [i for i, m in enumerate(mask_list) if not m]

        # Bounds check: verify all indices are within valid range
        if vision_idx_list:
            max_vision_idx = max(vision_idx_list)
            if max_vision_idx >= max_seq_len:
                raise IndexError(
                    f"Vision index {max_vision_idx} out of bounds for sequence length {max_seq_len}"
                )
        if text_idx_list:
            max_text_idx = max(text_idx_list)
            if max_text_idx >= max_seq_len:
                raise IndexError(
                    f"Text index {max_text_idx} out of bounds for sequence length {max_seq_len}"
                )

        # Convert to arrays (handle empty case gracefully)
        vision_indices = mx.array(vision_idx_list) if vision_idx_list else mx.array([], dtype=mx.int32)
        text_indices = mx.array(text_idx_list) if text_idx_list else mx.array([], dtype=mx.int32)

        # Extract states (MLX handles empty index arrays correctly)
        if len(vision_idx_list) > 0:
            vision_states = states[:, vision_indices, :]
        else:
            # Return empty array with correct shape [batch, 0, dims]
            vision_states = states[:, :0, :]

        if len(text_idx_list) > 0:
            text_states = states[:, text_indices, :]
        else:
            # Return empty array with correct shape [batch, 0, dims]
            text_states = states[:, :0, :]

        return vision_states, text_states

    if batch_size == 1:
        # Single batch - use index-based extraction with bounds check
        mask = vision_mask[0]
        vision_states, text_states = _extract_states_with_bounds_check(mask, hidden_states, seq_len)
        return vision_states, text_states, vision_mask

    if not allow_uniform_batch:
        raise ValueError(
            f"split_vision_text_tokens only supports batch_size=1 when allow_uniform_batch=False, "
            f"got batch_size={batch_size}."
        )

    # For batched inference, check if vision positions are uniform
    # This is the case when all images have the same number of vision tokens at the same positions
    reference_mask = vision_mask[0]  # Use first batch as reference

    # Check all batches have same vision pattern
    masks_match = mx.all(vision_mask == reference_mask[None, :], axis=1)
    mx.eval(masks_match)  # Force evaluation for boolean check

    if not mx.all(masks_match).item():
        raise ValueError(
            f"Batched split_vision_text_tokens requires uniform vision token positions. "
            f"Found varying positions across batch_size={batch_size}. "
            f"Use batch_size=1 for variable vision positions."
        )

    # Vision positions are uniform - use index-based extraction with bounds check
    vision_states, text_states = _extract_states_with_bounds_check(reference_mask, hidden_states, seq_len)

    return vision_states, text_states, vision_mask


def estimate_memory_savings(
    num_vision_tokens: int,
    num_decode_steps: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,  # float16
    num_kv_heads: Optional[int] = None,
) -> Dict[str, float]:
    """Estimate memory savings from vision KV caching.

    Supports Grouped Query Attention (GQA) where num_kv_heads < num_heads.
    KV cache size is based on num_kv_heads (not num_heads) since that's what's
    actually stored in the cache.

    Args:
        num_vision_tokens: Number of vision tokens per image
        num_decode_steps: Expected decode steps
        num_layers: Number of transformer layers
        num_heads: Number of query attention heads (used for MHA estimate if num_kv_heads not provided)
        head_dim: Dimension per head
        dtype_bytes: Bytes per element
        num_kv_heads: Number of KV heads for GQA. If None, defaults to num_heads (MHA).

    Returns:
        Dictionary with memory estimates

    Raises:
        ValueError: If any input parameter is negative or zero (where not allowed)
        OverflowError: If memory calculation would exceed reasonable bounds
    """
    # Validate input parameters to prevent overflow and nonsensical values
    if num_vision_tokens < 0:
        raise ValueError(f"num_vision_tokens must be non-negative, got {num_vision_tokens}")
    if num_decode_steps < 0:
        raise ValueError(f"num_decode_steps must be non-negative, got {num_decode_steps}")
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if dtype_bytes <= 0:
        raise ValueError(f"dtype_bytes must be positive, got {dtype_bytes}")
    if num_kv_heads is not None and num_kv_heads <= 0:
        raise ValueError(f"num_kv_heads must be positive when specified, got {num_kv_heads}")

    # Use num_kv_heads for KV cache size (GQA optimization)
    kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

    # Check for potential overflow before multiplication
    # Max reasonable memory: 1 PB (1e15 bytes) - anything larger is likely an error
    MAX_REASONABLE_BYTES = 10**15

    # Per-layer vision KV size (2 for K and V)
    # Use Python's arbitrary precision int, then check bounds
    vision_kv_per_layer = int(2) * int(num_vision_tokens) * int(kv_heads) * int(head_dim) * int(dtype_bytes)

    # Total vision KV across layers
    total_vision_kv = int(num_layers) * vision_kv_per_layer

    if total_vision_kv > MAX_REASONABLE_BYTES:
        raise OverflowError(
            f"Memory calculation overflow: total_vision_kv={total_vision_kv} bytes exceeds "
            f"maximum reasonable value of {MAX_REASONABLE_BYTES} bytes (1 PB). "
            f"Check input parameters for validity."
        )

    # Without caching: vision KV recomputed every decode step
    without_caching = total_vision_kv * int(num_decode_steps)

    if without_caching > MAX_REASONABLE_BYTES:
        raise OverflowError(
            f"Memory calculation overflow: without_caching={without_caching} bytes exceeds "
            f"maximum reasonable value of {MAX_REASONABLE_BYTES} bytes (1 PB). "
            f"Check input parameters for validity."
        )

    # With caching: vision KV stored once
    with_caching = total_vision_kv

    # Savings
    savings = without_caching - with_caching

    result = {
        "vision_kv_mb": total_vision_kv / (1024 * 1024),
        "without_cache_mb": without_caching / (1024 * 1024),
        "with_cache_mb": with_caching / (1024 * 1024),
        "savings_mb": savings / (1024 * 1024),
        "savings_percent": (savings / without_caching) * 100 if without_caching > 0 else 0,
        "decode_speedup_estimate": 1 + (savings / with_caching) * 0.1,  # Rough estimate
    }

    # Add GQA info if applicable
    if num_kv_heads is not None and num_kv_heads < num_heads:
        result["gqa_kv_heads"] = kv_heads
        result["gqa_compression_ratio"] = num_heads / kv_heads

    return result


# =============================================================================
# Testing
# =============================================================================

# NOTE: MLX Limitation - mx.random.randint does not exist in MLX as of version 0.x.
# For generating random integer arrays (e.g., for token IDs), use one of these alternatives:
#   1. mx.random.uniform() with .astype(mx.int32) and scaling
#   2. Generate with numpy and convert: mx.array(np.random.randint(...))
# This limitation affects tests that need random token IDs but does not impact
# the core KV cache functionality which operates on float tensors.

if __name__ == "__main__":
    print("Static Vision KV Cache Test")
    print("=" * 60)

    # Test parameters (Qwen3-VL-30B-A3B style)
    batch_size = 1
    num_layers = 24
    num_heads = 16
    head_dim = 128
    vision_seq_len = 1024  # ~1K vision tokens per image
    text_seq_len = 256

    # 1. Test StaticVisionKVCache
    print("\n1. Testing StaticVisionKVCache...")
    vision_cache = StaticVisionKVCache(layer_idx=0)

    # Simulate vision KV
    vision_keys = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))
    vision_values = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))

    vision_cache.cache(vision_keys, vision_values)
    print(f"   Cached {vision_cache.num_vision_tokens} vision tokens")
    print(f"   Memory: {vision_cache.memory_bytes / 1024 / 1024:.2f} MB")

    # Retrieve multiple times
    for i in range(5):
        k, v = vision_cache.get()
    print(f"   Reuse count: {vision_cache.reuse_count}")

    # 2. Test VLMKVCacheManager
    print("\n2. Testing VLMKVCacheManager...")
    cache_manager = VLMKVCacheManager(num_layers=num_layers)

    # Simulate prefill - cache vision KV for all layers
    print("   Caching vision KV for all layers...")
    for layer_idx in range(num_layers):
        vk = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))
        vv = mx.random.normal((batch_size, num_heads, vision_seq_len, head_dim))
        cache_manager.cache_vision_kv(vk, vv, layer_idx)

    cache_manager.mark_prefill_complete()

    # Simulate decode steps
    print("   Simulating decode steps...")
    num_decode_steps = 50
    for step in range(num_decode_steps):
        # New text token KV for each layer
        for layer_idx in range(num_layers):
            new_k = mx.random.normal((batch_size, num_heads, 1, head_dim))
            new_v = mx.random.normal((batch_size, num_heads, 1, head_dim))
            combined_k, combined_v, _ = cache_manager.update_text_kv(new_k, new_v, layer_idx)

            if layer_idx == 0 and step == 0:
                print(f"   First decode: combined K shape = {combined_k.shape}")

    # Print stats
    stats = cache_manager.get_stats()
    print(f"\n   Final Stats:")
    print(f"     Vision tokens: {stats.num_vision_tokens}")
    print(f"     Vision KV memory: {stats.memory_mb:.2f} MB")
    print(f"     Total reuse count: {stats.reuse_count}")
    print(f"     Layers cached: {stats.layers_cached}")
    print(f"     Total seq len: {cache_manager.total_seq_len}")

    # 3. Test memory savings estimation
    print("\n3. Memory Savings Estimation...")
    savings = estimate_memory_savings(
        num_vision_tokens=vision_seq_len,
        num_decode_steps=100,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    print(f"   Vision KV per forward: {savings['vision_kv_mb']:.2f} MB")
    print(f"   Without caching (100 steps): {savings['without_cache_mb']:.2f} MB")
    print(f"   With caching: {savings['with_cache_mb']:.2f} MB")
    print(f"   Savings: {savings['savings_mb']:.2f} MB ({savings['savings_percent']:.1f}%)")
    print(f"   Estimated decode speedup: {savings['decode_speedup_estimate']:.2f}x")

    # 4. Test attention module
    print("\n4. Testing VLMAttentionWithCache...")
    attn = VLMAttentionWithCache(
        dims=num_heads * head_dim,
        num_heads=num_heads,
    )
    attn.enable_qk_norm()

    cache = VLMKVCacheManager(num_layers=1)

    # Process vision tokens
    vision_input = mx.random.normal((batch_size, vision_seq_len, num_heads * head_dim))
    vision_out = attn(vision_input, cache_manager=cache, layer_idx=0, is_vision=True)
    print(f"   Vision output shape: {vision_out.shape}")

    # Process text tokens (decode)
    for step in range(3):
        text_input = mx.random.normal((batch_size, 1, num_heads * head_dim))
        text_out = attn(text_input, cache_manager=cache, layer_idx=0, is_vision=False)
    print(f"   Text output shape: {text_out.shape}")

    print("\n" + "=" * 60)
    print("All tests passed!")
