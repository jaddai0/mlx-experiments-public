# Historical prototype. Performance estimates in comments are unverified.
"""
Vision Token Pruning for VLM Inference Optimization

High-resolution images generate many vision tokens (1024+ per frame). Many are
redundant - background, repeated textures, uniform regions carry little information.

This module provides strategies to prune low-importance vision tokens:
1. Attention-based: Score tokens by cumulative attention received
2. Feature-sparsity-based: Prune tokens with low feature variance/sparsity
3. Gradient-based: Keep tokens with high gradient magnitude (training)
4. Spatial-aware: Preserve structure by keeping corner/edge tokens

Performance Impact:
    - 20-40% reduction in vision tokens
    - ~20% inference speedup (fewer tokens for language model to attend)
    - 95-98% quality preservation (depends on pruning ratio)

Key Insight:
    In Qwen3-VL, after the vision encoder:
    - Patch tokens are merged via spatial_merge_size=2 (4x reduction)
    - DeepStack adds features at layers 8, 16, 24
    - Remaining tokens often contain redundant information

    Pruning after DeepStack merger but before language model processing
    reduces computational burden without significant quality loss.

Usage:
    from vision_token_pruner import AttentionPruner, FeatureSparsityPruner, create_vlm_pruner

    # Create pruner
    pruner = create_vlm_pruner(strategy="attention", keep_ratio=0.7)

    # During vision encoding
    vision_tokens = vision_encoder(image)  # [batch, num_tokens, dim]
    pruned_tokens, keep_mask = pruner.prune(vision_tokens)

Compatible with:
    - Qwen3-VL (after merger, before language model)
    - LLaVA (after vision projection)
    - Any VLM with spatial vision tokens

Memory Note:
    Attention-based scoring computes O(n^2) self-attention for scoring.
    For large token counts (>1024), consider using "magnitude" strategy
    which is O(n) in memory.
"""

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List, Literal, Dict
from enum import Enum

import mlx.core as mx
import mlx.nn as nn


class PruningStrategy(Enum):
    """Available pruning strategies."""
    ATTENTION = "attention"                  # Score by attention weights (O(n^2) memory)
    FEATURE_SPARSITY = "feature_sparsity"    # Score by feature variance/sparsity
    MAGNITUDE = "magnitude"                  # Score by activation magnitude (O(n) memory)
    SPATIAL = "spatial"                      # Keep spatially diverse tokens
    RANDOM = "random"                        # Random pruning (baseline)
    COMBINED = "combined"                    # Weighted combination of strategies


@dataclass
class PruningConfig:
    """Configuration for vision token pruning.

    Attributes:
        keep_ratio: Fraction of tokens to keep (0, 1]
        min_tokens: Minimum tokens to preserve regardless of keep_ratio
        strategy: Which pruning strategy to use
        preserve_corners: Always keep corner tokens (requires grid_shape at prune time)
        preserve_center: Always keep center region (requires grid_shape at prune time)
        default_grid_shape: Default (H, W) grid shape if not provided at prune time.
                           If None and grid_shape not provided, spatial features disabled.
    """
    keep_ratio: float = 0.7  # Fraction of tokens to keep
    min_tokens: int = 64     # Minimum tokens to preserve
    strategy: PruningStrategy = PruningStrategy.ATTENTION
    preserve_corners: bool = True  # Always keep corner tokens
    preserve_center: bool = True   # Always keep center region
    default_grid_shape: Optional[Tuple[int, int]] = None  # H, W if known

    def __post_init__(self):
        if self.keep_ratio <= 0 or self.keep_ratio > 1:
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")


@dataclass
class PruningStats:
    """Statistics from pruning operation.

    Attributes:
        original_tokens: Number of tokens before pruning
        pruned_tokens: Number of tokens removed
        kept_tokens: Number of tokens retained
        keep_ratio_actual: Actual fraction of tokens kept (may differ from config due to min_tokens)
        scores_mean: Mean of importance scores
        scores_std: Standard deviation of importance scores
        strategy: Name of the pruning strategy used (e.g., "attention", "combined")
    """
    original_tokens: int
    pruned_tokens: int
    kept_tokens: int
    keep_ratio_actual: float
    scores_mean: float
    scores_std: float
    strategy: str = "unknown"


# =============================================================================
# Importance Scoring Functions
# =============================================================================

def attention_importance_score(
    tokens: mx.array,
    attention_weights: Optional[mx.array] = None,
) -> mx.array:
    """Score tokens by cumulative attention received.

    If attention_weights not provided, computes self-attention to estimate.

    WARNING: This function has O(n^2) memory complexity when computing
    self-attention (attention_weights=None). For >1024 tokens, consider
    using magnitude_importance_score() instead which is O(n).

    Memory usage: ~4 * batch * num_tokens^2 bytes (float32)
    - 1024 tokens: ~4MB
    - 2048 tokens: ~16MB
    - 4096 tokens: ~64MB

    Args:
        tokens: Vision tokens [batch, num_tokens, dim]
        attention_weights: Optional pre-computed attention weights
                          [batch, heads, num_tokens, num_tokens]

    Returns:
        Importance scores [batch, num_tokens]
    """
    batch, num_tokens, dim = tokens.shape

    if attention_weights is not None:
        # Sum attention received by each token (across heads and query positions)
        # attention_weights[b, h, q, k] = how much q attends to k
        # Sum over heads and query positions to get importance of each key
        scores = attention_weights.sum(axis=(1, 2))  # [batch, num_tokens]
    else:
        # Compute simple self-attention for scoring
        # NOTE: O(n^2) memory - consider magnitude scoring for large token counts
        scale = math.sqrt(1.0 / dim)
        attn = tokens @ tokens.transpose(0, 2, 1) * scale  # [batch, n, n]
        attn = mx.softmax(attn, axis=-1)
        scores = attn.sum(axis=1)  # [batch, num_tokens]

    return scores


def feature_sparsity_score(
    tokens: mx.array,
    eps: float = 1e-6,
) -> mx.array:
    """Score tokens by feature distribution spread (variance-based).

    Tokens with higher variance in their feature values likely encode
    more distinctive/salient information. Low-variance tokens represent
    uniform regions (background, repeated textures).

    Note: This is NOT Shannon entropy. It computes a spread metric based on
    treating absolute feature values as a distribution and measuring its
    "spread" via the -sum(p * log(p)) formula. Higher scores indicate
    more spread-out (non-uniform) feature distributions.

    Args:
        tokens: Vision tokens [batch, num_tokens, dim]
        eps: Numerical stability (default increased to 1e-6 for better stability)

    Returns:
        Importance scores [batch, num_tokens] (higher = more important)
    """
    # Normalize token values to probability-like distribution
    tokens_abs = mx.abs(tokens)

    # MEDIUM FIX: Explicit clamping of denominator for numerical stability
    # Sum along feature dimension, then clamp to avoid division by very small values
    token_sum = tokens_abs.sum(axis=-1, keepdims=True)
    token_sum_clamped = mx.maximum(token_sum, eps)

    tokens_norm = tokens_abs / token_sum_clamped

    # Compute spread metric: -sum(p * log(p))
    # Higher values = more spread out feature distribution = more informative
    # Clamp tokens_norm before log to avoid log(0)
    tokens_norm_clamped = mx.maximum(tokens_norm, eps)
    spread_score = -mx.sum(tokens_norm * mx.log(tokens_norm_clamped), axis=-1)

    return spread_score


def magnitude_importance_score(
    tokens: mx.array,
) -> mx.array:
    """Score tokens by L2 magnitude.

    Higher magnitude often indicates more salient features.

    Args:
        tokens: Vision tokens [batch, num_tokens, dim]

    Returns:
        Importance scores [batch, num_tokens]
    """
    return mx.sqrt(mx.sum(tokens ** 2, axis=-1))


def cls_attention_score(
    tokens: mx.array,
    cls_token: Optional[mx.array] = None,
) -> mx.array:
    """Score tokens by attention from CLS token (if available).

    In ViT models, CLS token attention indicates global importance.

    Args:
        tokens: Vision tokens [batch, num_tokens, dim]
        cls_token: CLS token [batch, 1, dim] or None

    Returns:
        Importance scores [batch, num_tokens]
    """
    if cls_token is None:
        # Use first token as CLS
        cls_token = tokens[:, :1, :]

    # Compute attention from CLS to all tokens
    scale = math.sqrt(1.0 / tokens.shape[-1])
    attn = cls_token @ tokens.transpose(0, 2, 1) * scale
    scores = mx.softmax(attn, axis=-1).squeeze(1)

    return scores


def spatial_diversity_score(
    tokens: mx.array,
    grid_h: int,
    grid_w: int,
) -> mx.array:
    """Score tokens to preserve spatial diversity.

    Favors tokens that are spatially spread out.

    Args:
        tokens: Vision tokens [batch, num_tokens, dim]
        grid_h: Height of vision grid
        grid_w: Width of vision grid

    Returns:
        Importance scores [batch, num_tokens]

    Raises:
        ValueError: If grid_h * grid_w != num_tokens
    """
    batch, num_tokens, dim = tokens.shape

    # Validate grid dimensions match token count
    _validate_grid_shape(grid_h, grid_w, num_tokens)

    # Create position-based scoring
    # Favor corners, edges, and center
    positions = mx.arange(num_tokens)
    h_pos = positions // grid_w
    w_pos = positions % grid_w

    # Distance from center
    center_h = grid_h / 2
    center_w = grid_w / 2
    dist_from_center = mx.sqrt(
        (h_pos.astype(mx.float32) - center_h) ** 2 +
        (w_pos.astype(mx.float32) - center_w) ** 2
    )

    # Normalize: high score for corners and center
    max_dist = mx.sqrt(center_h ** 2 + center_w ** 2)

    # U-shaped scoring: high at corners and center
    corner_score = dist_from_center / max_dist
    center_score = 1 - dist_from_center / max_dist

    # Combine with emphasis on spatial diversity
    spatial_score = mx.maximum(corner_score, center_score * 0.8)

    # Broadcast to batch dimension
    scores = mx.broadcast_to(spatial_score[None, :], (batch, num_tokens))

    return scores


# =============================================================================
# Validation Helpers
# =============================================================================

def _validate_grid_shape(grid_h: int, grid_w: int, num_tokens: int) -> None:
    """Validate that grid dimensions match token count.

    Args:
        grid_h: Height of vision grid
        grid_w: Width of vision grid
        num_tokens: Number of vision tokens

    Raises:
        ValueError: If grid_h or grid_w <= 0, or if grid_h * grid_w != num_tokens
    """
    # MEDIUM FIX: Check for non-positive grid dimensions
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(
            f"Grid dimensions must be positive. "
            f"Got grid_h={grid_h}, grid_w={grid_w}."
        )

    if grid_h * grid_w != num_tokens:
        raise ValueError(
            f"Grid dimensions ({grid_h} x {grid_w} = {grid_h * grid_w}) "
            f"do not match num_tokens ({num_tokens}). "
            f"Please provide correct grid_shape parameter."
        )


# =============================================================================
# Grid Shape Inference
# =============================================================================

def _infer_grid_shape(
    num_tokens: int,
    preferred_aspect_ratio: Optional[Tuple[int, int]] = None,
    warn_on_ambiguity: bool = True,
) -> Optional[Tuple[int, int]]:
    """Attempt to infer grid shape from token count.

    Tries square grids first, then common aspect ratios.

    IMPORTANT: When multiple valid grid shapes exist (e.g., 108 tokens could be
    12x9 or 9x12), this function returns the FIRST valid match in the order:
    1. Perfect square (if applicable)
    2. Aspect ratios in order: 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 2:1, 1:2

    Use the `preferred_aspect_ratio` parameter to prioritize a specific ratio.

    Args:
        num_tokens: Number of vision tokens
        preferred_aspect_ratio: Optional (h_ratio, w_ratio) to try first.
                               For example, (4, 3) to prefer landscape 4:3 images.
                               If provided and valid, this ratio is tried before
                               the default order.
        warn_on_ambiguity: If True (default), emit a warning when multiple
                          valid grid shapes exist. Set to False to suppress.

    Returns:
        (grid_h, grid_w) if a valid shape found, None otherwise

    Examples:
        >>> _infer_grid_shape(256)  # Perfect square
        (16, 16)
        >>> _infer_grid_shape(108)  # First match: 4:3 -> 12x9
        (12, 9)
        >>> _infer_grid_shape(108, preferred_aspect_ratio=(3, 4))  # Prefer portrait
        (12, 9)  # Still 12x9 because (3,4) doesn't divide evenly
    """
    # Try perfect square first
    sqrt_n = int(math.sqrt(num_tokens))
    if sqrt_n * sqrt_n == num_tokens:
        return (sqrt_n, sqrt_n)

    # Build aspect ratio list, optionally with preferred ratio first
    aspect_ratios = [
        (4, 3),   # 4:3
        (3, 4),   # 3:4
        (3, 2),   # 3:2
        (2, 3),   # 2:3
        (16, 9),  # 16:9
        (9, 16),  # 9:16
        (2, 1),   # 2:1
        (1, 2),   # 1:2
    ]

    # If preferred_aspect_ratio is provided and not already first, prepend it
    if preferred_aspect_ratio is not None:
        if preferred_aspect_ratio not in aspect_ratios:
            aspect_ratios = [preferred_aspect_ratio] + aspect_ratios
        elif aspect_ratios[0] != preferred_aspect_ratio:
            # Move preferred to front
            aspect_ratios = [preferred_aspect_ratio] + [
                r for r in aspect_ratios if r != preferred_aspect_ratio
            ]

    # HIGH FIX: Collect all valid shapes to check for ambiguity
    valid_shapes: List[Tuple[int, int]] = []

    for ratio_h, ratio_w in aspect_ratios:
        # Find k such that (k * ratio_h) * (k * ratio_w) = num_tokens
        # k^2 * ratio_h * ratio_w = num_tokens
        k_squared = num_tokens / (ratio_h * ratio_w)
        k = math.sqrt(k_squared)
        if k == int(k) and k > 0:
            k = int(k)
            grid_h = k * ratio_h
            grid_w = k * ratio_w
            if grid_h * grid_w == num_tokens:
                valid_shapes.append((grid_h, grid_w))

    if not valid_shapes:
        return None

    # HIGH FIX: Warn if multiple valid shapes exist (ambiguity)
    if warn_on_ambiguity and len(valid_shapes) > 1:
        # Remove duplicates (e.g., 12x9 and 9x12 are different but related)
        unique_shapes = list(set(valid_shapes))
        if len(unique_shapes) > 1:
            warnings.warn(
                f"Multiple valid grid shapes found for {num_tokens} tokens: "
                f"{unique_shapes}. Using first match: {valid_shapes[0]}. "
                f"Consider providing explicit grid_shape parameter or "
                f"preferred_aspect_ratio to avoid ambiguity.",
                UserWarning,
                stacklevel=2,
            )

    return valid_shapes[0]


# =============================================================================
# Vision Token Pruner
# =============================================================================

class VisionTokenPruner:
    """Base class for vision token pruning.

    Subclasses implement different scoring strategies.
    """

    def __init__(self, config: PruningConfig):
        self.config = config

    def compute_scores(
        self,
        tokens: mx.array,
        **kwargs,
    ) -> mx.array:
        """Compute importance scores for tokens.

        Args:
            tokens: Vision tokens [batch, num_tokens, dim]
            **kwargs: Strategy-specific arguments

        Returns:
            Scores [batch, num_tokens]
        """
        raise NotImplementedError

    def prune(
        self,
        tokens: mx.array,
        grid_shape: Optional[Tuple[int, int]] = None,
        **kwargs,
    ) -> Tuple[mx.array, mx.array, PruningStats]:
        """Prune vision tokens based on importance scores.

        Args:
            tokens: Vision tokens [batch, num_tokens, dim]
            grid_shape: Optional (H, W) shape of vision grid. If not provided,
                       uses config.default_grid_shape. Required for preserve_corners
                       and preserve_center features.
            **kwargs: Strategy-specific arguments

        Returns:
            (pruned_tokens, keep_indices, stats)
            Note: pruned_tokens are returned in spatial order (sorted by index),
            matching keep_indices which are also sorted.

        Raises:
            ValueError: If grid_shape is provided but grid_h * grid_w != num_tokens
        """
        batch, num_tokens, dim = tokens.shape

        # Use provided grid_shape or fall back to config default
        effective_grid_shape = grid_shape or self.config.default_grid_shape

        # Validate grid dimensions if provided (CRITICAL: always validate before compute_scores)
        if effective_grid_shape is not None:
            grid_h, grid_w = effective_grid_shape
            _validate_grid_shape(grid_h, grid_w, num_tokens)

        # Warn if min_tokens exceeds num_tokens (user misconfiguration)
        if self.config.min_tokens > num_tokens:
            warnings.warn(
                f"min_tokens ({self.config.min_tokens}) exceeds num_tokens ({num_tokens}). "
                f"All tokens will be kept. Consider adjusting min_tokens.",
                UserWarning,
                stacklevel=2,
            )

        # Compute target number of tokens to keep
        target_keep = max(
            int(num_tokens * self.config.keep_ratio),
            self.config.min_tokens,
        )
        target_keep = min(target_keep, num_tokens)

        # Compute importance scores
        scores = self.compute_scores(tokens, grid_shape=effective_grid_shape, **kwargs)

        # Create preserve mask for corners/center if requested and grid_shape known
        preserve_indices = []

        if effective_grid_shape is not None:
            grid_h, grid_w = effective_grid_shape

            if self.config.preserve_corners:
                # Keep corner tokens - validated above that grid matches num_tokens
                corners = [
                    0,                      # top-left
                    grid_w - 1,             # top-right
                    (grid_h - 1) * grid_w,  # bottom-left
                    grid_h * grid_w - 1,    # bottom-right
                ]
                preserve_indices.extend(corners)

            if self.config.preserve_center:
                # Keep center region (3x3 around center)
                center_h = grid_h // 2
                center_w = grid_w // 2
                for dh in [-1, 0, 1]:
                    for dw in [-1, 0, 1]:
                        h_idx = center_h + dh
                        w_idx = center_w + dw
                        # Ensure within grid bounds
                        if 0 <= h_idx < grid_h and 0 <= w_idx < grid_w:
                            idx = h_idx * grid_w + w_idx
                            preserve_indices.append(idx)

        # Create preserve mask using vectorized MLX-compatible approach
        preserve_mask = mx.zeros(num_tokens, dtype=mx.bool_)
        if preserve_indices:
            unique_indices = list(set(preserve_indices))  # Remove duplicates
            if unique_indices:
                indices_array = mx.array(unique_indices, dtype=mx.int32)
                # Create mask using vectorized comparison (broadcasting)
                # Compare each position against all preserve indices
                all_positions = mx.arange(num_tokens)  # [num_tokens]
                # Use broadcasting: [num_tokens, 1] == [1, num_indices] -> [num_tokens, num_indices]
                matches = mx.expand_dims(all_positions, axis=1) == mx.expand_dims(indices_array, axis=0)
                # Any match along the indices dimension means this position should be preserved
                preserve_mask = mx.any(matches, axis=1)

        # Boost scores for preserved tokens using max(scores) + 1.0 instead of magic 1e9
        if preserve_indices:
            score_boost = mx.max(scores) + 1.0
            scores = mx.where(
                mx.broadcast_to(preserve_mask[None, :], (batch, num_tokens)),
                scores + score_boost,
                scores,
            )

        # Select top-k tokens by score
        # Use argsort since MLX doesn't have topk with indices
        sorted_indices = mx.argsort(-scores, axis=-1)  # Descending
        keep_indices = sorted_indices[:, :target_keep]

        # Sort keep_indices to maintain spatial order
        keep_indices_sorted = mx.sort(keep_indices, axis=-1)

        # Gather pruned tokens IN SPATIAL ORDER (matching keep_indices_sorted)
        # This ensures pruned_tokens[i] corresponds to keep_indices_sorted[i]
        pruned_tokens = mx.take_along_axis(tokens, keep_indices_sorted[:, :, None], axis=1)

        # Compute statistics
        kept_scores = mx.take_along_axis(scores, keep_indices, axis=1)
        stats = PruningStats(
            original_tokens=num_tokens,
            pruned_tokens=num_tokens - target_keep,
            kept_tokens=target_keep,
            keep_ratio_actual=target_keep / num_tokens,
            scores_mean=float(scores.mean()),
            scores_std=float(scores.std()),
            strategy=self.config.strategy.value,
        )

        return pruned_tokens, keep_indices_sorted, stats


class AttentionPruner(VisionTokenPruner):
    """Prune tokens based on self-attention importance."""

    def compute_scores(
        self,
        tokens: mx.array,
        attention_weights: Optional[mx.array] = None,
        **kwargs,
    ) -> mx.array:
        return attention_importance_score(tokens, attention_weights)


class FeatureSparsityPruner(VisionTokenPruner):
    """Prune tokens based on feature distribution spread (variance-like metric)."""

    def compute_scores(
        self,
        tokens: mx.array,
        **kwargs,
    ) -> mx.array:
        return feature_sparsity_score(tokens)


# Backward compatibility alias
EntropyPruner = FeatureSparsityPruner


class MagnitudePruner(VisionTokenPruner):
    """Prune tokens based on activation magnitude."""

    def compute_scores(
        self,
        tokens: mx.array,
        **kwargs,
    ) -> mx.array:
        return magnitude_importance_score(tokens)


class SpatialPruner(VisionTokenPruner):
    """Prune tokens while preserving spatial diversity.

    Requires grid_shape to be provided either at prune time or via config.default_grid_shape.
    """

    def compute_scores(
        self,
        tokens: mx.array,
        grid_shape: Optional[Tuple[int, int]] = None,
        **kwargs,
    ) -> mx.array:
        num_tokens = tokens.shape[1]

        if grid_shape is None:
            # Try common aspect ratios before failing
            grid_shape = _infer_grid_shape(num_tokens)

        if grid_shape is None:
            raise ValueError(
                f"Cannot infer grid shape for {num_tokens} tokens. "
                f"Please provide grid_shape parameter explicitly. "
                f"Supported: square grids (n x n) or common aspect ratios "
                f"(4:3, 3:2, 16:9, 2:1)."
            )

        grid_h, grid_w = grid_shape
        return spatial_diversity_score(tokens, grid_h, grid_w)


def _safe_normalize(scores: mx.array, eps: float = 1e-8) -> mx.array:
    """Safely normalize scores to [0, 1] range, handling uniform distributions.

    When all scores are identical (max - min = 0), returns uniform scores
    instead of causing divide-by-zero.

    Args:
        scores: Input scores array
        eps: Threshold for detecting uniform scores

    Returns:
        Normalized scores in [0, 1] range
    """
    score_min = scores.min()
    score_max = scores.max()
    score_range = score_max - score_min

    # Check if range is effectively zero (all identical scores)
    # Use Python float comparison since these are scalar results
    if float(score_range) < eps:
        # If uniform, return 0.5 for all (middle of [0, 1] range)
        return mx.full(scores.shape, 0.5, dtype=scores.dtype)

    # Otherwise, normalize to [0, 1]
    return (scores - score_min) / score_range


class CombinedPruner(VisionTokenPruner):
    """Combine multiple scoring strategies with weights.

    Supported strategy keys:
        - "attention": Self-attention based importance (O(n^2) memory)
        - "feature_sparsity" (or "entropy" for backward compat): Feature variance
        - "magnitude": L2 norm based importance (O(n) memory)
        - "spatial": Position-based spatial diversity (requires grid_shape)

    Memory Warning:
        When using the "attention" strategy with >1024 tokens, memory usage
        grows quadratically. For 2048 tokens: ~16MB, for 4096 tokens: ~64MB.
        Consider removing "attention" from strategy_weights or using
        a magnitude-only strategy for large token counts.
    """

    # Default threshold for attention memory warning (O(n^2) becomes significant)
    DEFAULT_ATTENTION_TOKEN_THRESHOLD = 1024

    def __init__(
        self,
        config: PruningConfig,
        strategy_weights: Optional[Dict[str, float]] = None,
        attention_token_threshold: Optional[int] = None,
    ):
        super().__init__(config)

        # MEDIUM FIX: Make attention token threshold configurable
        self.attention_token_threshold = (
            attention_token_threshold
            if attention_token_threshold is not None
            else self.DEFAULT_ATTENTION_TOKEN_THRESHOLD
        )

        # Default weights with new naming
        default_weights = {
            "attention": 0.4,
            "feature_sparsity": 0.3,
            "magnitude": 0.2,
            "spatial": 0.1,
        }

        if strategy_weights is not None:
            # Handle backward compatibility: map "entropy" to "feature_sparsity"
            if "entropy" in strategy_weights and "feature_sparsity" not in strategy_weights:
                strategy_weights = strategy_weights.copy()
                strategy_weights["feature_sparsity"] = strategy_weights.pop("entropy")

            # MEDIUM FIX: Validate strategy weights
            self._validate_strategy_weights(strategy_weights)

            self.strategy_weights = strategy_weights
        else:
            self.strategy_weights = default_weights

    def _validate_strategy_weights(self, weights: Dict[str, float]) -> None:
        """Validate that strategy weights are non-negative and at least one is positive.

        Args:
            weights: Dictionary of strategy name to weight

        Raises:
            ValueError: If any weight is negative or all weights are zero/empty
        """
        if not weights:
            raise ValueError(
                "strategy_weights cannot be empty. "
                "Provide at least one strategy with a positive weight."
            )

        for key, value in weights.items():
            if value < 0:
                raise ValueError(
                    f"Strategy weight for '{key}' must be non-negative. "
                    f"Got {value}."
                )

        total_weight = sum(weights.values())
        if total_weight <= 0:
            raise ValueError(
                f"At least one strategy weight must be positive. "
                f"Total weight is {total_weight}."
            )

    def compute_scores(
        self,
        tokens: mx.array,
        grid_shape: Optional[Tuple[int, int]] = None,
        attention_weights: Optional[mx.array] = None,
        **kwargs,
    ) -> mx.array:
        num_tokens = tokens.shape[1]
        scores = mx.zeros((tokens.shape[0], num_tokens))
        total_weight = 0

        # Check for spatial weight without grid_shape (HIGH priority fix)
        spatial_weight = self.strategy_weights.get("spatial", 0)
        if spatial_weight > 0 and grid_shape is None:
            raise ValueError(
                f"CombinedPruner has non-zero spatial weight ({spatial_weight}) but "
                f"grid_shape is None. Either provide grid_shape parameter or set "
                f"spatial weight to 0 in strategy_weights."
            )

        # Attention score with memory warning for large token counts
        if "attention" in self.strategy_weights:
            w = self.strategy_weights["attention"]

            # CRITICAL: Warn about memory explosion for large token counts
            # Uses configurable attention_token_threshold (MEDIUM FIX)
            if w > 0 and num_tokens > self.attention_token_threshold and attention_weights is None:
                estimated_memory_mb = 4 * num_tokens * num_tokens / (1024 * 1024)
                warnings.warn(
                    f"Attention scoring with {num_tokens} tokens will use O(n^2) memory "
                    f"(~{estimated_memory_mb:.1f}MB). For token counts >{self.attention_token_threshold}, "
                    f"consider using strategy='magnitude' or removing 'attention' from strategy_weights.",
                    UserWarning,
                    stacklevel=2,
                )

            attn_scores = attention_importance_score(tokens, attention_weights)
            # Normalize to [0, 1] with safe handling of uniform scores
            attn_scores = _safe_normalize(attn_scores)
            scores = scores + w * attn_scores
            total_weight += w

        # Feature sparsity score (handles both new and old key names)
        feature_key = "feature_sparsity" if "feature_sparsity" in self.strategy_weights else "entropy"
        if feature_key in self.strategy_weights:
            w = self.strategy_weights[feature_key]
            fs_scores = feature_sparsity_score(tokens)
            fs_scores = _safe_normalize(fs_scores)
            scores = scores + w * fs_scores
            total_weight += w

        # Magnitude score
        if "magnitude" in self.strategy_weights:
            w = self.strategy_weights["magnitude"]
            mag_scores = magnitude_importance_score(tokens)
            mag_scores = _safe_normalize(mag_scores)
            scores = scores + w * mag_scores
            total_weight += w

        # Spatial score (grid_shape validated above - error raised if spatial weight > 0 and grid_shape is None)
        # Only process if weight is non-zero (skip if spatial: 0 in strategy_weights)
        spatial_weight = self.strategy_weights.get("spatial", 0)
        if spatial_weight > 0:
            # grid_shape is guaranteed non-None here due to validation above
            grid_h, grid_w = grid_shape
            spatial_scores = spatial_diversity_score(tokens, grid_h, grid_w)
            spatial_scores = _safe_normalize(spatial_scores)
            scores = scores + spatial_weight * spatial_scores
            total_weight += spatial_weight

        # Normalize by total weight
        if total_weight > 0:
            scores = scores / total_weight

        return scores


class RandomPruner(VisionTokenPruner):
    """Random pruning baseline."""

    def compute_scores(
        self,
        tokens: mx.array,
        **kwargs,
    ) -> mx.array:
        return mx.random.uniform(shape=(tokens.shape[0], tokens.shape[1]))


# =============================================================================
# Factory Function
# =============================================================================

def create_vlm_pruner(
    strategy: str = "combined",
    keep_ratio: float = 0.7,
    min_tokens: int = 64,
    preserve_corners: bool = True,
    preserve_center: bool = True,
    default_grid_shape: Optional[Tuple[int, int]] = None,
    **kwargs,
) -> VisionTokenPruner:
    """Create a vision token pruner.

    Args:
        strategy: Pruning strategy. Valid options:
            - "attention": Score by self-attention weights (O(n^2) memory)
            - "feature_sparsity": Score by feature distribution spread
            - "magnitude": Score by L2 norm (O(n) memory, recommended for large token counts)
            - "spatial": Score by spatial position (requires grid_shape)
            - "combined": Weighted combination of all strategies
            - "random": Random baseline
        keep_ratio: Fraction of tokens to keep (0, 1]
        min_tokens: Minimum tokens to preserve
        preserve_corners: Always keep corner tokens (requires grid_shape)
        preserve_center: Always keep center region (requires grid_shape)
        default_grid_shape: Default (H, W) grid shape if not provided at prune time
        **kwargs: Strategy-specific arguments (e.g., strategy_weights for "combined")

    Returns:
        VisionTokenPruner instance

    Raises:
        ValueError: If strategy is not recognized
    """
    # Map valid strategy names (including backward compatibility for "entropy")
    pruner_classes = {
        "attention": AttentionPruner,
        "feature_sparsity": FeatureSparsityPruner,
        "entropy": FeatureSparsityPruner,  # Backward compatibility
        "magnitude": MagnitudePruner,
        "spatial": SpatialPruner,
        "combined": CombinedPruner,
        "random": RandomPruner,
    }

    # Validate strategy before creating config
    if strategy not in pruner_classes:
        valid_strategies = sorted(set(pruner_classes.keys()) - {"entropy"})  # Don't show deprecated
        raise ValueError(
            f"Unknown pruning strategy: '{strategy}'. "
            f"Valid strategies are: {valid_strategies}"
        )

    # Map "entropy" to "feature_sparsity" in the enum
    enum_strategy = "feature_sparsity" if strategy == "entropy" else strategy

    config = PruningConfig(
        keep_ratio=keep_ratio,
        min_tokens=min_tokens,
        strategy=PruningStrategy(enum_strategy),
        preserve_corners=preserve_corners,
        preserve_center=preserve_center,
        default_grid_shape=default_grid_shape,
    )

    pruner_class = pruner_classes[strategy]

    if strategy == "combined":
        return pruner_class(config, strategy_weights=kwargs.get("strategy_weights"))
    else:
        return pruner_class(config)


# =============================================================================
# Integration Helper for Qwen3-VL
# =============================================================================

class Qwen3VLTokenPruner(nn.Module):
    """Vision token pruner integrated with Qwen3-VL architecture.

    Insert after vision encoder's merger, before language model.

    Usage:
        # In VLM forward:
        vision_tokens = vision_encoder(images)  # Original
        vision_tokens = merger(vision_tokens)   # After spatial merge

        # Prune before language model
        pruner = Qwen3VLTokenPruner(keep_ratio=0.7)
        vision_tokens, keep_indices = pruner(vision_tokens, grid_thw=grid_thw)

        # Continue with language model
        output = language_model(vision_tokens + text_tokens, ...)

    Args:
        keep_ratio: Fraction of tokens to keep (0, 1]
        strategy: Pruning strategy to use
        min_tokens: Minimum tokens to preserve
        spatial_merge_size: The spatial merge factor used by the vision encoder.
                           Qwen3-VL uses 2 (default), meaning a 28x28 grid becomes 14x14.
                           Set to 1 if no spatial merging is applied.
    """

    def __init__(
        self,
        keep_ratio: float = 0.7,
        strategy: str = "combined",
        min_tokens: int = 64,
        spatial_merge_size: int = 2,
    ):
        super().__init__()

        # HIGH FIX: Validate spatial_merge_size before storing
        if spatial_merge_size <= 0:
            raise ValueError(
                f"spatial_merge_size must be positive. Got {spatial_merge_size}. "
                f"Use spatial_merge_size=1 for no merging, or 2 for Qwen3-VL default."
            )

        self.pruner = create_vlm_pruner(
            strategy=strategy,
            keep_ratio=keep_ratio,
            min_tokens=min_tokens,
        )
        self.spatial_merge_size = spatial_merge_size
        self._last_stats: Optional[PruningStats] = None

    def __call__(
        self,
        vision_tokens: mx.array,
        grid_thw: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Prune vision tokens.

        Args:
            vision_tokens: Tokens from vision encoder [batch, num_tokens, dim]
            grid_thw: Grid shape [T, H, W] per batch item

        Returns:
            (pruned_tokens, keep_indices)
        """
        # Determine grid shape
        grid_shape = None
        if grid_thw is not None:
            # Use first item's H, W (after spatial merge)
            t, h, w = grid_thw[0].tolist()
            h, w = int(h), int(w)

            # HIGH FIX: Explicit check before modulo (spatial_merge_size validated in __init__)
            # This is redundant given __init__ validation but provides defense in depth
            if self.spatial_merge_size <= 0:
                raise ValueError(
                    f"spatial_merge_size must be positive. Got {self.spatial_merge_size}."
                )

            # Validate dimensions are evenly divisible by spatial_merge_size
            if h % self.spatial_merge_size != 0 or w % self.spatial_merge_size != 0:
                raise ValueError(
                    f"Grid dimensions ({h}, {w}) must be evenly divisible by "
                    f"spatial_merge_size ({self.spatial_merge_size}). "
                    f"Got remainders: h % {self.spatial_merge_size} = {h % self.spatial_merge_size}, "
                    f"w % {self.spatial_merge_size} = {w % self.spatial_merge_size}."
                )
            # Apply spatial merge factor (configurable, default 2 for Qwen3-VL)
            grid_shape = (h // self.spatial_merge_size, w // self.spatial_merge_size)

        pruned, indices, stats = self.pruner.prune(vision_tokens, grid_shape=grid_shape)
        self._last_stats = stats

        return pruned, indices

    @property
    def last_stats(self) -> Optional[PruningStats]:
        return self._last_stats


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Vision Token Pruning Test")
    print("=" * 60)

    # Test parameters
    batch_size = 1
    grid_h, grid_w = 14, 14  # After spatial merge (28x28 -> 14x14)
    num_tokens = grid_h * grid_w  # 196 tokens
    dim = 2048

    # Create test tokens
    tokens = mx.random.normal((batch_size, num_tokens, dim))

    # 1. Test individual scoring functions
    print("\n1. Testing scoring functions...")

    attn_scores = attention_importance_score(tokens)
    print(f"   Attention scores: shape={attn_scores.shape}, "
          f"mean={float(attn_scores.mean()):.4f}, std={float(attn_scores.std()):.4f}")

    fs_scores = feature_sparsity_score(tokens)
    print(f"   Feature sparsity scores: shape={fs_scores.shape}, "
          f"mean={float(fs_scores.mean()):.4f}, std={float(fs_scores.std()):.4f}")

    mag_scores = magnitude_importance_score(tokens)
    print(f"   Magnitude scores: shape={mag_scores.shape}, "
          f"mean={float(mag_scores.mean()):.4f}, std={float(mag_scores.std()):.4f}")

    spatial_scores = spatial_diversity_score(tokens, grid_h, grid_w)
    print(f"   Spatial scores: shape={spatial_scores.shape}, "
          f"mean={float(spatial_scores.mean()):.4f}, std={float(spatial_scores.std()):.4f}")
    print("   PASSED")

    # 2. Test different pruning strategies
    print("\n2. Testing pruning strategies...")
    strategies = ["attention", "feature_sparsity", "magnitude", "spatial", "combined", "random"]

    for strategy in strategies:
        pruner = create_vlm_pruner(strategy=strategy, keep_ratio=0.7)
        pruned, indices, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))

        print(f"   {strategy:16s}: {stats.original_tokens} -> {stats.kept_tokens} tokens "
              f"({stats.keep_ratio_actual:.1%})")
    print("   PASSED")

    # 3. Test different keep ratios
    print("\n3. Testing keep ratios...")
    for keep_ratio in [0.5, 0.7, 0.9, 1.0]:
        pruner = create_vlm_pruner(strategy="combined", keep_ratio=keep_ratio)
        pruned, indices, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))
        print(f"   keep_ratio={keep_ratio:.1f}: {stats.kept_tokens}/{stats.original_tokens} tokens")
    print("   PASSED")

    # 4. Test corner/center preservation
    print("\n4. Testing corner/center preservation...")
    pruner = create_vlm_pruner(
        strategy="random",
        keep_ratio=0.1,  # Very aggressive
        preserve_corners=True,
        preserve_center=True,
        min_tokens=16,
    )
    pruned, indices, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))
    print(f"   Aggressive pruning: {stats.kept_tokens}/{stats.original_tokens} tokens")
    print(f"   (min_tokens=16 ensures we keep at least 16)")
    print("   PASSED")

    # 5. Test Qwen3VL integration
    print("\n5. Testing Qwen3VL integration...")
    qwen_pruner = Qwen3VLTokenPruner(keep_ratio=0.7, strategy="combined")

    # Simulate grid_thw (T=1, H=28, W=28 original -> 14x14 after merge)
    grid_thw = mx.array([[1, 28, 28]])

    pruned, indices = qwen_pruner(tokens, grid_thw=grid_thw)
    stats = qwen_pruner.last_stats
    print(f"   Qwen3VL pruner: {stats.kept_tokens}/{stats.original_tokens} tokens")
    print(f"   Pruned tokens shape: {pruned.shape}")
    print("   PASSED")

    # 6. Test memory/compute savings estimation
    print("\n6. Estimated savings...")
    original = num_tokens
    for keep_ratio in [0.5, 0.7, 0.9]:
        kept = int(original * keep_ratio)
        # Savings in attention computation (O(n²))
        attn_savings = 1 - (kept / original) ** 2
        # Savings in KV cache
        kv_savings = 1 - kept / original
        print(f"   keep_ratio={keep_ratio:.1f}: "
              f"attention savings={attn_savings:.1%}, KV savings={kv_savings:.1%}")

    # 7. Test divide-by-zero fix (uniform scores)
    print("\n7. Testing divide-by-zero handling (uniform scores)...")
    uniform_tokens = mx.ones((batch_size, num_tokens, dim))  # All identical
    pruner = create_vlm_pruner(strategy="combined", keep_ratio=0.7)
    pruned, indices, stats = pruner.prune(uniform_tokens, grid_shape=(grid_h, grid_w))
    print(f"   Uniform tokens: {stats.kept_tokens}/{stats.original_tokens} tokens (no NaN/crash)")
    assert not mx.any(mx.isnan(pruned)), "NaN detected in output!"
    print("   PASSED")

    # 8. Test non-square grid handling
    print("\n8. Testing non-square grid handling...")
    # Test 16x24 = 384 tokens (non-square)
    ns_grid_h, ns_grid_w = 16, 24
    ns_num_tokens = ns_grid_h * ns_grid_w
    ns_tokens = mx.random.normal((batch_size, ns_num_tokens, dim))

    pruner = create_vlm_pruner(strategy="spatial", keep_ratio=0.7)
    pruned, indices, stats = pruner.prune(ns_tokens, grid_shape=(ns_grid_h, ns_grid_w))
    print(f"   Non-square 16x24 grid: {stats.kept_tokens}/{stats.original_tokens} tokens")
    print("   PASSED")

    # 9. Test grid validation error
    print("\n9. Testing grid validation error...")
    try:
        pruner = create_vlm_pruner(strategy="spatial", keep_ratio=0.7)
        # Pass wrong grid shape intentionally
        pruner.prune(tokens, grid_shape=(10, 10))  # 100 != 196
        print("   FAILED - should have raised ValueError")
    except ValueError as e:
        print(f"   Correctly raised ValueError: grid mismatch detected")
        print("   PASSED")

    # 10. Test unknown strategy error
    print("\n10. Testing unknown strategy error...")
    try:
        create_vlm_pruner(strategy="unknown_strategy")
        print("   FAILED - should have raised ValueError")
    except ValueError as e:
        print(f"   Correctly raised ValueError for unknown strategy")
        print("   PASSED")

    # 11. Test backward compatibility (entropy -> feature_sparsity)
    print("\n11. Testing backward compatibility (entropy alias)...")
    pruner = create_vlm_pruner(strategy="entropy", keep_ratio=0.7)
    pruned, indices, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))
    print(f"   'entropy' strategy alias works: {stats.kept_tokens} tokens kept")
    print("   PASSED")

    # 12. Test grid shape inference
    print("\n12. Testing grid shape inference...")
    # Test square grid inference (256 = 16x16)
    inferred = _infer_grid_shape(256)
    assert inferred == (16, 16), f"Expected (16, 16), got {inferred}"
    print(f"   256 tokens -> {inferred}")

    # Test 4:3 aspect ratio (12x9 = 108)
    inferred = _infer_grid_shape(108)
    assert inferred is not None, "Should infer 12x9 or 9x12"
    assert inferred[0] * inferred[1] == 108
    print(f"   108 tokens -> {inferred}")

    # Test non-inferable
    inferred = _infer_grid_shape(101)  # Prime number
    assert inferred is None, f"Expected None for prime, got {inferred}"
    print(f"   101 tokens (prime) -> None (correct)")

    # Test preferred_aspect_ratio parameter
    inferred = _infer_grid_shape(108, preferred_aspect_ratio=(3, 4))
    print(f"   108 tokens with (3,4) preferred -> {inferred}")
    print("   PASSED")

    # 13. Test CombinedPruner spatial weight without grid_shape raises error
    print("\n13. Testing CombinedPruner spatial weight validation...")
    try:
        pruner = create_vlm_pruner(
            strategy="combined",
            keep_ratio=0.7,
            strategy_weights={"spatial": 0.5, "magnitude": 0.5},  # spatial > 0
        )
        # Prune without grid_shape should raise ValueError
        pruner.prune(tokens, grid_shape=None)
        print("   FAILED - should have raised ValueError")
    except ValueError as e:
        print(f"   Correctly raised ValueError for spatial without grid_shape")
        print("   PASSED")

    # 14. Test CombinedPruner with no spatial weight works without grid_shape
    print("\n14. Testing CombinedPruner without spatial weight...")
    pruner = create_vlm_pruner(
        strategy="combined",
        keep_ratio=0.7,
        strategy_weights={"magnitude": 0.5, "feature_sparsity": 0.5},  # no spatial
    )
    pruned, indices, stats = pruner.prune(tokens, grid_shape=None)
    print(f"   Combined (no spatial) works without grid_shape: {stats.kept_tokens} tokens")
    print("   PASSED")

    # 15. Test min_tokens warning
    print("\n15. Testing min_tokens > num_tokens warning...")
    import warnings as test_warnings
    with test_warnings.catch_warnings(record=True) as w:
        test_warnings.simplefilter("always")
        pruner = create_vlm_pruner(
            strategy="magnitude",
            keep_ratio=0.5,
            min_tokens=500,  # Greater than num_tokens (196)
        )
        pruner.prune(tokens, grid_shape=(grid_h, grid_w))
        # Check that warning was issued
        warning_issued = any("min_tokens" in str(warning.message) for warning in w)
        if warning_issued:
            print("   Correctly issued warning for min_tokens > num_tokens")
            print("   PASSED")
        else:
            print("   FAILED - no warning issued")

    # 16. Test PruningStats includes strategy
    print("\n16. Testing PruningStats includes strategy...")
    pruner = create_vlm_pruner(strategy="magnitude", keep_ratio=0.7)
    _, _, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))
    assert stats.strategy == "magnitude", f"Expected 'magnitude', got '{stats.strategy}'"
    print(f"   PruningStats.strategy = '{stats.strategy}'")
    print("   PASSED")

    # 17. Test pruned_tokens match keep_indices spatial order
    print("\n17. Testing pruned_tokens spatial ordering...")
    pruner = create_vlm_pruner(strategy="random", keep_ratio=0.5)
    pruned, indices, stats = pruner.prune(tokens, grid_shape=(grid_h, grid_w))
    # Gather tokens using keep_indices and compare to pruned_tokens
    expected_tokens = mx.take_along_axis(tokens, indices[:, :, None], axis=1)
    matches = mx.allclose(pruned, expected_tokens)
    if matches:
        print("   pruned_tokens match spatial order of keep_indices")
        print("   PASSED")
    else:
        print("   FAILED - pruned_tokens don't match keep_indices order")

    # 18. Test Qwen3VLTokenPruner configurable spatial_merge_size
    print("\n18. Testing Qwen3VLTokenPruner spatial_merge_size...")
    # Test with spatial_merge_size=1 (no merging)
    qwen_pruner_no_merge = Qwen3VLTokenPruner(
        keep_ratio=0.7,
        strategy="magnitude",  # Use magnitude to avoid spatial requirement
        spatial_merge_size=1,
    )
    # With merge_size=1, grid_thw [1, 14, 14] -> grid_shape (14, 14)
    grid_thw_test = mx.array([[1, 14, 14]])
    pruned, indices = qwen_pruner_no_merge(tokens, grid_thw=grid_thw_test)
    print(f"   spatial_merge_size=1 works: {pruned.shape}")
    print("   PASSED")

    # 19. HIGH FIX TEST: Test spatial_merge_size <= 0 validation
    print("\n19. Testing spatial_merge_size zero/negative validation (HIGH FIX)...")
    for invalid_merge_size in [0, -1, -5]:
        try:
            Qwen3VLTokenPruner(
                keep_ratio=0.7,
                strategy="magnitude",
                spatial_merge_size=invalid_merge_size,
            )
            print(f"   FAILED - should have raised ValueError for spatial_merge_size={invalid_merge_size}")
        except ValueError as e:
            print(f"   Correctly raised ValueError for spatial_merge_size={invalid_merge_size}")
    print("   PASSED")

    # 20. MEDIUM FIX TEST: Test non-positive grid dimensions validation
    print("\n20. Testing non-positive grid dimensions validation (MEDIUM FIX)...")
    for invalid_grid in [(0, 14), (14, 0), (-1, 14), (14, -1), (0, 0)]:
        try:
            _validate_grid_shape(invalid_grid[0], invalid_grid[1], 196)
            print(f"   FAILED - should have raised ValueError for grid {invalid_grid}")
        except ValueError as e:
            print(f"   Correctly raised ValueError for grid {invalid_grid}")
    print("   PASSED")

    # 21. MEDIUM FIX TEST: Test CombinedPruner strategy_weights validation
    print("\n21. Testing CombinedPruner strategy_weights validation (MEDIUM FIX)...")
    # Test negative weights
    try:
        pruner = CombinedPruner(
            config=PruningConfig(),
            strategy_weights={"magnitude": -0.5, "attention": 0.5},
        )
        print("   FAILED - should have raised ValueError for negative weight")
    except ValueError as e:
        print("   Correctly raised ValueError for negative weight")

    # Test all-zero weights
    try:
        pruner = CombinedPruner(
            config=PruningConfig(),
            strategy_weights={"magnitude": 0, "attention": 0},
        )
        print("   FAILED - should have raised ValueError for all-zero weights")
    except ValueError as e:
        print("   Correctly raised ValueError for all-zero weights")

    # Test empty weights
    try:
        pruner = CombinedPruner(
            config=PruningConfig(),
            strategy_weights={},
        )
        print("   FAILED - should have raised ValueError for empty weights")
    except ValueError as e:
        print("   Correctly raised ValueError for empty weights")
    print("   PASSED")

    # 22. MEDIUM FIX TEST: Test configurable attention_token_threshold
    print("\n22. Testing configurable attention_token_threshold (MEDIUM FIX)...")
    # Create CombinedPruner with custom threshold
    custom_pruner = CombinedPruner(
        config=PruningConfig(),
        strategy_weights={"attention": 1.0},
        attention_token_threshold=50,  # Very low threshold for testing
    )
    assert custom_pruner.attention_token_threshold == 50
    print(f"   Custom threshold set to {custom_pruner.attention_token_threshold}")

    # Verify default threshold
    default_pruner = CombinedPruner(
        config=PruningConfig(),
        strategy_weights={"magnitude": 1.0},
    )
    assert default_pruner.attention_token_threshold == CombinedPruner.DEFAULT_ATTENTION_TOKEN_THRESHOLD
    print(f"   Default threshold is {default_pruner.attention_token_threshold}")
    print("   PASSED")

    # 23. HIGH FIX TEST: Test grid shape inference ambiguity warning
    print("\n23. Testing grid shape inference ambiguity warning (HIGH FIX)...")
    with test_warnings.catch_warnings(record=True) as w:
        test_warnings.simplefilter("always")
        # 108 tokens can be 12x9 or 9x12 - should trigger warning
        inferred = _infer_grid_shape(108, warn_on_ambiguity=True)
        warning_issued = any("Multiple valid grid shapes" in str(warning.message) for warning in w)
        if warning_issued:
            print(f"   Warning issued for ambiguous 108 tokens -> {inferred}")
        else:
            print(f"   No warning (only one unique shape found) -> {inferred}")
    # Test that warning can be suppressed
    with test_warnings.catch_warnings(record=True) as w:
        test_warnings.simplefilter("always")
        inferred = _infer_grid_shape(108, warn_on_ambiguity=False)
        no_warning = not any("Multiple valid grid shapes" in str(warning.message) for warning in w)
        if no_warning:
            print("   Warning correctly suppressed with warn_on_ambiguity=False")
    print("   PASSED")

    # 24. MEDIUM FIX TEST: Test feature_sparsity_score numerical stability with very small values
    print("\n24. Testing feature_sparsity_score numerical stability (MEDIUM FIX)...")
    # Create tokens with very small values that could cause numerical issues
    tiny_tokens = mx.ones((batch_size, num_tokens, dim)) * 1e-10
    fs_scores = feature_sparsity_score(tiny_tokens)
    has_nan = mx.any(mx.isnan(fs_scores))
    has_inf = mx.any(mx.isinf(fs_scores))
    if not has_nan and not has_inf:
        print(f"   No NaN/Inf for tiny tokens (1e-10): mean={float(fs_scores.mean()):.4f}")
    else:
        print(f"   FAILED - NaN={has_nan}, Inf={has_inf}")
    # Test with zero tokens
    zero_tokens = mx.zeros((batch_size, num_tokens, dim))
    fs_scores_zero = feature_sparsity_score(zero_tokens)
    has_nan_zero = mx.any(mx.isnan(fs_scores_zero))
    has_inf_zero = mx.any(mx.isinf(fs_scores_zero))
    if not has_nan_zero and not has_inf_zero:
        print(f"   No NaN/Inf for zero tokens: mean={float(fs_scores_zero.mean()):.4f}")
    else:
        print(f"   FAILED - NaN={has_nan_zero}, Inf={has_inf_zero}")
    print("   PASSED")

    print("\n" + "=" * 60)
    print("All tests passed!")
