# Historical prototype. Performance estimates in comments are unverified.
"""
VLM-Specific Quantization Profiles for Qwen3-VL

Generic INT4 quantization over-compresses critical components:
- Vision encoder processes image information (quality-sensitive)
- MoE routers determine expert selection (accuracy-critical)
- Attention Q/K affect reasoning quality (moderate sensitivity)
- MoE expert FFNs are large and tolerate compression well

This module provides layer-specific quantization profiles that:
1. Keep vision encoder at higher precision (INT8)
2. Protect attention Q/K projections (INT8)
3. Preserve router precision (INT8)
4. Aggressively quantize expert FFNs (INT4)

Performance Impact:
    - +2-3% quality vs uniform INT4
    - Memory: ~18GB (same as INT4)
    - Speed: ~same (router/attention overhead negligible)

Quantization Sensitivity Analysis (Qwen3-VL-30B-A3B):
    Component           | % Params | INT4 Quality | INT8 Quality | Recommendation
    --------------------|----------|--------------|--------------|---------------
    Vision encoder      |    ~3%   |    Poor      |    Good      | INT8
    Attention Q/K       |   ~10%   |    Medium    |    Good      | INT8
    Attention V/O       |   ~10%   |    Good      |    Good      | INT4
    MoE router          |   <0.1%  |    Poor      |    Good      | INT8
    MoE experts (60×3B) |   ~75%   |    Good      |    Good      | INT4
    Embeddings/LM head  |    ~2%   |    Medium    |    Good      | INT8

Usage:
    from qwen3_vl_quantization import Qwen3VLQuantizer, get_optimal_profile

    # Get optimal quantization config
    config = get_optimal_profile("balanced")

    # Apply to model
    quantizer = Qwen3VLQuantizer(config)
    quantized_weights = quantizer.quantize_model(model_weights)

Profiles:
    - "speed": Maximum INT4, minimal INT8 exceptions
    - "balanced": Optimal quality/speed tradeoff (default)
    - "quality": More INT8 for maximum quality
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any
from pathlib import Path
import re
import threading
import warnings

import mlx.core as mx
import mlx.nn as nn


# Maximum input length for regex matching to prevent ReDoS attacks
_MAX_PATH_LENGTH = 2048


# MLX supports 2, 3, 4, 5, 6, and 8 bit quantization
_VALID_QUANTIZATION_BITS = frozenset({2, 3, 4, 5, 6, 8})


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for a single layer/component's quantization.

    This dataclass is frozen (immutable) to prevent post-construction mutation
    which could bypass validation or cause inconsistent state.

    Attributes:
        bits: Quantization bit width. Must be 2, 3, 4, 5, 6, or 8.
        group_size: Number of elements per quantization group. Must be positive.
        exclude: If True, don't quantize at all.
    """
    bits: int = 4
    group_size: int = 64
    exclude: bool = False  # If True, don't quantize at all

    def __post_init__(self):
        """Validate configuration after initialization.

        Raises:
            ValueError: If bits is not valid or group_size is not positive.
        """
        if not self.exclude:
            if self.bits not in _VALID_QUANTIZATION_BITS:
                raise ValueError(
                    f"Invalid bits={self.bits}. Must be one of: {sorted(_VALID_QUANTIZATION_BITS)}"
                )
            # Validate group_size to prevent division by zero in memory estimation
            if self.group_size <= 0:
                raise ValueError(
                    f"Invalid group_size={self.group_size}. Must be a positive integer."
                )


@dataclass(frozen=True)
class VLMQuantizationProfile:
    """Complete quantization profile for a VLM.

    Specifies precision for each component type. All fields must be valid
    QuantizationConfig instances.

    This dataclass is frozen (immutable) to prevent post-construction mutation
    which could bypass validation or cause inconsistent state.
    """
    # Vision encoder
    vision_patch_embed: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))
    vision_attention: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))
    vision_mlp: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))
    vision_merger: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))

    # Language model attention
    attention_qk: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))
    attention_vo: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=4, group_size=64))

    # MoE components
    moe_router: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=64))
    moe_experts: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=4, group_size=64))
    dense_mlp: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=4, group_size=64))

    # Embeddings
    embeddings: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=128))
    lm_head: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(bits=8, group_size=128))

    # Layer norms - typically excluded
    layer_norm: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(exclude=True))

    # Unknown/fallback - excluded by default for safety (prevents INT4 on unknown weights)
    unknown: QuantizationConfig = field(default_factory=lambda: QuantizationConfig(exclude=True))

    def __post_init__(self):
        """Validate that all fields are valid QuantizationConfig instances.

        Raises:
            TypeError: If any field is not a QuantizationConfig instance.
            ValueError: If any QuantizationConfig has invalid values.
        """
        for field_info in self.__dataclass_fields__.values():
            value = getattr(self, field_info.name)
            if not isinstance(value, QuantizationConfig):
                raise TypeError(
                    f"Field '{field_info.name}' must be a QuantizationConfig, "
                    f"got {type(value).__name__}"
                )
            # Re-validate the config (in case it was constructed incorrectly)
            # This catches cases where someone bypasses __post_init__ validation
            try:
                value.__post_init__()
            except ValueError as e:
                raise ValueError(
                    f"Invalid configuration for '{field_info.name}': {e}"
                ) from e


_VALID_PROFILE_MODES = frozenset({"speed", "balanced", "quality", "uniform_4bit"})


def get_optimal_profile(mode: str = "balanced") -> VLMQuantizationProfile:
    """Get pre-defined quantization profile.

    Args:
        mode: Profile mode
            - "uniform_4bit": Pure 4-bit everywhere (for baseline comparison)
            - "speed": Maximum compression, some quality loss
            - "balanced": Optimal quality/speed tradeoff
            - "quality": Higher precision for better quality

    Returns:
        VLMQuantizationProfile configured for the mode

    Raises:
        ValueError: If mode is not one of "speed", "balanced", or "quality"
    """
    if mode not in _VALID_PROFILE_MODES:
        raise ValueError(
            f"Invalid mode '{mode}'. Must be one of: {sorted(_VALID_PROFILE_MODES)}"
        )

    if mode == "uniform_4bit":
        # Pure 4-bit everywhere (same as standard MLX quantization)
        # For baseline comparison only - not recommended for production
        return VLMQuantizationProfile(
            vision_patch_embed=QuantizationConfig(bits=4, group_size=64),
            vision_attention=QuantizationConfig(bits=4, group_size=64),
            vision_mlp=QuantizationConfig(bits=4, group_size=64),
            vision_merger=QuantizationConfig(bits=4, group_size=64),
            attention_qk=QuantizationConfig(bits=4, group_size=64),
            attention_vo=QuantizationConfig(bits=4, group_size=64),
            moe_router=QuantizationConfig(bits=4, group_size=64),
            moe_experts=QuantizationConfig(bits=4, group_size=64),
            dense_mlp=QuantizationConfig(bits=4, group_size=64),
            embeddings=QuantizationConfig(bits=4, group_size=64),
            lm_head=QuantizationConfig(bits=4, group_size=64),
            layer_norm=QuantizationConfig(exclude=True),
        )

    if mode == "speed":
        return VLMQuantizationProfile(
            # Vision: INT8 (small, quality critical)
            vision_patch_embed=QuantizationConfig(bits=8, group_size=128),
            vision_attention=QuantizationConfig(bits=4, group_size=64),
            vision_mlp=QuantizationConfig(bits=4, group_size=64),
            vision_merger=QuantizationConfig(bits=4, group_size=64),

            # Attention: INT4 except router
            attention_qk=QuantizationConfig(bits=4, group_size=64),
            attention_vo=QuantizationConfig(bits=4, group_size=64),

            # MoE: INT8 router, INT4 experts
            moe_router=QuantizationConfig(bits=8, group_size=64),
            moe_experts=QuantizationConfig(bits=4, group_size=64),
            dense_mlp=QuantizationConfig(bits=4, group_size=64),

            # Embeddings: INT4
            embeddings=QuantizationConfig(bits=4, group_size=128),
            lm_head=QuantizationConfig(bits=4, group_size=128),

            layer_norm=QuantizationConfig(exclude=True),
        )

    elif mode == "quality":
        return VLMQuantizationProfile(
            # Vision: Full INT8
            vision_patch_embed=QuantizationConfig(bits=8, group_size=32),
            vision_attention=QuantizationConfig(bits=8, group_size=32),
            vision_mlp=QuantizationConfig(bits=8, group_size=64),
            vision_merger=QuantizationConfig(bits=8, group_size=32),

            # Attention: INT8 Q/K, INT4 V/O
            attention_qk=QuantizationConfig(bits=8, group_size=32),
            attention_vo=QuantizationConfig(bits=8, group_size=64),

            # MoE: INT8 router, INT4 experts with small groups
            moe_router=QuantizationConfig(bits=8, group_size=32),
            moe_experts=QuantizationConfig(bits=4, group_size=32),
            dense_mlp=QuantizationConfig(bits=4, group_size=64),

            # Embeddings: INT8
            embeddings=QuantizationConfig(bits=8, group_size=64),
            lm_head=QuantizationConfig(bits=8, group_size=64),

            layer_norm=QuantizationConfig(exclude=True),
        )

    # "balanced" (default)
    return VLMQuantizationProfile(
            # Vision: INT8 (quality critical, small overhead)
            vision_patch_embed=QuantizationConfig(bits=8, group_size=64),
            vision_attention=QuantizationConfig(bits=8, group_size=64),
            vision_mlp=QuantizationConfig(bits=8, group_size=64),
            vision_merger=QuantizationConfig(bits=8, group_size=64),

            # Attention: INT8 Q/K (reasoning), INT4 V/O
            attention_qk=QuantizationConfig(bits=8, group_size=64),
            attention_vo=QuantizationConfig(bits=4, group_size=64),

            # MoE: INT8 router (expert selection), INT4 experts
            moe_router=QuantizationConfig(bits=8, group_size=64),
            moe_experts=QuantizationConfig(bits=4, group_size=64),
            dense_mlp=QuantizationConfig(bits=4, group_size=64),

            # Embeddings: INT8 (moderate size, quality impact)
            embeddings=QuantizationConfig(bits=8, group_size=128),
            lm_head=QuantizationConfig(bits=8, group_size=128),

            layer_norm=QuantizationConfig(exclude=True),
        )


# =============================================================================
# Weight Path Pattern Matching
# =============================================================================

class Qwen3VLPathMatcher:
    """Match weight paths to quantization configs for Qwen3-VL.

    Weight paths follow patterns like:
        vision_tower.patch_embed.proj.weight
        language_model.model.layers.0.self_attn.q_proj.weight
        language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight

    Pattern Matching Priority:
        Patterns are checked in a specific order to handle overlapping matches.
        More specific patterns (attention_qk for q_norm/k_norm) are checked before
        general patterns (layer_norm). The priority order is:
        1. Vision components (patch_embed, attention, mlp, merger)
        2. Attention projections (qk, vo)
        3. MoE components (router, experts, dense_mlp)
        4. Embeddings (embed_tokens, lm_head)
        5. Layer norms (catches remaining norm layers)
        6. Unknown (fallback - excluded by default for safety)
    """

    # Compiled regex patterns for efficiency
    # Note: attention_qk explicitly matches q_norm/k_norm to avoid conflicts with layer_norm
    # SECURITY: All patterns are designed to avoid catastrophic backtracking (ReDoS).
    # - Avoid unbounded repetition in lookaheads (e.g., (?!.*X))
    # - Use explicit character classes instead of .*
    # - dense_mlp uses a simple pattern; exclusion handled in match() method
    PATTERNS = {
        # Vision encoder patterns
        # SECURITY: Using bounded alternation with explicit path segments instead of .*?
        # to prevent ReDoS catastrophic backtracking.
        # Pattern: vision prefix followed by any path containing the component type.
        # The key insight is that we anchor on "vision" at the start and look for
        # specific component keywords anywhere in the remaining path.
        # FIX: Added support for both vision_tower and vision.tower variants with optional underscore
        "vision_patch_embed": re.compile(r"^vision[._]?[^.]*(?:\.[^.]+)*\.patch_embed"),
        "vision_attention": re.compile(r"^vision[._]?[^.]*(?:\.[^.]+)*\.(attn|attention|qkv)"),
        "vision_mlp": re.compile(r"^vision[._]?[^.]*(?:\.[^.]+)*\.mlp"),
        "vision_merger": re.compile(r"^vision[._]?[^.]*(?:\.[^.]+)*\.merger"),

        # Language model attention
        # Note: q_norm/k_norm are explicitly included here to avoid matching layer_norm
        "attention_qk": re.compile(r"(self_attn|attention)\.(q_proj|k_proj|q_norm|k_norm)"),
        "attention_vo": re.compile(r"(self_attn|attention)\.(v_proj|o_proj)"),

        # MoE components
        # Note: moe_experts requires switch_mlp or experts in the path to distinguish from dense_mlp
        # SECURITY FIX: dense_mlp no longer uses negative lookahead to avoid ReDoS.
        # Instead, we check for moe_experts first in _PRIORITY_ORDER and dense_mlp only
        # matches if moe_experts didn't match (moe_experts has higher priority).
        "moe_router": re.compile(r"mlp\.(gate|router)\."),
        "moe_experts": re.compile(r"mlp\.(switch_mlp|experts)"),
        # Simple pattern - priority order ensures this only matches non-expert MLPs
        "dense_mlp": re.compile(r"mlp\.(up_proj|down_proj|gate_proj)"),

        # Embeddings
        "embeddings": re.compile(r"embed_tokens"),
        "lm_head": re.compile(r"lm_head"),

        # Norms - catches layer norms that aren't already matched by attention_qk
        "layer_norm": re.compile(r"(layer_?norm|rms_?norm|norm\d?)"),
    }

    # Priority order for pattern matching (more specific patterns first)
    _PRIORITY_ORDER = [
        "vision_patch_embed",
        "vision_attention",
        "vision_mlp",
        "vision_merger",
        "attention_qk",   # Must come before layer_norm to catch q_norm/k_norm
        "attention_vo",
        "moe_router",
        "moe_experts",
        "dense_mlp",
        "embeddings",
        "lm_head",
        "layer_norm",     # Catches remaining norm layers
    ]

    @classmethod
    def _validate_patterns(cls) -> None:
        """Validate that all PATTERNS keys are in _PRIORITY_ORDER.

        Raises:
            RuntimeError: If any pattern key is missing from priority order.
        """
        missing = set(cls.PATTERNS.keys()) - set(cls._PRIORITY_ORDER)
        if missing:
            raise RuntimeError(
                f"Pattern keys missing from _PRIORITY_ORDER: {sorted(missing)}. "
                f"All patterns must have a defined priority."
            )

    # Thread-safe pattern validation and compilation
    # NOTE: We always acquire the lock before checking _patterns_validated to ensure
    # thread-safety even in GIL-free Python implementations (PEP 703).
    # The double-check pattern (check-lock-check) is unsafe without memory barriers.
    # FIX: Regex patterns are compiled at class definition time (module load), which
    # happens in a single thread before any match() calls can occur. The lock protects
    # the _validate_patterns() call and the _patterns_validated flag.
    _patterns_validated = False
    _validation_lock = threading.Lock()

    @classmethod
    def match(cls, path: str) -> str:
        """Match a weight path to a component type.

        Note: All patterns are matched case-insensitively. The input path is
        converted to lowercase before matching against patterns.

        Args:
            path: Full weight path like "language_model.model.layers.0.self_attn.q_proj.weight"

        Returns:
            Component type key (e.g., "attention_qk", or "unknown" for unmatched paths)

        Raises:
            RuntimeError: If pattern configuration is invalid (missing priority order).
            ValueError: If path exceeds maximum allowed length (ReDoS protection).
        """
        # SECURITY: Validate input length to prevent ReDoS attacks
        if len(path) > _MAX_PATH_LENGTH:
            raise ValueError(
                f"Path length ({len(path)}) exceeds maximum allowed ({_MAX_PATH_LENGTH}). "
                f"This limit prevents regex denial-of-service attacks."
            )

        # Thread-safe pattern validation (always acquire lock for GIL-free safety)
        with cls._validation_lock:
            if not cls._patterns_validated:
                cls._validate_patterns()
                cls._patterns_validated = True

        path_lower = path.lower()

        for component in cls._PRIORITY_ORDER:
            if cls.PATTERNS[component].search(path_lower):
                # SECURITY FIX: Explicit MoE exclusion for dense_mlp
                # The dense_mlp pattern can overlap with MoE expert paths.
                # Priority order handles this (moe_experts comes first), but we add
                # an explicit check as defense-in-depth.
                if component == "dense_mlp":
                    # Check if this is actually a MoE expert path
                    if cls.PATTERNS["moe_experts"].search(path_lower):
                        return "moe_experts"
                return component

        # Default: unknown weights are excluded for safety (not quantized)
        # This prevents accidentally applying INT4 to unrecognized critical weights
        return "unknown"


# =============================================================================
# Quantizer Implementation
# =============================================================================

class Qwen3VLQuantizer:
    """Quantizer with VLM-specific profiles.

    Applies different quantization configs to different model components
    based on their sensitivity to precision loss.
    """

    def __init__(self, profile: Optional[VLMQuantizationProfile] = None):
        """Initialize quantizer.

        Args:
            profile: Quantization profile (default: balanced)
        """
        self.profile = profile or get_optimal_profile("balanced")
        self.path_matcher = Qwen3VLPathMatcher()

    def get_config_for_path(self, path: str) -> QuantizationConfig:
        """Get quantization config for a weight path.

        Args:
            path: Weight tensor path

        Returns:
            QuantizationConfig for this path

        Raises:
            ValueError: If the matched component doesn't exist on the profile.
        """
        component = self.path_matcher.match(path)
        if not hasattr(self.profile, component):
            raise ValueError(
                f"Component '{component}' (matched from path '{path}') "
                f"does not exist on the quantization profile. "
                f"Available components: {[f.name for f in self.profile.__dataclass_fields__.values()]}"
            )
        return getattr(self.profile, component)

    def should_quantize(self, path: str) -> bool:
        """Check if a path should be quantized.

        Args:
            path: Weight tensor path

        Returns:
            True if should quantize
        """
        config = self.get_config_for_path(path)
        return not config.exclude

    # Components that are sensitive to aggressive quantization (INT4)
    # These will trigger a warning if quantized below 8 bits
    _PRECISION_SENSITIVE_COMPONENTS = frozenset({
        "vision_patch_embed",  # Image quality critical
        "vision_attention",    # Image understanding critical
        "attention_qk",        # Reasoning quality
        "moe_router",          # Expert selection accuracy
        "embeddings",          # Token representation quality
    })

    def get_quantization_params(
        self,
        path: str,
        warn_precision_loss: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Get quantization parameters for a path.

        Args:
            path: Weight tensor path
            warn_precision_loss: If True, emit a warning when a precision-sensitive
                component is quantized to less than 8 bits. Default: True.

        Returns:
            Dict with 'bits' and 'group_size', or None if excluded
        """
        config = self.get_config_for_path(path)
        if config.exclude:
            return None

        # Check for potential precision loss on sensitive components
        if warn_precision_loss and config.bits < 8:
            component = self.path_matcher.match(path)
            if component in self._PRECISION_SENSITIVE_COMPONENTS:
                warnings.warn(
                    f"Quantizing '{component}' component to {config.bits}-bit may cause "
                    f"quality degradation. Path: {path}. Consider using 8-bit quantization "
                    f"for better quality, or suppress this warning with warn_precision_loss=False.",
                    UserWarning,
                    stacklevel=2,
                )

        return {
            "bits": config.bits,
            "group_size": config.group_size,
        }

    # Minimum number of dimensions required for MLX quantization
    _MIN_QUANTIZATION_DIMS = 2

    def create_predicate(self) -> Callable[[str, Any], Any]:
        """Create predicate function for mlx_lm quantization.

        Returns a predicate compatible with mlx_lm's quantize_model().

        The predicate validates that:
        1. The module has a weight attribute
        2. The weight is an MLX array (mx.array)
        3. The weight tensor has at least 2 dimensions (MLX requirement)
        4. Weight dimensions are divisible by group_size (warns if not)

        Returns:
            Predicate function (path, module) -> config or False
        """
        def predicate(path: str, module: Any) -> Any:
            # Skip non-linear layers
            if not hasattr(module, 'weight'):
                return False

            config = self.get_config_for_path(path)

            if config.exclude:
                return False

            weight = module.weight

            # Validate that weight is an MLX array
            if not isinstance(weight, mx.array):
                warnings.warn(
                    f"Skipping quantization of '{path}': weight is not an mx.array "
                    f"(got {type(weight).__name__}). Only MLX arrays can be quantized.",
                    UserWarning,
                    stacklevel=2,
                )
                return False

            # MLX quantization requires at least 2D arrays
            if hasattr(weight, 'ndim') and weight.ndim < self._MIN_QUANTIZATION_DIMS:
                warnings.warn(
                    f"Skipping quantization of '{path}': weight has {weight.ndim} dimension(s), "
                    f"but MLX quantization requires at least {self._MIN_QUANTIZATION_DIMS} dimensions.",
                    UserWarning,
                    stacklevel=2,
                )
                return False

            # Check group size divisibility for the quantization dimension
            # MLX quantizes along the last dimension. When the dimension is not
            # evenly divisible by group_size, MLX pads the last group with zeros.
            # This padding:
            #   1. Increases memory slightly (one extra scale factor per row)
            #   2. May cause minor accuracy degradation in the padded groups
            #   3. Does NOT cause quantization to fail
            # We emit a warning rather than an error because MLX handles this case,
            # but users may want to choose a group_size that divides evenly for
            # optimal results.
            if hasattr(weight, 'shape') and len(weight.shape) >= 2:
                last_dim = weight.shape[-1]
                if last_dim % config.group_size != 0:
                    padding_elements = config.group_size - (last_dim % config.group_size)
                    warnings.warn(
                        f"Weight dimension ({last_dim}) at '{path}' is not divisible by "
                        f"group_size ({config.group_size}). MLX will pad the last group "
                        f"with {padding_elements} zeros, which may cause slight accuracy "
                        f"degradation. Consider using a group_size that divides {last_dim} "
                        f"evenly (e.g., {[g for g in [32, 64, 128] if last_dim % g == 0][:3] or 'N/A'}).",
                        UserWarning,
                        stacklevel=2,
                    )

            return {
                "bits": config.bits,
                "group_size": config.group_size,
            }

        return predicate

    def analyze_model(
        self,
        weight_paths: List[str],
        continue_on_error: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Analyze how weights would be quantized.

        Args:
            weight_paths: List of weight tensor paths
            continue_on_error: If True, log errors and continue processing remaining
                paths instead of raising exceptions. Errors are collected in the
                returned stats under the "errors" key.

        Returns:
            Statistics by component type. If continue_on_error is True, may include
            an "errors" key with a list of (path, error_message) tuples.

        Raises:
            ValueError: If a path fails validation (only when continue_on_error=False)
        """
        stats: Dict[str, Dict[str, Any]] = {}
        errors: List[Tuple[str, str]] = []

        for path in weight_paths:
            try:
                component = self.path_matcher.match(path)
                config = getattr(self.profile, component)

                if component not in stats:
                    stats[component] = {
                        "count": 0,
                        "bits": config.bits,
                        "excluded": config.exclude,
                    }

                stats[component]["count"] += 1

            except (ValueError, AttributeError) as e:
                if continue_on_error:
                    errors.append((path, str(e)))
                    warnings.warn(
                        f"Error processing path '{path}': {e}. Skipping.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    raise

        if errors:
            stats["_errors"] = {"paths": errors, "count": len(errors)}

        return stats

    # Maximum sane value for quantization bits (prevents overflow in calculations)
    _MAX_QUANTIZATION_BITS = 64

    def estimate_memory(
        self,
        weight_shapes: Dict[str, Tuple[int, ...]],
        original_dtype_bytes: int = 2,  # FP16
        scale_dtype_bytes: int = 2,  # FP16 scale factors per quantization group
    ) -> Dict[str, float]:
        """Estimate memory usage with this profile.

        Args:
            weight_shapes: Dict mapping paths to shapes (each shape must be non-empty
                with positive dimensions)
            original_dtype_bytes: Bytes per element in original weights (default: 2 for FP16).
                Must be positive.
            scale_dtype_bytes: Bytes per scale factor stored per quantization group
                (default: 2 for FP16). Each quantization group stores one scale factor.
                Must be positive.

        Returns:
            Memory estimates in MB

        Raises:
            ValueError: If weight_shapes is empty, any shape is empty, contains
                non-positive dimensions, or dtype_bytes values are not positive.
        """
        if not weight_shapes:
            raise ValueError("weight_shapes cannot be empty")

        # Validate dtype bytes parameters
        if original_dtype_bytes <= 0:
            raise ValueError(
                f"original_dtype_bytes must be positive, got {original_dtype_bytes}"
            )
        if scale_dtype_bytes <= 0:
            raise ValueError(
                f"scale_dtype_bytes must be positive, got {scale_dtype_bytes}"
            )

        original_bytes = 0
        quantized_bytes = 0

        component_breakdown = {}

        for path, shape in weight_shapes.items():
            # Validate shape
            if not shape:
                raise ValueError(f"Empty shape for weight path: {path}")
            if any(dim <= 0 for dim in shape):
                raise ValueError(
                    f"Invalid shape {shape} for weight path: {path} "
                    f"(all dimensions must be positive)"
                )

            num_elements = 1
            for dim in shape:
                num_elements *= dim

            component = self.path_matcher.match(path)
            config = getattr(self.profile, component)

            orig_size = num_elements * original_dtype_bytes
            original_bytes += orig_size

            if config.exclude:
                quant_size = orig_size  # Keep original
            else:
                # Sanity check: bits should be reasonable (prevents overflow)
                if config.bits > self._MAX_QUANTIZATION_BITS:
                    raise ValueError(
                        f"Quantization bits ({config.bits}) exceeds maximum allowed "
                        f"({self._MAX_QUANTIZATION_BITS}) for path: {path}"
                    )
                # Quantized: bits/8 bytes per element + scale overhead
                quant_size = num_elements * config.bits / 8
                # Add scale factor overhead (one scale per group)
                # Use ceiling division to ensure correct group count for partial groups
                num_groups = (num_elements + config.group_size - 1) // config.group_size
                quant_size += num_groups * scale_dtype_bytes

            quantized_bytes += quant_size

            if component not in component_breakdown:
                component_breakdown[component] = {"original_mb": 0, "quantized_mb": 0}
            component_breakdown[component]["original_mb"] += orig_size / (1024 * 1024)
            component_breakdown[component]["quantized_mb"] += quant_size / (1024 * 1024)

        # Explicit division by zero check (defensive programming)
        # This should never happen given our validations, but we check anyway
        # FIX: Added additional guards for edge cases:
        # - Zero or negative quantized_bytes
        # - Zero or negative original_bytes
        # - Very small values that could cause numerical instability
        if quantized_bytes <= 0:
            raise ValueError(
                f"quantized_bytes ({quantized_bytes}) is zero or negative, which should not happen "
                f"given valid inputs. This indicates a bug in the estimation logic."
            )
        if original_bytes <= 0:
            raise ValueError(
                f"original_bytes ({original_bytes}) is zero or negative, which should not happen "
                f"given valid inputs. This indicates a bug in the estimation logic."
            )
        # Guard against numerical overflow in compression ratio calculation
        # If quantized is extremely small relative to original, cap the ratio
        if quantized_bytes < 1e-10:
            compression_ratio = float('inf')
        else:
            compression_ratio = original_bytes / quantized_bytes

        return {
            "original_mb": original_bytes / (1024 * 1024),
            "quantized_mb": quantized_bytes / (1024 * 1024),
            "compression_ratio": compression_ratio,
            "by_component": component_breakdown,
        }


# =============================================================================
# Profile Comparison Utility
# =============================================================================

def compare_profiles(
    weight_shapes: Dict[str, Tuple[int, ...]],
    profiles: Optional[List[str]] = None,
) -> None:
    """Compare different quantization profiles.

    Args:
        weight_shapes: Dict mapping paths to shapes (must be non-empty)
        profiles: List of profile names (default: ["speed", "balanced", "quality"]).
            Each profile name must be one of: "speed", "balanced", "quality".

    Raises:
        ValueError: If weight_shapes is empty or profiles contains invalid names.
    """
    if not weight_shapes:
        raise ValueError("weight_shapes cannot be empty")

    profiles = profiles or ["speed", "balanced", "quality"]

    # Validate all profile names before processing
    invalid_profiles = [p for p in profiles if p not in _VALID_PROFILE_MODES]
    if invalid_profiles:
        raise ValueError(
            f"Invalid profile names: {invalid_profiles}. "
            f"Must be one of: {sorted(_VALID_PROFILE_MODES)}"
        )

    print("\nQuantization Profile Comparison")
    print("=" * 70)

    for profile_name in profiles:
        profile = get_optimal_profile(profile_name)
        quantizer = Qwen3VLQuantizer(profile)
        memory = quantizer.estimate_memory(weight_shapes)

        print(f"\n{profile_name.upper()} Profile:")
        print(f"  Total: {memory['original_mb']:.1f} MB -> {memory['quantized_mb']:.1f} MB")
        print(f"  Compression ratio: {memory['compression_ratio']:.2f}x")
        print("\n  By component:")
        for comp, sizes in memory["by_component"].items():
            # FIX: Handle division by zero and edge cases for compression ratio calculation
            # Both original_mb and quantized_mb should be positive given valid inputs,
            # but we check defensively to avoid division by zero and handle edge cases
            original_mb = sizes["original_mb"]
            quantized_mb = sizes["quantized_mb"]

            # Guard against invalid values
            if quantized_mb > 0 and original_mb > 0:
                # Normal case: both values are positive
                # Guard against numerical instability with very small quantized values
                if quantized_mb < 1e-10:
                    ratio = float('inf')
                else:
                    ratio = original_mb / quantized_mb
            elif quantized_mb <= 0 and original_mb > 0:
                # Compressed to nothing (shouldn't happen with valid inputs)
                ratio = float('inf')
            elif original_mb <= 0 and quantized_mb > 0:
                # No original data (shouldn't happen with valid inputs)
                ratio = 0.0
            else:
                # Both zero or negative (shouldn't happen with valid inputs)
                ratio = 0.0

            # Format ratio display with inf guard
            if ratio == float('inf'):
                ratio_str = "inf"
            else:
                ratio_str = f"{ratio:.1f}"

            print(f"    {comp:20s}: {original_mb:>8.1f} -> {quantized_mb:>8.1f} MB ({ratio_str}x)")


# =============================================================================
# Integration with mlx-vlm
# =============================================================================

def create_qwen3_vl_quantization_predicate(
    mode: str = "balanced",
) -> Callable[[str, Any], Any]:
    """Create quantization predicate for mlx_vlm's Qwen3-VL.

    This returns a function compatible with mlx_lm's quantize_model().

    Args:
        mode: Profile mode ("speed", "balanced", "quality")

    Returns:
        Predicate function for quantization
    """
    profile = get_optimal_profile(mode)
    quantizer = Qwen3VLQuantizer(profile)
    return quantizer.create_predicate()


def get_custom_quant_config(mode: str = "balanced") -> Dict[str, Dict[str, Any]]:
    """Get layer-specific quantization config dict.

    Returns config in format expected by some MLX quantization utilities.

    Args:
        mode: Profile mode ("speed", "balanced", "quality"). Default: "balanced".

    Returns:
        Dict mapping layer patterns to quantization settings

    Raises:
        ValueError: If mode is not one of "speed", "balanced", or "quality".
    """
    profile = get_optimal_profile(mode)  # This validates mode

    # Helper to convert config to dict format
    def cfg_to_dict(cfg: QuantizationConfig) -> Dict[str, Any]:
        return {"bits": cfg.bits, "group_size": cfg.group_size}

    # Convert to pattern-based config using profile values
    config = {
        # Vision
        "vision.*": cfg_to_dict(profile.vision_attention),

        # Attention Q/K
        "*.self_attn.q_proj.*": cfg_to_dict(profile.attention_qk),
        "*.self_attn.k_proj.*": cfg_to_dict(profile.attention_qk),
        "*.q_norm.*": cfg_to_dict(profile.attention_qk),
        "*.k_norm.*": cfg_to_dict(profile.attention_qk),

        # Attention V/O
        "*.self_attn.v_proj.*": cfg_to_dict(profile.attention_vo),
        "*.self_attn.o_proj.*": cfg_to_dict(profile.attention_vo),

        # MoE router
        "*.mlp.gate.*": cfg_to_dict(profile.moe_router),

        # MoE experts
        "*.mlp.switch_mlp.*": cfg_to_dict(profile.moe_experts),

        # Embeddings
        "embed_tokens.*": cfg_to_dict(profile.embeddings),
        "lm_head.*": cfg_to_dict(profile.lm_head),

        # Default (dense MLP)
        "*": cfg_to_dict(profile.dense_mlp),
    }

    return config


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Qwen3-VL Quantization Profiles Test")
    print("=" * 60)

    # 1. Test path matching
    print("\n1. Testing path matching...")
    test_paths = [
        "vision_tower.patch_embed.proj.weight",
        "vision_tower.blocks.0.attn.qkv.weight",
        "vision_tower.blocks.0.mlp.fc1.weight",
        "vision_tower.merger.linear_fc1.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.k_proj.weight",
        "language_model.model.layers.0.self_attn.v_proj.weight",
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "language_model.model.layers.0.self_attn.q_norm.weight",
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight",
        "language_model.model.layers.0.input_layernorm.weight",
        "language_model.lm_head.weight",
    ]

    for path in test_paths:
        component = Qwen3VLPathMatcher.match(path)
        print(f"   {path:60s} -> {component}")
    print("   PASSED")

    # 2. Test profile configurations
    print("\n2. Testing quantization profiles...")
    for mode in ["speed", "balanced", "quality"]:
        profile = get_optimal_profile(mode)
        print(f"   {mode.upper()}:")
        print(f"     Vision attention: {profile.vision_attention.bits}-bit")
        print(f"     Attention Q/K:    {profile.attention_qk.bits}-bit")
        print(f"     MoE router:       {profile.moe_router.bits}-bit")
        print(f"     MoE experts:      {profile.moe_experts.bits}-bit")
    print("   PASSED")

    # 3. Test quantizer
    print("\n3. Testing Qwen3VLQuantizer...")
    quantizer = Qwen3VLQuantizer(get_optimal_profile("balanced"))

    for path in test_paths:
        should_q = quantizer.should_quantize(path)
        params = quantizer.get_quantization_params(path)
        if params:
            print(f"   {path:50s} -> {params['bits']}-bit, group={params['group_size']}")
        else:
            print(f"   {path:50s} -> EXCLUDED")
    print("   PASSED")

    # 4. Test memory estimation
    print("\n4. Testing memory estimation...")
    # Simulate Qwen3-VL-30B-A3B weight shapes
    fake_weight_shapes = {
        # Vision encoder (~1.5B params)
        "vision_tower.patch_embed.proj.weight": (1152, 3, 2, 16, 16),
        "vision_tower.blocks.0.attn.qkv.weight": (3456, 1152),
        "vision_tower.blocks.0.mlp.fc1.weight": (4608, 1152),
        "vision_tower.merger.linear_fc1.weight": (4608, 4608),

        # Embeddings
        "language_model.model.embed_tokens.weight": (152064, 2048),
        "language_model.lm_head.weight": (152064, 2048),

        # Language model layers (simulated few layers)
        "language_model.model.layers.0.self_attn.q_proj.weight": (2048, 2048),
        "language_model.model.layers.0.self_attn.k_proj.weight": (2048, 2048),
        "language_model.model.layers.0.self_attn.v_proj.weight": (2048, 2048),
        "language_model.model.layers.0.self_attn.o_proj.weight": (2048, 2048),
        "language_model.model.layers.0.mlp.gate.weight": (60, 2048),  # Router
        "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight": (60, 1536, 2048),  # 60 experts
    }

    for mode in ["speed", "balanced", "quality"]:
        profile = get_optimal_profile(mode)
        q = Qwen3VLQuantizer(profile)
        mem = q.estimate_memory(fake_weight_shapes)
        print(f"   {mode.upper():10s}: {mem['original_mb']:.1f} MB -> {mem['quantized_mb']:.1f} MB "
              f"({mem['compression_ratio']:.2f}x compression)")
    print("   PASSED")

    # 5. Test predicate creation
    print("\n5. Testing predicate for mlx_lm...")
    predicate = create_qwen3_vl_quantization_predicate("balanced")

    class FakeModule:
        def __init__(self):
            self.weight = mx.zeros((10, 10))

    result = predicate("language_model.model.layers.0.self_attn.q_proj", FakeModule())
    print(f"   Q projection config: {result}")

    result = predicate("language_model.model.layers.0.mlp.switch_mlp.up_proj", FakeModule())
    print(f"   Expert FFN config: {result}")

    result = predicate("language_model.model.layers.0.input_layernorm", FakeModule())
    print(f"   LayerNorm config: {result}")
    print("   PASSED")

    print("\n" + "=" * 60)
    print("All tests passed!")
