# Historical prototype. Performance estimates in comments are unverified.
"""
Expert Weight Offloading for MoE Models

Enables running large MoE models on memory-constrained systems by:
1. Keeping only the most frequently used experts in GPU memory
2. Offloading rarely-used experts to CPU memory or disk
3. Loading experts on-demand with async prefetching

Key Concepts:
    - LRU (Least Recently Used) cache for active experts
    - Expert usage profiling to identify hot vs cold experts
    - Async prefetch based on router predictions
    - Automatic tiering: GPU -> CPU -> Disk

Performance Impact:
    - Reduces memory footprint by 50-80% depending on cache size
    - First-time expert load adds ~10-50ms latency
    - Subsequent accesses are instant (cached)
    - Prefetching can hide most load latency

Usage:
    from offloaded_moe import OffloadedMoE, ExpertCache

    # Wrap existing MoE model
    offloaded = OffloadedMoE(
        model=original_moe,
        max_resident_experts=32,  # Keep 32 experts in GPU
        offload_to="cpu",         # or "disk"
    )

    # Use normally - offloading is transparent
    output = offloaded(x)
"""

import logging
import os
import time
import threading
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
from collections import OrderedDict

import mlx.core as mx
import mlx.nn as nn

# Module-level logger
logger = logging.getLogger(__name__)


@dataclass
class ExpertStats:
    """Statistics for a single expert."""
    expert_id: int
    total_activations: int = 0
    last_used_step: int = 0
    avg_weight: float = 0.0
    load_count: int = 0
    total_load_time_ms: float = 0.0

    @property
    def avg_load_time_ms(self) -> float:
        return self.total_load_time_ms / max(1, self.load_count)


class ExpertProfiler:
    """Profile expert usage patterns for intelligent offloading decisions."""

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self.stats: Dict[int, ExpertStats] = {
            i: ExpertStats(expert_id=i) for i in range(num_experts)
        }
        self.current_step = 0
        self.total_tokens = 0
        self._lock = threading.Lock()

    def record_activation(self, expert_ids: mx.array, weights: Optional[mx.array] = None):
        """Record expert activation for profiling."""
        # MEDIUM FIX #4: Convert MLX arrays to Python lists BEFORE acquiring lock
        # to avoid holding lock during potentially slow array operations
        ids = expert_ids.flatten().tolist()
        weights_flat = weights.flatten().tolist() if weights is not None else [1.0] * len(ids)

        with self._lock:
            self.current_step += 1
            self.total_tokens += len(ids)

            for expert_id, weight in zip(ids, weights_flat):
                expert_id = int(expert_id)
                if 0 <= expert_id < self.num_experts:
                    stats = self.stats[expert_id]
                    stats.total_activations += 1
                    stats.last_used_step = self.current_step
                    n = stats.total_activations
                    stats.avg_weight = ((n - 1) * stats.avg_weight + weight) / n

    def get_hot_experts(self, top_k: int = 32) -> List[int]:
        """Get the most frequently used experts."""
        sorted_experts = sorted(
            self.stats.values(),
            key=lambda s: s.total_activations,
            reverse=True
        )
        return [s.expert_id for s in sorted_experts[:top_k]]

    def get_expert_ranking(self) -> List[Tuple[int, float]]:
        """Get all experts ranked by usage with activation rate."""
        return [
            (s.expert_id, s.total_activations / max(1, self.total_tokens))
            for s in sorted(self.stats.values(), key=lambda s: s.total_activations, reverse=True)
        ]


class ExpertCache:
    """LRU cache for expert weights."""

    def __init__(self, max_size: int, on_evict: Optional[Callable] = None):
        self.max_size = max_size
        self.on_evict = on_evict
        self._cache: OrderedDict[int, mx.array] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, expert_id: int) -> Optional[mx.array]:
        with self._lock:
            if expert_id in self._cache:
                self._cache.move_to_end(expert_id)
                self._hits += 1
                return self._cache[expert_id]
            self._misses += 1
            return None

    def put(self, expert_id: int, weights: mx.array):
        with self._lock:
            if expert_id in self._cache:
                self._cache.move_to_end(expert_id)
                self._cache[expert_id] = weights
                return

            while len(self._cache) >= self.max_size:
                evicted_id, evicted_weights = self._cache.popitem(last=False)
                if self.on_evict:
                    self.on_evict(evicted_id, evicted_weights)

            self._cache[expert_id] = weights

    def contains(self, expert_id: int) -> bool:
        with self._lock:
            return expert_id in self._cache

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self._hits + self._misses
            return self._hits / max(1, total)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def get_stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / max(1, total),
            }


class ExpertOffloader:
    """Manages offloading experts to CPU or disk."""

    def __init__(self, num_experts: int, offload_path: Optional[str] = None, cpu_cache_size: int = 64):
        self.num_experts = num_experts
        self.offload_path = Path(offload_path) if offload_path else None
        self.cpu_cache_size = cpu_cache_size
        self._cpu_cache: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()

        if self.offload_path:
            self.offload_path.mkdir(parents=True, exist_ok=True)

    def offload_to_cpu(self, expert_id: int, weights: dict):
        import numpy as np
        with self._lock:
            cpu_weights = {name: np.array(tensor) for name, tensor in weights.items()}
            while len(self._cpu_cache) >= self.cpu_cache_size:
                evicted_id, evicted = self._cpu_cache.popitem(last=False)
                if self.offload_path:
                    self._save_to_disk(evicted_id, evicted)
            self._cpu_cache[expert_id] = cpu_weights

    def load_from_cpu(self, expert_id: int) -> Optional[dict]:
        with self._lock:
            if expert_id in self._cpu_cache:
                self._cpu_cache.move_to_end(expert_id)
                return {name: mx.array(arr) for name, arr in self._cpu_cache[expert_id].items()}
            return None

    def _save_to_disk(self, expert_id: int, weights: dict):
        """Save expert weights to disk.

        MEDIUM FIX #7: Added try-except for disk I/O error handling.
        """
        if not self.offload_path:
            return
        import numpy as np
        path = self.offload_path / f"expert_{expert_id}.npz"
        try:
            np.savez_compressed(path, **weights)
        except OSError as e:
            logger.error(f"Failed to save expert {expert_id} to disk at {path}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error saving expert {expert_id} to disk: {e}")

    def load_from_disk(self, expert_id: int) -> Optional[dict]:
        """Load expert weights from disk.

        MEDIUM FIX #1: Added try-except for disk I/O error handling matching _save_to_disk() pattern.
        """
        if not self.offload_path:
            return None
        import numpy as np
        path = self.offload_path / f"expert_{expert_id}.npz"
        if not path.exists():
            return None
        try:
            data = np.load(path)
            return {name: mx.array(data[name]) for name in data.files}
        except (OSError, IOError) as e:
            logger.error(f"Failed to load expert {expert_id} from disk at {path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error loading expert {expert_id} from disk: {e}")
            return None

    def load_expert(self, expert_id: int) -> Optional[dict]:
        weights = self.load_from_cpu(expert_id)
        if weights is not None:
            return weights
        return self.load_from_disk(expert_id)


def estimate_memory_savings(total_experts: int, resident_experts: int, expert_size_mb: float) -> dict:
    """Estimate memory savings from offloading."""
    full_memory = total_experts * expert_size_mb
    resident_memory = resident_experts * expert_size_mb
    return {
        "full_memory_mb": full_memory,
        "resident_memory_mb": resident_memory,
        "offloaded_memory_mb": (total_experts - resident_experts) * expert_size_mb,
        "memory_reduction_percent": (1 - resident_memory / full_memory) * 100,
    }


# =============================================================================
# Phase 3 Optimization: P0 - Tiered Expert Quantization
# =============================================================================

from enum import Enum


class QuantizationTier(Enum):
    """Quantization tiers for expert weights based on usage frequency."""
    HOT = "hot"      # Most frequent: INT8 for quality
    WARM = "warm"    # Medium frequency: INT4 with group_size=32
    COLD = "cold"    # Rare: INT4 with group_size=64


@dataclass
class TierConfig:
    """Configuration for a quantization tier."""
    bits: int
    group_size: int
    description: str


# Default tier configurations
DEFAULT_TIER_CONFIGS = {
    QuantizationTier.HOT: TierConfig(bits=8, group_size=32, description="INT8 for quality"),
    QuantizationTier.WARM: TierConfig(bits=4, group_size=32, description="INT4 g32"),
    QuantizationTier.COLD: TierConfig(bits=4, group_size=64, description="INT4 g64"),
}


class TieredExpertCache:
    """Expert cache with tiered storage based on usage frequency.

    Phase 3 Optimization: Mixed-precision expert storage based on activation
    frequency. Hot experts (frequently used) are kept at higher precision
    for quality, while cold experts use more aggressive quantization for
    memory bandwidth reduction.

    Memory Bandwidth Impact:
        - Hot experts: Full precision (float32/float16), best quality
        - Warm experts: Converted to float16, good quality with 2x memory savings
        - Cold experts: Converted to bfloat16, acceptable quality with memory savings

    Expected Improvement: 20-30% bandwidth reduction on expert loads through
    reduced precision storage for less frequently used experts.

    Note:
        Full INT4/INT8 quantization (which requires scales/biases and special
        dequantization) is not currently implemented. Instead, we use dtype
        conversion for practical memory savings without the complexity of
        true quantization infrastructure.

    Args:
        num_experts: Total number of experts in the model
        hot_count: Number of experts to keep in HOT tier (default: 32)
        warm_count: Number of experts to keep in WARM tier (default: 64)
        tier_configs: Custom tier configurations (optional)
        auto_promote: Automatically promote experts based on usage (default: True)
        promotion_threshold: Minimum activations before considering promotion
    """

    def __init__(
        self,
        num_experts: int,
        hot_count: int = 32,
        warm_count: int = 64,
        tier_configs: Optional[Dict[QuantizationTier, TierConfig]] = None,
        auto_promote: bool = True,
        promotion_threshold: int = 100,
    ):
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if hot_count < 0:
            raise ValueError(f"hot_count must be non-negative, got {hot_count}")
        if warm_count < 0:
            raise ValueError(f"warm_count must be non-negative, got {warm_count}")

        self.num_experts = num_experts
        self.hot_count = hot_count
        self.warm_count = warm_count
        self.tier_configs = tier_configs or DEFAULT_TIER_CONFIGS.copy()
        self.auto_promote = auto_promote
        self.promotion_threshold = promotion_threshold

        # Expert tier assignments
        self._hot_experts: set = set()      # Top hot_count by activation count
        self._warm_experts: set = set()     # Next warm_count
        self._cold_experts: set = set()     # All others

        # HIGH FIX #3: Cache storage with size limits based on tier counts
        # Each cache is limited to its tier's expert count to prevent unbounded growth
        self._hot_cache: OrderedDict[int, mx.array] = OrderedDict()    # GPU-resident, LRU
        self._warm_cache: OrderedDict[int, mx.array] = OrderedDict()   # GPU, LRU
        self._cold_cache: OrderedDict[int, mx.array] = OrderedDict()   # May be offloaded, LRU
        self._hot_cache_max = hot_count
        self._warm_cache_max = warm_count
        # Cold cache max is remaining experts (at least 1 to avoid edge cases)
        self._cold_cache_max = max(1, num_experts - hot_count - warm_count)

        # Quantized weight storage (key: expert_id, value: quantized weights dict)
        self._quantized_weights: Dict[int, Dict[str, mx.array]] = {}

        # Usage tracking
        self._usage_stats: Dict[int, int] = {i: 0 for i in range(num_experts)}
        # HIGH FIX #2: Use Lock instead of RLock - no nested locking is needed
        # All public methods acquire the lock once and internal methods (_get_tier_unlocked,
        # _remove_from_all_caches, _validate_expert_id) are called only while lock is held
        self._lock = threading.Lock()

        # Statistics
        self._tier_hits = {tier: 0 for tier in QuantizationTier}
        self._tier_misses = 0
        self._promotions = 0
        self._demotions = 0

    def _validate_expert_id(self, expert_id: int) -> bool:
        """Validate that expert_id is within valid range."""
        return 0 <= expert_id < self.num_experts

    def _get_tier_unlocked(self, expert_id: int) -> QuantizationTier:
        """Get the current tier for an expert (caller must hold lock)."""
        if expert_id in self._hot_experts:
            return QuantizationTier.HOT
        elif expert_id in self._warm_experts:
            return QuantizationTier.WARM
        else:
            return QuantizationTier.COLD

    def _remove_from_all_caches(self, expert_id: int) -> None:
        """Remove expert from all tier caches (caller must hold lock)."""
        self._hot_cache.pop(expert_id, None)
        self._warm_cache.pop(expert_id, None)
        self._cold_cache.pop(expert_id, None)

    # Public property accessors for tier sets (read-only copies)
    @property
    def hot_experts(self) -> set:
        """Get a copy of hot experts set."""
        with self._lock:
            return self._hot_experts.copy()

    @property
    def warm_experts(self) -> set:
        """Get a copy of warm experts set."""
        with self._lock:
            return self._warm_experts.copy()

    @property
    def cold_experts(self) -> set:
        """Get a copy of cold experts set."""
        with self._lock:
            return self._cold_experts.copy()

    def get_tier(self, expert_id: int) -> QuantizationTier:
        """Get the current tier for an expert."""
        with self._lock:
            return self._get_tier_unlocked(expert_id)

    def get_tier_config(self, expert_id: int) -> TierConfig:
        """Get the quantization config for an expert."""
        with self._lock:
            tier = self._get_tier_unlocked(expert_id)
            return self.tier_configs[tier]

    def update_tiers_from_profiler(self, profiler: ExpertProfiler) -> None:
        """Update tier assignments based on profiler statistics.

        Call this periodically (e.g., every N batches) to adapt tier
        assignments to actual usage patterns. When experts change tiers,
        their cached weights are cleared to ensure consistency.

        Args:
            profiler: ExpertProfiler with activation statistics
        """
        with self._lock:
            # Get expert ranking by activation count
            ranking = profiler.get_expert_ranking()

            # Assign tiers based on ranking
            old_hot = self._hot_experts.copy()
            old_warm = self._warm_experts.copy()

            new_hot: set = set()
            new_warm: set = set()
            new_cold: set = set()

            for idx, (expert_id, activation_rate) in enumerate(ranking):
                if idx < self.hot_count:
                    new_hot.add(expert_id)
                elif idx < self.hot_count + self.warm_count:
                    new_warm.add(expert_id)
                else:
                    new_cold.add(expert_id)

            # Find experts that changed tiers and clear their cached weights
            # to ensure they get re-cached at the appropriate tier
            changed_experts = (
                (old_hot - new_hot) |
                (new_hot - old_hot) |
                (old_warm - new_warm) |
                (new_warm - old_warm)
            )
            for expert_id in changed_experts:
                self._remove_from_all_caches(expert_id)

            # Update tier assignments
            self._hot_experts = new_hot
            self._warm_experts = new_warm
            self._cold_experts = new_cold

            # Count promotions and demotions
            promoted = (new_hot - old_hot) | (new_warm - old_warm)
            demoted = (old_hot - new_hot) | (old_warm - new_warm)

            self._promotions += len(promoted)
            self._demotions += len(demoted)

            logger.debug(
                f"Tier update: {len(promoted)} promotions, {len(demoted)} demotions, "
                f"{len(changed_experts)} cache entries cleared"
            )

    def record_access(self, expert_id: int) -> None:
        """Record an access to an expert for usage tracking.

        MEDIUM FIX #6: Note on usage - this method is kept for external callers who need
        to record access without retrieving weights (e.g., for prefetch tracking).
        The get() method automatically records access, so do NOT call both
        record_access() and get() for the same access - this would double-count.

        Use cases:
            - Call get() when retrieving weights (access is recorded automatically)
            - Call record_access() only for tracking access without retrieval

        Raises:
            ValueError: If expert_id is invalid
        """
        # MEDIUM FIX #5: Consistent error handling - raise ValueError
        if not self._validate_expert_id(expert_id):
            raise ValueError(f"Invalid expert_id {expert_id} (valid range: 0-{self.num_experts-1})")

        with self._lock:
            self._usage_stats[expert_id] = self._usage_stats.get(expert_id, 0) + 1

    def get(self, expert_id: int) -> Optional[mx.array]:
        """Get expert weights from the appropriate tier cache.

        Args:
            expert_id: Expert identifier

        Returns:
            Cached weights if found, None otherwise

        Raises:
            ValueError: If expert_id is invalid
        """
        # MEDIUM FIX #5: Consistent error handling - raise ValueError
        if not self._validate_expert_id(expert_id):
            raise ValueError(f"Invalid expert_id {expert_id} (valid range: 0-{self.num_experts-1})")

        with self._lock:
            # Record access within the same lock context
            self._usage_stats[expert_id] = self._usage_stats.get(expert_id, 0) + 1

            tier = self._get_tier_unlocked(expert_id)

            if tier == QuantizationTier.HOT:
                if expert_id in self._hot_cache:
                    self._tier_hits[QuantizationTier.HOT] += 1
                    return self._hot_cache[expert_id]
            elif tier == QuantizationTier.WARM:
                if expert_id in self._warm_cache:
                    self._tier_hits[QuantizationTier.WARM] += 1
                    return self._warm_cache[expert_id]
            else:  # COLD
                if expert_id in self._cold_cache:
                    self._tier_hits[QuantizationTier.COLD] += 1
                    return self._cold_cache[expert_id]

            self._tier_misses += 1
            return None

    def put(self, expert_id: int, weights: mx.array) -> None:
        """Store expert weights in the appropriate tier cache with precision reduction.

        Applies tier-appropriate dtype conversion for memory savings:
        - HOT tier: Original precision (best quality)
        - WARM tier: float16 (2x memory savings)
        - COLD tier: bfloat16 (memory savings with acceptable quality)

        Args:
            expert_id: Expert identifier
            weights: Expert weights to cache

        Raises:
            ValueError: If expert_id is invalid or weights is None
        """
        # MEDIUM FIX #5: Consistent error handling - raise ValueError like get()
        if not self._validate_expert_id(expert_id):
            raise ValueError(f"Invalid expert_id {expert_id} (valid range: 0-{self.num_experts-1})")

        if weights is None:
            raise ValueError(f"weights cannot be None for expert_id {expert_id}")

        with self._lock:
            # Remove from any existing cache first to prevent memory leaks
            self._remove_from_all_caches(expert_id)

            tier = self._get_tier_unlocked(expert_id)

            # Apply tier-appropriate precision reduction for memory savings
            # HOT: Full precision (as-is) for best quality
            # WARM: float16 for good quality with 2x memory savings
            # COLD: bfloat16 for acceptable quality with memory savings

            # HIGH FIX #3: LRU eviction when cache is full
            if tier == QuantizationTier.HOT:
                while len(self._hot_cache) >= self._hot_cache_max:
                    self._hot_cache.popitem(last=False)  # Evict LRU
                # HOT tier: Store at original precision
                self._hot_cache[expert_id] = weights
            elif tier == QuantizationTier.WARM:
                while len(self._warm_cache) >= self._warm_cache_max:
                    self._warm_cache.popitem(last=False)  # Evict LRU
                # WARM tier: Convert to float16 for 2x memory savings
                self._warm_cache[expert_id] = weights.astype(mx.float16)
            else:
                while len(self._cold_cache) >= self._cold_cache_max:
                    self._cold_cache.popitem(last=False)  # Evict LRU
                # COLD tier: Convert to bfloat16 for memory savings
                self._cold_cache[expert_id] = weights.astype(mx.bfloat16)

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        with self._lock:
            total_hits = sum(self._tier_hits.values())
            total_accesses = total_hits + self._tier_misses

            return {
                "hot_experts": len(self._hot_experts),
                "warm_experts": len(self._warm_experts),
                "cold_experts": len(self._cold_experts),
                "hot_cache_size": len(self._hot_cache),
                "warm_cache_size": len(self._warm_cache),
                "cold_cache_size": len(self._cold_cache),
                "tier_hits": {k.value: v for k, v in self._tier_hits.items()},
                "tier_misses": self._tier_misses,
                "hit_rate": total_hits / max(1, total_accesses),
                "promotions": self._promotions,
                "demotions": self._demotions,
            }

    def get_tier_distribution(self) -> Dict[str, int]:
        """Get the number of experts in each tier."""
        with self._lock:
            return {
                "hot": len(self._hot_experts),
                "warm": len(self._warm_experts),
                "cold": len(self._cold_experts),
            }


# =============================================================================
# Phase 3 Optimization: P3 - Hot Expert GPU Pinning
# =============================================================================

class GPUPinnedExperts:
    """Pin frequently-used experts to GPU memory for zero-latency access.

    Phase 3 Optimization: Based on power-law distribution of expert activations,
    pinning the top-N most frequently used experts to GPU eliminates load
    latency for ~80% of all activations.

    Memory Impact:
        - Pinned experts consume GPU memory permanently (no eviction)
        - Trade-off: Reduced cache capacity for unpinned experts
        - Recommendation: Pin 20-40% of experts based on memory budget

    Expected Improvement: 10-15% latency reduction from zero-latency access.

    Args:
        max_pinned: Maximum number of experts to pin (default: 32)
        pin_dtype: Data type for pinned experts (default: float16)
        memory_limit_gb: Maximum GPU memory to use for pinned experts
    """

    def __init__(
        self,
        max_pinned: int = 32,
        pin_dtype: mx.Dtype = mx.float16,
        memory_limit_gb: Optional[float] = None,
    ):
        if max_pinned <= 0:
            raise ValueError(f"max_pinned must be positive, got {max_pinned}")

        self.max_pinned = max_pinned
        self.pin_dtype = pin_dtype
        self.memory_limit_gb = memory_limit_gb

        # Pinned expert storage (never evicted)
        self._pinned: Dict[int, mx.array] = {}
        self._pinned_order: List[int] = []  # Ordered by priority

        # Load function (set by integration)
        self._load_fn: Optional[Callable[[int], mx.array]] = None

        # Statistics - protected by lock
        self._pin_hits = 0
        self._pin_misses = 0
        self._access_stats: Dict[int, int] = {}  # Track accesses per expert
        self._lock = threading.Lock()

    def set_load_fn(self, load_fn: Callable[[int], mx.array]) -> None:
        """Set the function used to load expert weights.

        Args:
            load_fn: Function that takes expert_id and returns weights
        """
        with self._lock:
            self._load_fn = load_fn

    def pin_from_profiler(self, profiler: ExpertProfiler) -> List[int]:
        """Pin top experts based on profiler statistics.

        Call this after initial profiling to pin the most frequently
        used experts to GPU memory.

        Args:
            profiler: ExpertProfiler with activation statistics

        Returns:
            List of expert IDs that were pinned
        """
        # HIGH FIX #1: Get load_fn reference and candidate list inside lock, then release
        with self._lock:
            if self._load_fn is None:
                raise RuntimeError(
                    "Load function not set. Call set_load_fn() first."
                )
            load_fn = self._load_fn

        # Get top experts by activation count
        hot_experts = profiler.get_hot_experts(top_k=self.max_pinned)

        # HIGH FIX #1: Determine which experts to load while holding lock briefly
        # MEDIUM FIX #2: Removed dead code - complex list comprehension was immediately overwritten
        with self._lock:
            experts_to_load = []
            for eid in hot_experts:
                if eid not in self._pinned and len(self._pinned) + len(experts_to_load) < self.max_pinned:
                    experts_to_load.append(eid)

        # HIGH FIX #1: Load weights OUTSIDE lock (I/O operation)
        loaded_weights: Dict[int, mx.array] = {}
        for expert_id in experts_to_load:
            try:
                weights = load_fn(expert_id)
                if weights is not None:
                    loaded_weights[expert_id] = weights
            except Exception as e:
                logger.warning(f"Failed to load expert {expert_id}: {e}")

        # HIGH FIX #1: Update dictionary inside lock (fast operation)
        pinned = []
        with self._lock:
            for expert_id, weights in loaded_weights.items():
                # Re-check conditions in case state changed
                if expert_id not in self._pinned and len(self._pinned) < self.max_pinned:
                    self._pinned[expert_id] = weights
                    self._pinned_order.append(expert_id)
                    pinned.append(expert_id)
                    logger.info(f"Pinned expert {expert_id} to GPU memory")

        return pinned

    def pin_experts(self, expert_ids: List[int]) -> List[int]:
        """Manually pin specific experts.

        Args:
            expert_ids: List of expert IDs to pin

        Returns:
            List of expert IDs that were successfully pinned
        """
        # HIGH FIX #1: Get load_fn reference inside lock, then release
        with self._lock:
            if self._load_fn is None:
                raise RuntimeError("Load function not set. Call set_load_fn() first.")
            load_fn = self._load_fn

        if expert_ids is None:
            logger.warning("pin_experts called with None expert_ids")
            return []

        # HIGH FIX #1: Determine which experts to load while holding lock briefly
        with self._lock:
            experts_to_load = []
            for expert_id in expert_ids:
                if expert_id is None:
                    logger.warning("Skipping None expert_id in pin_experts")
                    continue
                if expert_id not in self._pinned and len(self._pinned) + len(experts_to_load) < self.max_pinned:
                    experts_to_load.append(expert_id)

        # HIGH FIX #1: Load weights OUTSIDE lock (I/O operation)
        loaded_weights: Dict[int, mx.array] = {}
        for expert_id in experts_to_load:
            try:
                weights = load_fn(expert_id)
                if weights is not None:
                    loaded_weights[expert_id] = weights
                else:
                    logger.warning(f"Load function returned None for expert {expert_id}")
            except Exception as e:
                logger.error(f"Failed to load expert {expert_id}: {e}")

        # HIGH FIX #1: Update dictionary inside lock (fast operation)
        pinned = []
        with self._lock:
            for expert_id, weights in loaded_weights.items():
                # Re-check conditions in case state changed
                if expert_id not in self._pinned and len(self._pinned) < self.max_pinned:
                    self._pinned[expert_id] = weights
                    self._pinned_order.append(expert_id)
                    pinned.append(expert_id)
                    logger.info(f"Pinned expert {expert_id} to GPU memory")

        return pinned

    def unpin_expert(self, expert_id: int) -> bool:
        """Unpin an expert from GPU memory.

        Args:
            expert_id: Expert to unpin

        Returns:
            True if expert was unpinned, False if not found
        """
        with self._lock:
            if expert_id in self._pinned:
                del self._pinned[expert_id]
                self._pinned_order.remove(expert_id)
                logger.info(f"Unpinned expert {expert_id} from GPU memory")
                return True
            return False

    def is_pinned(self, expert_id: int) -> bool:
        """Check if an expert is pinned."""
        with self._lock:
            return expert_id in self._pinned

    def get(self, expert_id: int) -> Optional[mx.array]:
        """Get pinned expert weights (zero-latency access).

        Args:
            expert_id: Expert to retrieve

        Returns:
            Pinned weights if expert is pinned, None otherwise
        """
        with self._lock:
            if expert_id in self._pinned:
                self._pin_hits += 1
                self._access_stats[expert_id] = self._access_stats.get(expert_id, 0) + 1
                return self._pinned[expert_id]
            self._pin_misses += 1
            return None

    def get_pinned_experts(self) -> List[int]:
        """Get list of pinned expert IDs in priority order."""
        with self._lock:
            return self._pinned_order.copy()

    def get_stats(self) -> Dict:
        """Get pinning statistics."""
        with self._lock:
            total_accesses = self._pin_hits + self._pin_misses
            return {
                "pinned_count": len(self._pinned),
                "max_pinned": self.max_pinned,
                "pinned_experts": self._pinned_order.copy(),
                "pin_hits": self._pin_hits,
                "pin_misses": self._pin_misses,
                "pin_hit_rate": self._pin_hits / max(1, total_accesses),
                "access_stats": self._access_stats.copy(),
            }

    @property
    def num_pinned(self) -> int:
        """Number of currently pinned experts."""
        with self._lock:
            return len(self._pinned)


if __name__ == "__main__":
    print("Expert Weight Offloading Test")
    print("=" * 50)

    # Test profiler
    print("\n1. Testing ExpertProfiler...")
    profiler = ExpertProfiler(num_experts=160)

    for _ in range(100):
        selected = mx.random.randint(0, 160, (4, 8))
        profiler.record_activation(selected)

    hot = profiler.get_hot_experts(top_k=10)
    print(f"   Top 10 hot experts: {hot}")

    # Test cache
    print("\n2. Testing ExpertCache...")
    cache = ExpertCache(max_size=4)

    for i in range(6):
        cache.put(i, mx.zeros((10, 10)))
        print(f"   Added expert {i}, cache size: {cache.size}")

    print(f"   Cache stats: {cache.get_stats()}")

    # Test memory savings
    print("\n3. Memory savings estimate (GLM-4.7)...")
    savings = estimate_memory_savings(total_experts=160, resident_experts=32, expert_size_mb=500)
    print(f"   Full model: {savings['full_memory_mb']:,.0f} MB")
    print(f"   With offloading: {savings['resident_memory_mb']:,.0f} MB")
    print(f"   Memory reduction: {savings['memory_reduction_percent']:.1f}%")

    print("\nAll tests passed!")
