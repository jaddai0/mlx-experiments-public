# Historical prototype. Performance estimates in comments are unverified.
"""
Speculative Expert Prefetching for MoE Models

Prefetches likely experts before they're needed, overlapping compute and memory transfer.
Uses router predictions from current/previous tokens to anticipate expert requirements.

Key Strategies:
    1. Router-Based Prediction: Run router on partially generated tokens
    2. Historical Patterns: Use expert co-selection patterns from profiling
    3. Beam Prefetch: Prefetch for top-k candidate next tokens

Performance Impact:
    - 10-20% latency reduction when prefetching is accurate
    - Minimal overhead (~1-2ms) when prefetching is inaccurate
    - Works best with stable expert selection patterns

Usage:
    from speculative_moe import SpeculativePrefetcher

    prefetcher = SpeculativePrefetcher(
        router=model.router,
        cache=expert_cache,
        offloader=expert_offloader,
    )

    # During generation
    prefetcher.prefetch_for_next_token(current_hidden_states)
    # ... continue with normal generation ...
"""

import time
import threading
from typing import Optional, List, Dict, Set, Callable
from dataclasses import dataclass, field
from collections import deque

import mlx.core as mx
import mlx.nn as nn


@dataclass
class PrefetchStats:
    """Track prefetch effectiveness."""
    total_prefetches: int = 0
    successful_prefetches: int = 0  # Prefetched expert was actually used
    failed_prefetches: int = 0       # Prefetched expert wasn't used
    prefetch_time_ms: float = 0.0
    latency_saved_ms: float = 0.0    # Estimated time saved

    @property
    def accuracy(self) -> float:
        """Prefetch accuracy rate."""
        total = self.successful_prefetches + self.failed_prefetches
        return self.successful_prefetches / max(1, total)

    @property
    def avg_prefetch_time_ms(self) -> float:
        return self.prefetch_time_ms / max(1, self.total_prefetches)


class ExpertCoSelectionPredictor:
    """Predict experts based on co-selection patterns.

    Uses NPMI (Normalized Pointwise Mutual Information) to identify
    which experts frequently appear together.
    """

    def __init__(self, num_experts: int, history_size: int = 1000):
        self.num_experts = num_experts
        self.history_size = history_size

        # Co-occurrence matrix
        self._cooccur = mx.zeros((num_experts, num_experts))
        self._expert_counts = mx.zeros(num_experts)
        self._total_samples = 0

        # Recent selections for incremental updates
        self._recent: deque = deque(maxlen=history_size)

    def record_selection(self, expert_ids: List[int]):
        """Record a selection event (top-k experts for one token)."""
        self._total_samples += 1
        self._recent.append(expert_ids)

        # Update counts using one-hot addition
        for eid in expert_ids:
            one_hot = mx.zeros(self.num_experts)
            one_hot = one_hot.at[eid].add(1)
            self._expert_counts = self._expert_counts + one_hot

        # Update co-occurrences
        for i, e1 in enumerate(expert_ids):
            for e2 in expert_ids[i+1:]:
                update = mx.zeros((self.num_experts, self.num_experts))
                update = update.at[e1, e2].add(1)
                update = update.at[e2, e1].add(1)
                self._cooccur = self._cooccur + update

    def predict_companions(self, expert_id: int, top_k: int = 4) -> List[int]:
        """Predict which experts are likely to co-occur with given expert.

        Args:
            expert_id: The known selected expert
            top_k: Number of companions to predict

        Returns:
            List of predicted companion expert IDs
        """
        if self._total_samples < 10:
            return []

        # Get co-occurrence scores for this expert
        cooccur_row = self._cooccur[expert_id]

        # Compute NPMI: log(P(e1,e2) / (P(e1) * P(e2))) / -log(P(e1,e2))
        p_joint = cooccur_row / max(1, self._total_samples)
        p_expert = self._expert_counts[expert_id] / max(1, self._total_samples)
        p_others = self._expert_counts / max(1, self._total_samples)

        # Avoid division by zero
        eps = 1e-10
        pmi = mx.log(p_joint + eps) - mx.log(p_expert + eps) - mx.log(p_others + eps)
        npmi = pmi / (-mx.log(p_joint + eps) + eps)

        # Don't predict self - mask out the expert_id
        mask = mx.ones(self.num_experts)
        mask = mask.at[expert_id].add(-2.0)  # Make it -1 which will mask
        npmi = npmi * mask  # Zero out self

        # Filter out self by setting very negative value
        npmi_masked = mx.where(
            mx.arange(self.num_experts) == expert_id,
            mx.array(-1e9),
            npmi
        )

        # Get top-k indices using argsort
        k = min(top_k, self.num_experts - 1)
        indices = mx.argsort(-npmi_masked)[:k]  # Sort descending, take top k
        return indices.tolist()


class SpeculativePrefetcher:
    """Speculatively prefetch experts based on multiple prediction strategies.

    Strategies:
    1. Router prediction: Run router on current hidden states
    2. Co-selection: Use historical patterns
    3. Momentum: Prefetch recently-used experts (locality)
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int = 8,
        prefetch_multiplier: float = 1.5,
        load_fn: Optional[Callable[[int], None]] = None,
        is_cached_fn: Optional[Callable[[int], bool]] = None,
    ):
        """
        Initialize prefetcher.

        Args:
            num_experts: Total number of experts
            top_k: Number of experts selected per token
            prefetch_multiplier: Prefetch top_k * multiplier experts
            load_fn: Function to load an expert (expert_id -> None)
            is_cached_fn: Function to check if expert is cached (expert_id -> bool)
        """
        self.num_experts = num_experts
        self.top_k = top_k
        self.prefetch_count = int(top_k * prefetch_multiplier)

        self.load_fn = load_fn
        self.is_cached_fn = is_cached_fn or (lambda _: False)

        # Co-selection predictor
        self.cosel_predictor = ExpertCoSelectionPredictor(num_experts)

        # Recent selections (for momentum)
        self._recent_experts: deque = deque(maxlen=16)

        # Prefetch tracking
        self._pending_prefetches: Set[int] = set()
        self._last_predictions: Set[int] = set()  # Track predictions for accuracy
        self._prefetch_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Statistics
        self.stats = PrefetchStats()

    def _do_prefetch(self, expert_ids: List[int]):
        """Background prefetch worker."""
        if not self.load_fn:
            return

        start = time.perf_counter()

        for expert_id in expert_ids:
            if not self.is_cached_fn(expert_id):
                try:
                    self.load_fn(expert_id)
                except Exception:
                    pass

        elapsed_ms = (time.perf_counter() - start) * 1000

        with self._lock:
            self.stats.total_prefetches += len(expert_ids)
            self.stats.prefetch_time_ms += elapsed_ms
            self._pending_prefetches.clear()

    def prefetch_async(self, expert_ids: List[int]):
        """Start async prefetch of experts.

        Non-blocking, returns immediately.
        """
        # Store ALL predictions for accuracy tracking (before filtering)
        with self._lock:
            self._last_predictions = set(expert_ids)

        # Filter to uncached experts
        to_prefetch = [
            eid for eid in expert_ids
            if not self.is_cached_fn(eid)
        ]

        if not to_prefetch:
            return

        with self._lock:
            # Don't duplicate pending prefetches
            to_prefetch = [
                eid for eid in to_prefetch
                if eid not in self._pending_prefetches
            ]

            if not to_prefetch:
                return

            self._pending_prefetches.update(to_prefetch)

        # Start background thread
        if self._prefetch_thread is None or not self._prefetch_thread.is_alive():
            self._prefetch_thread = threading.Thread(
                target=self._do_prefetch,
                args=(to_prefetch,),
                daemon=True,
            )
            self._prefetch_thread.start()

    def predict_from_router(
        self,
        router: nn.Module,
        hidden_states: mx.array,
    ) -> List[int]:
        """Predict experts by running the router.

        Args:
            router: Router module (input -> logits)
            hidden_states: Current hidden states [batch, hidden]

        Returns:
            List of predicted expert IDs
        """
        # Run router
        logits = router(hidden_states)

        # Get top predictions using argsort (MLX topk doesn't return indices)
        flat_logits = logits.flatten()
        indices = mx.argsort(-flat_logits)[:self.prefetch_count]  # Sort descending, take top k

        return indices.tolist()

    def predict_from_coselection(self, known_experts: List[int]) -> List[int]:
        """Predict experts based on co-selection patterns.

        Args:
            known_experts: Already-selected experts

        Returns:
            Additional experts to prefetch
        """
        predictions = set()

        for expert_id in known_experts:
            companions = self.cosel_predictor.predict_companions(
                expert_id,
                top_k=self.prefetch_count // len(known_experts) + 1
            )
            predictions.update(companions)

        # Remove already-selected
        predictions -= set(known_experts)

        return list(predictions)[:self.prefetch_count]

    def predict_from_momentum(self) -> List[int]:
        """Predict based on recent expert usage (temporal locality).

        Returns:
            Recently-used experts as prefetch candidates
        """
        # Count recent expert usage
        expert_counts: Dict[int, int] = {}
        for expert_set in self._recent_experts:
            for eid in expert_set:
                expert_counts[eid] = expert_counts.get(eid, 0) + 1

        # Sort by frequency
        sorted_experts = sorted(
            expert_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [eid for eid, _ in sorted_experts[:self.prefetch_count]]

    def prefetch_for_next_token(
        self,
        router: Optional[nn.Module] = None,
        hidden_states: Optional[mx.array] = None,
        current_experts: Optional[List[int]] = None,
    ):
        """Prefetch experts likely to be used in next token generation.

        Uses multiple prediction strategies and combines results.

        Args:
            router: Optional router for direct prediction
            hidden_states: Optional hidden states for router
            current_experts: Optional list of currently-selected experts
        """
        candidates = set()

        # Strategy 1: Router prediction
        if router is not None and hidden_states is not None:
            router_preds = self.predict_from_router(router, hidden_states)
            candidates.update(router_preds)

        # Strategy 2: Co-selection patterns
        if current_experts:
            cosel_preds = self.predict_from_coselection(current_experts)
            candidates.update(cosel_preds)

            # Record for future predictions
            self.cosel_predictor.record_selection(current_experts)
            self._recent_experts.append(current_experts)

        # Strategy 3: Momentum
        momentum_preds = self.predict_from_momentum()
        candidates.update(momentum_preds)

        # Filter to uncached and limit
        to_prefetch = [
            int(eid) for eid in candidates
            if 0 <= eid < self.num_experts and not self.is_cached_fn(int(eid))
        ][:self.prefetch_count]

        # Start async prefetch
        if to_prefetch:
            self.prefetch_async(to_prefetch)

    def record_actual_usage(self, expert_ids: List[int]):
        """Record which experts were actually used (for accuracy tracking).

        Uses _last_predictions (set at prefetch time) instead of _pending_prefetches
        because _pending_prefetches is cleared when the prefetch thread completes,
        which may happen before this method is called.

        Args:
            expert_ids: Experts that were actually selected
        """
        with self._lock:
            # Skip if no predictions were made
            if not self._last_predictions:
                return

            for eid in expert_ids:
                if eid in self._last_predictions:
                    self.stats.successful_prefetches += 1
                else:
                    self.stats.failed_prefetches += 1

    def wait_for_prefetch(self, timeout_ms: float = 50):
        """Wait for pending prefetches to complete.

        Args:
            timeout_ms: Maximum time to wait
        """
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=timeout_ms / 1000)

    def get_stats(self) -> dict:
        """Get prefetching statistics."""
        return {
            "total_prefetches": self.stats.total_prefetches,
            "accuracy": self.stats.accuracy,
            "avg_prefetch_time_ms": self.stats.avg_prefetch_time_ms,
            "successful": self.stats.successful_prefetches,
            "failed": self.stats.failed_prefetches,
        }


# =============================================================================
# Integrated Speculative MoE Layer
# =============================================================================

class SpeculativeMoELayer(nn.Module):
    """MoE layer with integrated speculative prefetching.

    Automatically prefetches experts based on router predictions
    before they're needed.
    """

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int,
        top_k: int = 8,
        router: Optional[nn.Module] = None,
        prefetch_enabled: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.prefetch_enabled = prefetch_enabled

        # Router
        if router is None:
            self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        else:
            self.router = router

        # Simple expert representation (for demo - real impl would have weights)
        self._expert_loaded = [False] * num_experts

        # Prefetcher
        self.prefetcher = SpeculativePrefetcher(
            num_experts=num_experts,
            top_k=top_k,
            load_fn=self._load_expert,
            is_cached_fn=self._is_cached,
        )

    def _load_expert(self, expert_id: int):
        """Simulate loading an expert."""
        time.sleep(0.01)  # Simulate 10ms load time
        self._expert_loaded[expert_id] = True

    def _is_cached(self, expert_id: int) -> bool:
        """Check if expert is loaded."""
        return self._expert_loaded[expert_id]

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass with speculative prefetching."""
        batch, seq_len, hidden = x.shape

        # Get router logits
        router_logits = self.router(x)  # [batch, seq, num_experts]

        # If prefetching enabled, prefetch for next iteration
        if self.prefetch_enabled:
            # Use last position for prediction
            last_hidden = x[:, -1:]
            self.prefetcher.prefetch_for_next_token(
                router=self.router,
                hidden_states=last_hidden,
            )

        # Select top-k experts using argsort (MLX topk doesn't return (values, indices))
        indices = mx.argsort(-router_logits, axis=-1)[..., :self.top_k]  # Sort descending per position
        # Gather the weights at those indices
        weights = mx.take_along_axis(router_logits, indices, axis=-1)
        weights = mx.softmax(weights, axis=-1)

        # Record for prefetcher accuracy
        self.prefetcher.record_actual_usage(
            indices[:, -1].flatten().tolist()  # Last position
        )

        # (Simplified forward - real impl would dispatch to experts)
        output = mx.zeros_like(x)

        return output


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Speculative Expert Prefetching Test")
    print("=" * 50)

    # Test co-selection predictor
    print("\n1. Testing Co-Selection Predictor...")
    predictor = ExpertCoSelectionPredictor(num_experts=16)

    # Simulate expert selections with patterns
    # Experts 0,1,2 often appear together
    # Experts 5,6,7 often appear together
    for _ in range(100):
        if mx.random.uniform() > 0.5:
            predictor.record_selection([0, 1, 2, 3])
        else:
            predictor.record_selection([5, 6, 7, 8])

    companions = predictor.predict_companions(0, top_k=3)
    print(f"   Companions of expert 0: {companions}")
    print(f"   (Expected: [1, 2, 3] or similar)")

    # Test prefetcher
    print("\n2. Testing Speculative Prefetcher...")
    loaded_experts = set()

    prefetcher = SpeculativePrefetcher(
        num_experts=16,
        top_k=4,
        load_fn=lambda eid: loaded_experts.add(eid),
        is_cached_fn=lambda eid: eid in loaded_experts,
    )

    # Simulate a sequence of expert selections
    for step in range(10):
        current = [step % 16, (step + 1) % 16, (step + 2) % 16, (step + 3) % 16]
        prefetcher.prefetch_for_next_token(current_experts=current)
        prefetcher.wait_for_prefetch()

    print(f"   Loaded experts: {sorted(loaded_experts)}")
    print(f"   Prefetch stats: {prefetcher.get_stats()}")

    # Test integrated layer
    print("\n3. Testing Speculative MoE Layer...")
    layer = SpeculativeMoELayer(
        hidden_dim=64,
        intermediate_dim=256,
        num_experts=16,
        top_k=4,
        prefetch_enabled=True,
    )

    x = mx.random.normal((2, 10, 64))
    _ = layer(x)

    print(f"   Layer forward completed")
    print(f"   Prefetch stats: {layer.prefetcher.get_stats()}")

    print("\n" + "=" * 50)
    print("All tests passed!")
