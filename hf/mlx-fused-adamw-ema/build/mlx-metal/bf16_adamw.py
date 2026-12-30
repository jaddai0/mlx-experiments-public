"""BFloat16AdamW: memory-efficient AdamW with bf16 momentum storage.

Inspired by FlashOptim (arxiv 2602.23349), stores the first moment
(momentum) in bfloat16 while keeping the second moment (variance) in
float32.  This provides the same dynamic range as float32 for momentum
(bf16 has 8-bit exponent) with reduced precision that is acceptable for
a running average.

Memory savings: ~12 GB for a 6B parameter model (momentum is 50% of
optimizer state, bf16 halves it).

This casts the momentum only. The parameters keep whatever dtype the model
holds them in, so on a bf16 model the weight update is also rounded to bf16.
Measured on a 2048x2048 bf16 layer at lr 8e-6: the weights do move -- 93.75%
of them within 200 steps -- but the run reaches a precision floor around loss
1e-6 that an fp32-parameter run walks straight through. Diffusion
flow-matching loss lives five orders of magnitude above that floor, so it does
not bind there; it would bind on any objective driven toward zero.

This module is pipeline-agnostic and can be used by both Klein and Z-Image.
"""

import logging
from typing import Any

import mlx.core as mx
from mlx import (
    nn,
    optimizers as optim,
)
from mlx.utils import tree_flatten, tree_unflatten

logger = logging.getLogger(__name__)


class BFloat16AdamW:
    """AdamW wrapper with bf16 momentum storage for memory efficiency.

    Stores first moment (m) in bfloat16, second moment (v) in float32.

    bf16 format:
    - 1 sign + 8 exponent + 7 mantissa bits
    - Same dynamic range as f32, reduced precision
    - Acceptable for momentum (running average)

    Usage::

        optimizer = BFloat16AdamW(learning_rate=1e-4, weight_decay=0.01)
        optimizer.update(model=model, gradients=grads)
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        betas: list[float] | None = None,
        eps: float = 1e-8,
        momentum_precision: mx.Dtype = mx.bfloat16,
    ):
        if learning_rate <= 0 or learning_rate > 1:
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")

        if betas is None:
            betas = [0.9, 0.999]
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
            raise ValueError(f"betas must be two values in [0, 1), got {betas}")

        self.optimizer = optim.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )
        self.momentum_precision = momentum_precision
        self._cast_momentum = momentum_precision != mx.float32
        self._momentum_cast_complete = False
        self._total_casts = 0

    @property
    def learning_rate(self):
        return self.optimizer.learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self.optimizer.learning_rate = value

    @property
    def weight_decay(self):
        return self.optimizer.weight_decay

    @weight_decay.setter
    def weight_decay(self, value):
        self.optimizer.weight_decay = value

    @property
    def state(self) -> dict[str, Any]:
        return self.optimizer.state

    @state.setter
    def state(self, value: dict[str, Any]) -> None:
        self.optimizer.state = value
        self._momentum_cast_complete = False
        if self._cast_momentum:
            self._cast_momentum_to_precision()

    def update(self, model: nn.Module, gradients: dict) -> None:
        """Update model parameters with gradients, then cast momentum to bf16."""
        self.optimizer.update(model=model, gradients=gradients)
        if self._cast_momentum:
            self._momentum_cast_complete = False
            self._cast_momentum_to_precision()

    def reset_state(self, model: nn.Module) -> None:
        """Reinitialize optimizer state for the current trainable parameters."""
        self._momentum_cast_complete = False
        state = self.optimizer.state
        if isinstance(state, dict) and state:
            reset_items = []
            for key, value in tree_flatten(state):
                if key == "learning_rate":
                    reset_items.append((key, value))
                elif hasattr(value, "shape"):
                    reset_items.append((key, mx.zeros_like(value)))
                else:
                    reset_items.append((key, value))
            self.optimizer.state = tree_unflatten(reset_items)
        else:
            self.optimizer.init(model.trainable_parameters())
        if self._cast_momentum:
            self._cast_momentum_to_precision()
        mx.eval(self.optimizer.state)

    def _cast_momentum_to_precision(self) -> None:
        """Cast momentum (m) values to target precision. Only m, not v."""
        if self._momentum_cast_complete:
            return
        flat = tree_flatten(self.optimizer.state)
        updated = False
        saw_momentum = False
        cast_items = []
        for key, value in flat:
            if key.endswith(".m") and hasattr(value, "dtype"):
                saw_momentum = True
                if value.dtype != self.momentum_precision:
                    cast_items.append((key, value.astype(self.momentum_precision)))
                    self._total_casts += 1
                    updated = True
                else:
                    cast_items.append((key, value))
            else:
                cast_items.append((key, value))
        if updated:
            self.optimizer.state = tree_unflatten(cast_items)
        self._momentum_cast_complete = saw_momentum

    def save_state(self, path) -> None:
        """Save optimizer state to safetensors file."""
        flat_state = {}
        for flat_item in tree_flatten(self.optimizer.state):
            if not isinstance(flat_item, tuple) or len(flat_item) != 2:
                continue
            key, value = flat_item
            if hasattr(value, "dtype"):
                flat_state[str(key)] = value
        mx.save_safetensors(str(path), flat_state)

    def get_stats(self) -> dict:
        """Get precision optimizer statistics."""
        state = self.optimizer.state
        num_momentum_arrays = sum(1 for key in state if isinstance(state[key], dict) and "m" in state[key])
        return {
            "total_casts": self._total_casts,
            "momentum_precision": str(self.momentum_precision),
            "num_momentum_arrays": num_momentum_arrays,
        }
