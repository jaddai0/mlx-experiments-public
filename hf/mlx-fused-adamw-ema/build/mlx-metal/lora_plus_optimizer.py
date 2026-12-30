from __future__ import annotations

from typing import Any, Callable

from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten


def is_lora_b_parameter(path: str, _value: Any = None) -> bool:
    """Return True when a flattened parameter path corresponds to LoRA B weights."""
    return path.endswith(".lora_B") or path.endswith(".lora_B.weight")


def _flatten_items(tree: dict | None) -> list[tuple[str, Any]]:
    if not tree:
        return []
    return [(str(key), value) for key, value in tree_flatten(tree)]


def _unflatten_items(items: list[tuple[str, Any]]) -> dict:
    if not items:
        return {}
    return tree_unflatten(items)


def _extract_step_count(state: dict[str, Any] | None) -> int:
    if not isinstance(state, dict):
        return 0

    step = state.get("step")
    if hasattr(step, "item"):
        try:
            return int(step.item())
        except (TypeError, ValueError):
            return 0

    try:
        return int(step)
    except (TypeError, ValueError):
        return 0


class LoRAPlusOptimizer:
    """Route LoRA A/B parameters to separate optimizers with distinct LRs."""

    def __init__(
        self,
        *,
        optimizer_a,
        optimizer_b,
        lr_ratio: float,
        b_parameter_predicate: Callable[[str, Any], bool] | None = None,
    ) -> None:
        if lr_ratio < 1.0:
            raise ValueError(f"LoRA+ lr_ratio must be >= 1.0, got {lr_ratio}")

        self.optimizer_a = optimizer_a
        self.optimizer_b = optimizer_b
        self.lr_ratio = float(lr_ratio)
        self._b_parameter_predicate = b_parameter_predicate or is_lora_b_parameter

    @property
    def learning_rate(self):
        return self.optimizer_a.learning_rate

    @learning_rate.setter
    def learning_rate(self, value) -> None:
        self.optimizer_a.learning_rate = value
        self.optimizer_b.learning_rate = value * self.lr_ratio

    @property
    def weight_decay(self):
        return getattr(self.optimizer_a, "weight_decay", None)

    @weight_decay.setter
    def weight_decay(self, value) -> None:
        if hasattr(self.optimizer_a, "weight_decay"):
            self.optimizer_a.weight_decay = value
        if hasattr(self.optimizer_b, "weight_decay"):
            self.optimizer_b.weight_decay = value

    @property
    def state(self) -> dict[str, Any]:
        return {
            "optimizer_a": self.optimizer_a.state,
            "optimizer_b": self.optimizer_b.state,
        }

    @state.setter
    def state(self, value: dict[str, Any]) -> None:
        if not isinstance(value, dict):
            raise ValueError(f"Invalid LoRA+ optimizer state: expected dict, got {type(value).__name__}")
        if "optimizer_a" not in value or "optimizer_b" not in value:
            raise ValueError("Invalid LoRA+ optimizer state: missing optimizer_a or optimizer_b entries")
        self.optimizer_a.state = value["optimizer_a"]
        self.optimizer_b.state = value["optimizer_b"]

    def _split_tree(self, tree: dict | None) -> tuple[dict, dict]:
        a_items: list[tuple[str, Any]] = []
        b_items: list[tuple[str, Any]] = []
        for key, value in _flatten_items(tree):
            if self._b_parameter_predicate(key, value):
                b_items.append((key, value))
            else:
                a_items.append((key, value))
        return _unflatten_items(a_items), _unflatten_items(b_items)

    def update(self, model: nn.Module, gradients: dict) -> None:
        gradients_a, gradients_b = self._split_tree(gradients)
        if _flatten_items(gradients_a):
            self.optimizer_a.update(model=model, gradients=gradients_a)
        if _flatten_items(gradients_b):
            self.optimizer_b.update(model=model, gradients=gradients_b)

    def reset_state(self, model: nn.Module) -> None:
        if hasattr(self.optimizer_a, "reset_state"):
            self.optimizer_a.reset_state(model)
        if hasattr(self.optimizer_b, "reset_state"):
            self.optimizer_b.reset_state(model)

    def get_step_count(self) -> int:
        step_a = _extract_step_count(getattr(self.optimizer_a, "state", None))
        step_b = _extract_step_count(getattr(self.optimizer_b, "state", None))
        return max(step_a, step_b)

    def get_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {"lr_ratio": self.lr_ratio}
        if hasattr(self.optimizer_a, "get_stats"):
            stats["optimizer_a"] = self.optimizer_a.get_stats()
        if hasattr(self.optimizer_b, "get_stats"):
            stats["optimizer_b"] = self.optimizer_b.get_stats()
        return stats
