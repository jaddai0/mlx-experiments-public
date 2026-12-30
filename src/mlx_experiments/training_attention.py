"""Fitted SDPA scoped to the differentiated step of an explicitly opted-in trainer.

The compile cache belongs to that trainer. Only the trace sees the Python
dispatch. Validation, inference, and unrelated threads keep their own native
operator. Masks are always handed to MLX intact.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from functools import lru_cache

import mlx.core as mx

from . import attention

_ACTIVE: ContextVar[TrainingAttention | None] = ContextVar("mflux_training_attention", default=None)
# Limit one pair of padded P and dS buffers. This is not a bound on peak memory.
_SCORE_BYTES = 4 * 1024**3


def backward_group(q_shape, k_shape):
    """Return a group width, 0 for full width, or None when no complete group fits."""
    batch, heads, queries, _ = q_shape
    kv, keys = k_shape[1:3]
    if min(batch, heads, queries, kv, keys) <= 0 or heads % kv:
        return None
    ratio = heads // kv
    tile = attention.TILE
    padded = ((queries + tile - 1) // tile) * ((keys + tile - 1) // tile) * tile**2
    per_head = 4 * batch * padded
    if heads * per_head <= _SCORE_BYTES:
        return 0
    # Large Krea sequences benefit from 8-12 queries per group of heads.
    # Select divisors first so the final slice uses the same compiled tile.
    limit = min(heads, 12, _SCORE_BYTES // per_head)
    for width in range(limit - limit % ratio, 0, -ratio):
        if heads % width == 0:
            return width
    return None


def _route(kind, q, k, v, mask):
    if mask is not None:
        return None, "mask"
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        return None, "shape"
    b, h, n, d = q.shape
    bk, hk, m, dk = k.shape
    if b != bk or d != dk or min(b, h, hk) <= 0:
        return None, "shape"
    if min(n, m) < attention.STEEL_GEMM_MIN_LEN:
        return None, "short sequence"
    if q.dtype != mx.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return None, "dtype"
    if kind == "gqa128":
        if d != 128 or h != 4 * hk:
            return None, "GQA layout"
    elif kind != "mha256" or d != 256 or h != hk:
        return None, "MHA layout"
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None, "device"
    width = backward_group(q.shape, k.shape)
    return width, "score budget" if width is None else None


@lru_cache(maxsize=2)
def _probe(kind: str) -> None:
    """Exercise actual tiles and an uneven tail, comparing every head to FP32."""
    if kind == "gqa128":
        h, hk, d, group = 12, 3, 128, 8
    elif kind == "mha256":
        h, hk, d, group = 3, 3, 256, 2
    else:
        raise ValueError(f"unknown fitted attention layout {kind!r}")
    keys = mx.random.split(mx.random.key(511), 4)
    q, k, v, g = [
        mx.random.normal((1, n, heads, d), key=key).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        for n, heads, key in zip((1025, 1031, 1031, 1025), (h, hk, hk, h), keys)
    ]

    def reference(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5)

    @mx.compile
    def run(q, k, v, g):
        def fitted(a, b, c):
            return attention.fit_sdpa(a, b, c, d**-0.5, backward_heads=group)

        vals, grads = mx.vjp(fitted, [q, k, v], [g])
        return [*vals, *grads]

    out, grads = mx.vjp(reference, [x.astype(mx.float32) for x in (q, k, v)], [g.astype(mx.float32)])
    result = run(q, k, v, g)
    mx.eval(out, grads, result)
    for name, ref, got in zip(("output", "dq", "dk", "dv"), [*out, *grads], result):
        if got.shape != ref.shape or got.dtype != mx.bfloat16:
            raise RuntimeError(f"invalid fitted {kind} {name} shape or dtype")
        error = got.astype(mx.float32) - ref
        relative = mx.sqrt(mx.sum(error * error, axis=(2, 3)) / mx.sum(ref * ref, axis=(2, 3)))
        if not mx.all(mx.isfinite(relative) & (relative < 0.012)).item():
            raise RuntimeError(f"fitted {kind} {name} failed the FP32 probe")


class TrainingAttention:
    """One immutable choice for a trainer's lifetime, with per-trace shape records."""

    def __init__(self, kind: str, enabled: bool):
        self.kind = kind
        self.enabled = enabled
        self.routes = {}
        self.fallbacks = {}
        self._checked = False
        if enabled:
            if mx.default_device() != mx.gpu or not mx.metal.is_available():
                raise RuntimeError("fitted attention requires a Metal GPU")
            _probe(kind)

    def gradient_step(self, step, *args):
        # The native kernel also needs a differentiable short-query path.
        token = _ACTIVE.set(self)
        try:
            result = step(*args)
        finally:
            _ACTIVE.reset(token)
        if self.enabled and not self._checked:
            self._checked = True
            if not self.used:
                logging.getLogger(__name__).warning("No fitted attention in first gradient step (%s)", self.reason)
        return result

    @property
    def used(self):
        return any(value.startswith("fitted/") for value in self.routes.values())

    @property
    def reason(self):
        return ", ".join(sorted(set(self.fallbacks.values()))) or "no attention traced"

    def check_benchmark(self):
        if self.enabled and not self.used:
            raise RuntimeError(f"benchmark did not exercise fitted attention ({self.reason})")

    def summary(self):
        return {
            "enabled": self.enabled,
            "used": self.used,
            "kind": self.kind,
            "traced_routes": dict(self.routes),
            "fallbacks": dict(self.fallbacks),
            "validation": "native",
        }


def training_sdpa(native, q, k, v, *, scale, mask, valid_keys=None):
    if mask is not None and valid_keys is not None:
        raise ValueError("a live prefix cannot replace an explicit attention mask")
    plan = _ACTIVE.get()
    if plan is not None and plan.enabled:
        width, reason = _route(plan.kind, q, k, v, mask)
        key = f"{q.shape}/{k.shape}/{q.dtype}/{k.dtype}/{v.dtype}/masked={mask is not None}"
        if valid_keys is not None:
            key += "/prefix"
        plan.routes[key] = "native" if width is None else f"fitted/{width or q.shape[1]}"
        if width is not None:
            if valid_keys is not None:
                return attention.prefix_sdpa(q, k, v, scale=scale, valid_keys=valid_keys, fitted=True, backward_heads=width)
            return attention.fit_sdpa(q, k, v, scale, backward_heads=width)
        plan.fallbacks[key] = reason
    if valid_keys is not None:
        return attention.prefix_sdpa(q, k, v, scale=scale, valid_keys=valid_keys)
    # MLX 0.32.5 Metal chooses a vector kernel for <=8 queries even when
    # the backward pass needs logsumexp. An all-valid array mask selects
    # the graph VJP for just this call (mlx#5187). Krea caption dropout
    # leaves the five template suffix tokens in the text refiner.
    if plan is not None and mask is None and q.shape[2] <= 8 and mx.default_device() == mx.gpu:
        mask = mx.ones((1, k.shape[2]), dtype=mx.bool_)
    return native(q, k, v, scale=scale, mask=mask)
