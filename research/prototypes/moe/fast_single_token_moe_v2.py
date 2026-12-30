# Historical prototype. Performance estimates in comments are unverified.
"""
Fast single-token MoE decode path for MLX / mlx-lm Qwen-style SwitchGLU experts.

This module is intentionally narrow:
  * autoregressive decode only: batch * sequence == 1
  * dense fp16/bf16/fp32 SwitchLinear expert weights
  * Qwen3-Next / Qwen3.5-MoE style router: softmax -> top-k -> optional renorm
  * no sharded MoE and no quantized SwitchLinear expert weights

Compared with the first prototype, this version removes the 256-thread
threadgroup tree reductions. Each output row is reduced by one 32-lane SIMD
subgroup using simd_sum(), with several independent rows packed into each
threadgroup to reduce dispatch tail overhead.

Typical use:

    from fast_single_token_moe_v2 import patch_single_token_moe

    model = patch_single_token_moe(
        model,
        verify=True,          # run per-layer numerical probe before patching
        probe_tokens=8,       # raise to 50 for stricter validation
        tolerance=5e-3,
    )
    model.eval()

For a quick manual block benchmark, either run verification or explicitly allow
the structural Qwen assumption:

    block = model.layers[0].mlp
    fast = FastSingleTokenMoeBlock(block, allow_unverified=True)

    x = mx.random.normal((1, 1, model.args.hidden_size), dtype=mx.bfloat16)
    print("orig ms:", benchmark_decode_block(block, x))
    print("fast ms:", benchmark_decode_block(fast, x))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import mlx.core as mx
import mlx.nn as nn


SIMD_WIDTH = 32
ROWS_PER_THREADGROUP = 8
VEC_UNROLL = 4


# Kernel 1: for each selected expert kk and hidden channel h, compute
#   tmp[kk, h] = silu(x @ gate_w[e_kk, h, :]) * (x @ up_w[e_kk, h, :])
#
# Grid layout:
#   x dimension: 32 lanes for one SIMD subgroup
#   y dimension: one row per (kk, h)
# Threadgroup layout:
#   (32, rows_per_tg, 1), so every row is reduced by an independent SIMD group.
_MOE_SWIGLU_HIDDEN_SIMD_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint group = thread_position_in_grid.y;   // 0 .. K*H-1, one SIMD row

    if (lane >= 32 || group >= uint(K * H)) {
        return;
    }

    uint kk = group / uint(H);
    uint h = group - kk * uint(H);
    uint e = uint(inds[kk]);

    // gate_w/up_w layout: [E, H, D], row-major, matching mlx-lm SwitchLinear.
    uint row = (e * uint(H) + h) * uint(D);

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    // Four contiguous elements per lane per loop.  Across 32 lanes this covers
    // a 128-element tile while keeping the reduction inside one SIMD group.
    constexpr uint VEC = 4;
    constexpr uint TILE = 32 * VEC;
    uint full = (uint(D) / TILE) * TILE;

    for (uint d0 = lane * VEC; d0 < full; d0 += TILE) {
        float x0 = float(x[d0 + 0]);
        float x1 = float(x[d0 + 1]);
        float x2 = float(x[d0 + 2]);
        float x3 = float(x[d0 + 3]);

        gate_acc += x0 * float(gate_w[row + d0 + 0]);
        gate_acc += x1 * float(gate_w[row + d0 + 1]);
        gate_acc += x2 * float(gate_w[row + d0 + 2]);
        gate_acc += x3 * float(gate_w[row + d0 + 3]);

        up_acc += x0 * float(up_w[row + d0 + 0]);
        up_acc += x1 * float(up_w[row + d0 + 1]);
        up_acc += x2 * float(up_w[row + d0 + 2]);
        up_acc += x3 * float(up_w[row + d0 + 3]);
    }

    for (uint d = full + lane; d < uint(D); d += 32) {
        float xv = float(x[d]);
        gate_acc += xv * float(gate_w[row + d]);
        up_acc += xv * float(up_w[row + d]);
    }

    gate_acc = simd_sum(gate_acc);
    up_acc = simd_sum(up_acc);

    if (thread_index_in_simdgroup == 0) {
        float g = gate_acc;
        float u = up_acc;
        float silu = g / (1.0f + metal::exp(-g));
        tmp[group] = static_cast<T>(silu * u);
    }
"""


# Kernel 2: for each output channel d, compute
#   out[d] = sum_kk scores[kk] * dot(tmp[kk, :], down_w[e_kk, d, :])
#
# Grid layout mirrors kernel 1.  One SIMD group reduces one output channel.
_MOE_DOWN_REDUCE_SIMD_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint d = thread_position_in_grid.y;       // 0 .. D-1, one SIMD row

    if (lane >= 32 || d >= uint(D)) {
        return;
    }

    float acc = 0.0f;

    constexpr uint VEC = 4;
    constexpr uint TILE = 32 * VEC;
    uint full = (uint(H) / TILE) * TILE;

    // down_w layout: [E, D, H], row-major, matching mlx-lm SwitchLinear.
    for (uint kk = 0; kk < uint(K); ++kk) {
        uint e = uint(inds[kk]);
        float score = float(scores[kk]);
        uint row = (e * uint(D) + d) * uint(H);
        uint tmp_row = kk * uint(H);

        float part = 0.0f;
        for (uint h0 = lane * VEC; h0 < full; h0 += TILE) {
            part += float(tmp[tmp_row + h0 + 0]) * float(down_w[row + h0 + 0]);
            part += float(tmp[tmp_row + h0 + 1]) * float(down_w[row + h0 + 1]);
            part += float(tmp[tmp_row + h0 + 2]) * float(down_w[row + h0 + 2]);
            part += float(tmp[tmp_row + h0 + 3]) * float(down_w[row + h0 + 3]);
        }

        for (uint h = full + lane; h < uint(H); h += 32) {
            part += float(tmp[tmp_row + h]) * float(down_w[row + h]);
        }
        acc += score * part;
    }

    acc = simd_sum(acc);

    if (thread_index_in_simdgroup == 0) {
        out[d] = static_cast<T>(acc);
    }
"""


_moe_swiglu_hidden_simd_kernel = mx.fast.metal_kernel(
    name="moe_swiglu_hidden_single_token_simd_v2",
    input_names=["x", "gate_w", "up_w", "inds"],
    output_names=["tmp"],
    source=_MOE_SWIGLU_HIDDEN_SIMD_SRC,
    ensure_row_contiguous=True,
)

_moe_down_reduce_simd_kernel = mx.fast.metal_kernel(
    name="moe_down_reduce_single_token_simd_v2",
    input_names=["tmp", "down_w", "scores", "inds"],
    output_names=["out"],
    source=_MOE_DOWN_REDUCE_SIMD_SRC,
    ensure_row_contiguous=True,
)


def _min_rows(n: int) -> int:
    return max(1, min(ROWS_PER_THREADGROUP, int(n)))


def fused_routed_swiglu_single_token(
    x_1d: mx.array,
    gate_w: mx.array,
    up_w: mx.array,
    down_w: mx.array,
    inds_1d: mx.array,
    scores_1d: mx.array,
) -> mx.array:
    """Compute a weighted top-k SwiGLU MoE output for exactly one token.

    Args:
        x_1d:      [D]
        gate_w:    [E, H, D]
        up_w:      [E, H, D]
        down_w:    [E, D, H]
        inds_1d:   [K], integer expert ids
        scores_1d: [K], router weights, already normalized if the model does so

    Returns:
        [D] routed expert output, already reduced over top-k.

    The kernel specializes on (D, H, K, dtype).  That means the first call for a
    given model shape pays the MLX/Metal JIT cost; subsequent decode calls reuse
    the compiled kernels.
    """
    if x_1d.ndim != 1:
        raise ValueError(f"x_1d must be rank-1 [D], got shape {x_1d.shape}")
    if gate_w.ndim != 3 or up_w.ndim != 3 or down_w.ndim != 3:
        raise ValueError("expert weights must be [E,H,D], [E,H,D], [E,D,H]")

    e_gate, h_gate, d_gate = gate_w.shape
    e_up, h_up, d_up = up_w.shape
    e_down, d_down, h_down = down_w.shape
    d = int(x_1d.shape[0])
    k = int(inds_1d.size)

    if (e_gate, h_gate, d_gate) != (e_up, h_up, d_up):
        raise ValueError(f"gate/up shape mismatch: {gate_w.shape} vs {up_w.shape}")
    if e_gate != e_down or h_gate != h_down or d != d_gate or d != d_down:
        raise ValueError(
            "shape mismatch: expected gate/up [E,H,D], down [E,D,H], x [D]; "
            f"got x={x_1d.shape}, gate={gate_w.shape}, up={up_w.shape}, down={down_w.shape}"
        )
    if k != int(scores_1d.size):
        raise ValueError(f"inds and scores must have same length, got {k} and {scores_1d.size}")

    x_1d = mx.contiguous(x_1d)
    inds_1d = mx.contiguous(inds_1d.astype(mx.int32))
    scores_1d = mx.contiguous(scores_1d)

    hidden_rows = int(k * h_gate)
    tmp = _moe_swiglu_hidden_simd_kernel(
        inputs=[x_1d, gate_w, up_w, inds_1d],
        template=[("T", x_1d.dtype), ("D", d), ("H", int(h_gate)), ("K", k)],
        grid=(SIMD_WIDTH, hidden_rows, 1),
        threadgroup=(SIMD_WIDTH, _min_rows(hidden_rows), 1),
        output_shapes=[(k, int(h_gate))],
        output_dtypes=[x_1d.dtype],
    )[0]

    out = _moe_down_reduce_simd_kernel(
        inputs=[tmp, down_w, scores_1d, inds_1d],
        template=[("T", x_1d.dtype), ("D", d), ("H", int(h_gate)), ("K", k)],
        grid=(SIMD_WIDTH, d, 1),
        threadgroup=(SIMD_WIDTH, _min_rows(d), 1),
        output_shapes=[(d,)],
        output_dtypes=[x_1d.dtype],
    )[0]

    return out


@dataclass
class FastMoePatchStats:
    found: int = 0
    patched: int = 0
    skipped: int = 0
    verified: int = 0
    max_relative_error: float | None = None
    failures: list[tuple[int, str]] = field(default_factory=list)

    def add_error(self, layer_index: int, message: str) -> None:
        self.skipped += 1
        self.failures.append((layer_index, message))


class FastSingleTokenMoeBlock(nn.Module):
    """Inference wrapper for mlx-lm Qwen-style SparseMoeBlock.

    Fast path triggers only when the true token count is one, i.e.
    ``batch * sequence == 1``.  A prompt batch such as ``(B, 1, D)`` with
    ``B > 1`` correctly falls back to the original block.

    The wrapper stores the original block privately and delegates module
    introspection/update methods to it.  That avoids exposing parameters under a
    new public ``base`` subtree in the common MLX parameter traversal path.
    """

    def __init__(
        self,
        base_block: nn.Module,
        *,
        verified: bool = False,
        allow_unverified: bool = False,
    ):
        super().__init__()
        object.__setattr__(self, "_base", base_block)
        object.__setattr__(self, "_fast_moe_verified", bool(verified))
        object.__setattr__(self, "_fast_moe_allow_unverified", bool(allow_unverified))
        object.__setattr__(self, "_fast_moe_max_rel_error", None)
        self.train(bool(getattr(base_block, "training", True)))

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_base")

    @property
    def max_relative_error(self) -> float | None:
        return object.__getattribute__(self, "_fast_moe_max_rel_error")

    @property
    def top_k(self) -> int | None:
        return _get_top_k(self.base)

    @property
    def num_experts(self) -> int | None:
        return getattr(self.base, "num_experts", None)

    @property
    def norm_topk_prob(self) -> bool:
        return bool(getattr(self.base, "norm_topk_prob", False))

    @property
    def sharding_group(self) -> Any:
        return getattr(self.base, "sharding_group", None)

    @sharding_group.setter
    def sharding_group(self, value: Any) -> None:
        setattr(self.base, "sharding_group", value)

    def __getattr__(self, name: str) -> Any:
        # Delegate model-specific attributes such as gate, switch_mlp,
        # shared_expert, etc.  Only called after normal lookup fails.
        base = self.__dict__.get("_base", None)
        if base is not None and hasattr(base, name):
            return getattr(base, name)
        raise AttributeError(name)

    def __getitem__(self, key: str) -> Any:
        return self.base[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.base[key] = value

    # Delegate MLX module-tree methods so save/load/update-style code sees the
    # original block's parameter names under this mlp node, not mlp.base.*.
    def items(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base, "items"):
            return self.base.items(*args, **kwargs)
        return super().items(*args, **kwargs)

    def parameters(self, *args: Any, **kwargs: Any) -> Any:
        return self.base.parameters(*args, **kwargs)

    def trainable_parameters(self, *args: Any, **kwargs: Any) -> Any:
        return self.base.trainable_parameters(*args, **kwargs)

    def children(self, *args: Any, **kwargs: Any) -> Any:
        return self.base.children(*args, **kwargs)

    def leaf_modules(self, *args: Any, **kwargs: Any) -> Any:
        return self.base.leaf_modules(*args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base.update(*args, **kwargs)
        return self if out is self.base else out

    def freeze(self, *args: Any, **kwargs: Any) -> Any:
        self.base.freeze(*args, **kwargs)
        return self

    def unfreeze(self, *args: Any, **kwargs: Any) -> Any:
        self.base.unfreeze(*args, **kwargs)
        return self

    def set_dtype(self, *args: Any, **kwargs: Any) -> Any:
        self.base.set_dtype(*args, **kwargs)
        return self

    def train(self, mode: bool = True) -> "FastSingleTokenMoeBlock":
        try:
            super().train(mode)
        except TypeError:
            super().train()
        base = object.__getattribute__(self, "_base")
        try:
            base.train(mode)
        except TypeError:
            base.train()
        return self

    def eval(self) -> "FastSingleTokenMoeBlock":
        return self.train(False)

    def make_weights_contiguous(self) -> None:
        """Store dense expert weights as contiguous arrays to avoid per-call copies."""
        sw = self.base.switch_mlp
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sw, proj_name)
            proj.weight = mx.contiguous(proj.weight)

    def _supports_structure(self, *, require_inference: bool = False) -> bool:
        base = self.base
        if require_inference and (
            bool(getattr(self, "training", False))
            or bool(getattr(base, "training", False))
        ):
            return False
        if getattr(base, "sharding_group", None) is not None:
            return False
        if _get_top_k(base) is None:
            return False
        if not hasattr(base, "gate") or not hasattr(base, "switch_mlp"):
            return False
        if not hasattr(base, "shared_expert") or not hasattr(base, "shared_expert_gate"):
            return False

        sw = base.switch_mlp
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sw, proj_name, None)
            if proj is None or not hasattr(proj, "weight"):
                return False
            # QuantizedSwitchLinear has scales/biases and packed integer weights.
            # This dense kernel deliberately does not decode that format.
            if hasattr(proj, "scales") or hasattr(proj, "biases"):
                return False
            if hasattr(proj, "bias"):
                return False

        try:
            gate_w = sw.gate_proj.weight
            up_w = sw.up_proj.weight
            down_w = sw.down_proj.weight
            if gate_w.ndim != 3 or up_w.ndim != 3 or down_w.ndim != 3:
                return False
            e_gate, h_gate, d_gate = gate_w.shape
            e_up, h_up, d_up = up_w.shape
            e_down, d_down, h_down = down_w.shape
            if (e_gate, h_gate, d_gate) != (e_up, h_up, d_up):
                return False
            if e_gate != e_down or h_gate != h_down or d_gate != d_down:
                return False
        except Exception:
            return False

        return True

    def _supports_fast_path(self) -> bool:
        return self._supports_structure(require_inference=True)

    def _route_qwen_softmax_topk(self, x: mx.array) -> tuple[mx.array, mx.array]:
        gates = self.base.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = int(self.top_k)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def _forward_fast(self, x: mx.array) -> mx.array:
        d = int(x.shape[-1])
        inds, scores = self._route_qwen_softmax_topk(x)
        x_1d = x.reshape((d,))
        inds_1d = inds.reshape((int(self.top_k),))
        scores_1d = scores.reshape((int(self.top_k),))

        sw = self.base.switch_mlp
        routed = fused_routed_swiglu_single_token(
            x_1d=x_1d,
            gate_w=sw.gate_proj.weight,
            up_w=sw.up_proj.weight,
            down_w=sw.down_proj.weight,
            inds_1d=inds_1d,
            scores_1d=scores_1d,
        ).reshape(x.shape)

        # Preserve the Qwen-style shared expert branch exactly.
        shared = mx.sigmoid(self.base.shared_expert_gate(x)) * self.base.shared_expert(x)
        return routed + shared

    def verify_against_base(
        self,
        *,
        probe_tokens: int = 8,
        tolerance: float = 5e-3,
        seed: int = 0,
        dtype: Any | None = None,
    ) -> tuple[bool, float]:
        """Run a numerical probe and enable the fast path only if it passes.

        This catches model families whose block looks structurally similar but
        uses different router math, such as sigmoid routing or grouped top-k.
        """
        if not self._supports_structure(require_inference=False):
            object.__setattr__(self, "_fast_moe_verified", False)
            object.__setattr__(self, "_fast_moe_max_rel_error", float("inf"))
            return False, float("inf")

        old_mode = bool(getattr(self.base, "training", False))
        self.eval()

        sw = self.base.switch_mlp
        d = int(sw.gate_proj.weight.shape[-1])
        dtype = dtype or sw.gate_proj.weight.dtype
        max_rel = 0.0

        try:
            n_probe = max(1, int(probe_tokens))
            keys = mx.random.split(mx.random.key(seed), n_probe)
            for probe_idx in range(n_probe):
                x = mx.random.normal((1, 1, d), dtype=dtype, key=keys[probe_idx])
                ref = self.base(x)
                fast = self._forward_fast(x)

                diff = mx.max(mx.abs(fast - ref))
                denom = mx.max(mx.abs(ref))
                mx.eval(diff, denom)
                diff_v = _scalar_to_float(diff)
                denom_v = max(_scalar_to_float(denom), 1e-6)
                max_rel = max(max_rel, diff_v / denom_v)
        finally:
            self.train(old_mode)

        ok = max_rel <= float(tolerance)
        object.__setattr__(self, "_fast_moe_verified", ok)
        object.__setattr__(self, "_fast_moe_max_rel_error", max_rel)
        return ok, max_rel

    def __call__(self, x: mx.array) -> mx.array:
        d = int(x.shape[-1])
        n_tokens = int(x.size // d)

        verified = bool(object.__getattribute__(self, "_fast_moe_verified"))
        allow_unverified = bool(object.__getattribute__(self, "_fast_moe_allow_unverified"))
        if n_tokens != 1 or not (verified or allow_unverified) or not self._supports_fast_path():
            return self.base(x)
        return self._forward_fast(x)

    def __repr__(self) -> str:
        status = "verified" if self._fast_moe_verified else "unverified"
        return f"FastSingleTokenMoeBlock({status}, base={self.base!r})"


def _get_top_k(block: nn.Module) -> int | None:
    value = getattr(block, "top_k", None)
    if value is None:
        value = getattr(block, "num_experts_per_tok", None)
    if value is None:
        return None
    try:
        value = int(value)
    except Exception:
        return None
    return value if value > 0 else None


def _scalar_to_float(x: mx.array) -> float:
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)


def _candidate_layer_containers(model: Any) -> Iterable[Any]:
    yield model
    for name in ("language_model", "model"):
        obj = getattr(model, name, None)
        if obj is not None:
            yield obj
            nested = getattr(obj, "model", None)
            if nested is not None:
                yield nested


def _find_layers(model: Any) -> Any:
    for obj in _candidate_layer_containers(model):
        layers = getattr(obj, "layers", None)
        if layers is not None:
            return layers
    raise ValueError("Could not find model.layers; patch manually with FastSingleTokenMoeBlock(block).")


def patch_single_token_moe(
    model: Any,
    *,
    verify: bool = True,
    probe_tokens: int = 8,
    tolerance: float = 5e-3,
    seed: int = 0,
    strict: bool = False,
    make_weights_contiguous: bool = True,
    verbose: bool = False,
) -> Any:
    """Patch mlx-lm style ``layers[*].mlp`` MoE blocks in-place.

    Args:
        model: mlx-lm style model with ``layers`` or ``language_model.layers``.
        verify: If true, run a per-layer numerical probe before replacing it.
            Failed layers are skipped unless ``strict=True``.
        probe_tokens: Number of random single-token probes per layer.  Use 50
            for a stricter preflight; 8 is a practical startup default.
        tolerance: Maximum relative error allowed by the probe.
        seed: PRNG seed used for deterministic probes.
        strict: Raise instead of silently skipping unsupported/failed layers.
        make_weights_contiguous: Convert dense expert weights to contiguous
            arrays once at patch time, avoiding repeated safety copies.
        verbose: Print patch decisions.

    Returns:
        The same model.  Patch metadata is stored at
        ``model._fast_single_token_moe_stats``.
    """
    layers = _find_layers(model)
    stats = FastMoePatchStats()

    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, FastSingleTokenMoeBlock):
            stats.found += 1
            stats.patched += 1
            continue
        if mlp is None or not hasattr(mlp, "switch_mlp") or not hasattr(mlp, "gate"):
            continue

        stats.found += 1
        wrapper = FastSingleTokenMoeBlock(mlp, allow_unverified=not verify)
        if not wrapper._supports_structure(require_inference=False):
            msg = "unsupported structure, sharding state, quantized experts, or biased projections"
            stats.add_error(i, msg)
            if strict:
                raise ValueError(f"Layer {i}: {msg}")
            if verbose:
                print(f"[fast-moe] skip layer {i}: {msg}")
            continue

        if make_weights_contiguous:
            wrapper.make_weights_contiguous()

        if verify:
            ok, rel = wrapper.verify_against_base(
                probe_tokens=probe_tokens,
                tolerance=tolerance,
                seed=seed + i,
            )
            if stats.max_relative_error is None:
                stats.max_relative_error = rel
            else:
                stats.max_relative_error = max(stats.max_relative_error, rel)
            if not ok:
                msg = f"verification failed: max relative error {rel:.6g} > {tolerance:.6g}"
                stats.add_error(i, msg)
                if strict:
                    raise ValueError(f"Layer {i}: {msg}")
                if verbose:
                    print(f"[fast-moe] skip layer {i}: {msg}")
                continue
            stats.verified += 1

        layer.mlp = wrapper
        stats.patched += 1
        if verbose:
            rel_msg = ""
            if wrapper.max_relative_error is not None:
                rel_msg = f", rel_err={wrapper.max_relative_error:.3g}"
            print(f"[fast-moe] patched layer {i}{rel_msg}")

    if stats.patched == 0:
        message = "No compatible MoE blocks were patched."
        if stats.failures:
            message += " First failure: " + stats.failures[0][1]
        if strict:
            raise ValueError(message)
        if verbose:
            print(f"[fast-moe] {message}")

    object.__setattr__(model, "_fast_single_token_moe_stats", stats)
    return model


def unpatch_single_token_moe(model: Any) -> Any:
    """Restore original MoE blocks previously wrapped by patch_single_token_moe."""
    layers = _find_layers(model)
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, FastSingleTokenMoeBlock):
            layer.mlp = mlp.base
    return model


def reference_moe_block(base_block: nn.Module, x: mx.array) -> mx.array:
    """Reference implementation for numerical checks against the wrapped block."""
    return base_block(x)


def max_relative_error(block_a: nn.Module, block_b: nn.Module, x: mx.array) -> float:
    """Return max(abs(a-b)) / max(abs(a), 1e-6) for two block outputs."""
    a = block_a(x)
    b = block_b(x)
    diff = mx.max(mx.abs(a - b))
    denom = mx.max(mx.abs(a))
    mx.eval(diff, denom)
    return _scalar_to_float(diff) / max(_scalar_to_float(denom), 1e-6)


def benchmark_decode_block(block: nn.Module, x: mx.array, iters: int = 200, warmup: int = 10) -> float:
    """Return average milliseconds for a single-token MoE block.

    The call forces evaluation each iteration because MLX execution is lazy.
    """
    import time

    for _ in range(int(warmup)):
        mx.eval(block(x))

    start = time.perf_counter()
    for _ in range(int(iters)):
        mx.eval(block(x))
    return (time.perf_counter() - start) * 1000.0 / float(iters)


def benchmark_original_vs_fast(
    block: nn.Module,
    x: mx.array,
    *,
    iters: int = 200,
    warmup: int = 10,
    verify: bool = True,
    probe_tokens: int = 8,
    tolerance: float = 5e-3,
) -> dict[str, float]:
    """Convenience helper for one MoE block.

    Returns a dict with original ms, fast ms, speedup, and probe error.  If
    verification is disabled, the fast wrapper assumes Qwen-style routing.
    """
    fast = FastSingleTokenMoeBlock(block, allow_unverified=not verify)
    if verify:
        ok, err = fast.verify_against_base(probe_tokens=probe_tokens, tolerance=tolerance)
        if not ok:
            raise ValueError(f"Fast path verification failed: max relative error {err:.6g}")
    else:
        err = max_relative_error(block, fast, x)

    orig_ms = benchmark_decode_block(block, x, iters=iters, warmup=warmup)
    fast_ms = benchmark_decode_block(fast, x, iters=iters, warmup=warmup)
    return {
        "original_ms": orig_ms,
        "fast_ms": fast_ms,
        "speedup": orig_ms / fast_ms if fast_ms > 0 else float("inf"),
        "max_relative_error": err,
    }
