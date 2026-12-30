# Historical prototype. Performance estimates in comments are unverified.
"""
Fast single-token MoE path for MLX / mlx-lm style SwitchGLU experts.

This is aimed at autoregressive decode (batch*sequence == 1), dense fp16/bf16
expert weights, and top-k sparse SwiGLU MoE blocks such as Qwen3-Next/Qwen3.5-MoE.
It intentionally falls back to the original block for prefill, training, quantized
experts, sharded experts, or biased SwitchLinear modules.

Usage:
    from fast_single_token_moe import patch_single_token_moe
    model = patch_single_token_moe(model)

Then run generation normally.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn


THREADS = 256


# Kernel 1: for each selected expert k and hidden channel h, compute
#   tmp[k, h] = silu(x @ W_gate[e, h, :]) * (x @ W_up[e, h, :])
# using one threadgroup per (k, h) and a parallel reduction over D.
_MOE_SWIGLU_HIDDEN_SRC = r"""
    threadgroup float s_gate[256];
    threadgroup float s_up[256];

    uint lid = thread_index_in_threadgroup;
    uint group = threadgroup_position_in_grid.x;   // 0 .. K*H-1
    if (group >= K * H) {
        return;
    }

    uint kk = group / H;
    uint h = group - kk * H;
    uint e = uint(inds[kk]);

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    // gate_w/up_w layout: [E, H, D], row-major, as in mlx-lm SwitchLinear.
    uint row = (e * H + h) * D;
    for (uint d = lid; d < D; d += 256) {
        float xv = float(x[d]);
        gate_acc += xv * float(gate_w[row + d]);
        up_acc += xv * float(up_w[row + d]);
    }

    s_gate[lid] = gate_acc;
    s_up[lid] = up_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            s_gate[lid] += s_gate[lid + stride];
            s_up[lid] += s_up[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        float g = s_gate[0];
        float u = s_up[0];
        float silu = g / (1.0f + metal::exp(-g));
        tmp[group] = static_cast<T>(silu * u);
    }
"""


# Kernel 2: for each output channel d, compute
#   out[d] = sum_k score[k] * dot(tmp[k, :], W_down[expert[k], d, :])
# using one threadgroup per output channel and a parallel reduction over H.
_MOE_DOWN_REDUCE_SRC = r"""
    threadgroup float s_acc[256];

    uint lid = thread_index_in_threadgroup;
    uint d = threadgroup_position_in_grid.x;       // 0 .. D-1
    if (d >= D) {
        return;
    }

    float acc = 0.0f;

    // down_w layout: [E, D, H], row-major, as in mlx-lm SwitchLinear.
    for (uint kk = 0; kk < K; ++kk) {
        uint e = uint(inds[kk]);
        float score = float(scores[kk]);
        uint row = (e * D + d) * H;
        uint tmp_row = kk * H;

        float part = 0.0f;
        for (uint h = lid; h < H; h += 256) {
            part += float(tmp[tmp_row + h]) * float(down_w[row + h]);
        }
        acc += score * part;
    }

    s_acc[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            s_acc[lid] += s_acc[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        out[d] = static_cast<T>(s_acc[0]);
    }
"""


_moe_swiglu_hidden_kernel = mx.fast.metal_kernel(
    name="moe_swiglu_hidden_single_token_v1",
    input_names=["x", "gate_w", "up_w", "inds"],
    output_names=["tmp"],
    source=_MOE_SWIGLU_HIDDEN_SRC,
    ensure_row_contiguous=True,
)

_moe_down_reduce_kernel = mx.fast.metal_kernel(
    name="moe_down_reduce_single_token_v1",
    input_names=["tmp", "down_w", "scores", "inds"],
    output_names=["out"],
    source=_MOE_DOWN_REDUCE_SRC,
    ensure_row_contiguous=True,
)


def fused_routed_swiglu_single_token(
    x_1d: mx.array,
    gate_w: mx.array,
    up_w: mx.array,
    down_w: mx.array,
    inds_1d: mx.array,
    scores_1d: mx.array,
) -> mx.array:
    """Compute weighted top-k SwiGLU MoE output for exactly one token.

    Args:
        x_1d:        [D]
        gate_w:      [E, H, D]
        up_w:        [E, H, D]
        down_w:      [E, D, H]
        inds_1d:     [K], integer expert ids
        scores_1d:   [K], router weights, usually normalized if the model does that

    Returns:
        [D] routed expert output, already reduced over top-k.
    """
    if x_1d.ndim != 1:
        raise ValueError(f"x_1d must be rank-1 [D], got shape {x_1d.shape}")
    if gate_w.ndim != 3 or up_w.ndim != 3 or down_w.ndim != 3:
        raise ValueError("expert weights must be [E,H,D], [E,H,D], [E,D,H]")

    e_gate, h_gate, d_gate = gate_w.shape
    e_up, h_up, d_up = up_w.shape
    e_down, d_down, h_down = down_w.shape
    d = x_1d.shape[0]
    k = inds_1d.size

    if (e_gate, h_gate, d_gate) != (e_up, h_up, d_up):
        raise ValueError(f"gate/up shape mismatch: {gate_w.shape} vs {up_w.shape}")
    if e_gate != e_down or h_gate != h_down or d != d_gate or d != d_down:
        raise ValueError(
            "shape mismatch: expected gate/up [E,H,D], down [E,D,H], x [D]; "
            f"got x={x_1d.shape}, gate={gate_w.shape}, up={up_w.shape}, down={down_w.shape}"
        )
    if k != scores_1d.size:
        raise ValueError(f"inds and scores must have same length, got {k} and {scores_1d.size}")

    x_1d = mx.contiguous(x_1d)
    inds_1d = mx.contiguous(inds_1d.astype(mx.int32))
    scores_1d = mx.contiguous(scores_1d)

    tmp = _moe_swiglu_hidden_kernel(
        inputs=[x_1d, gate_w, up_w, inds_1d],
        template=[("T", x_1d.dtype), ("D", int(d)), ("H", int(h_gate)), ("K", int(k))],
        grid=(int(k * h_gate * THREADS), 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(int(k), int(h_gate))],
        output_dtypes=[x_1d.dtype],
    )[0]

    out = _moe_down_reduce_kernel(
        inputs=[tmp, down_w, scores_1d, inds_1d],
        template=[("T", x_1d.dtype), ("D", int(d)), ("H", int(h_gate)), ("K", int(k))],
        grid=(int(d * THREADS), 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(int(d),)],
        output_dtypes=[x_1d.dtype],
    )[0]

    return out


class FastSingleTokenMoeBlock(nn.Module):
    """Wrapper for mlx-lm Qwen-style SparseMoeBlock.

    Fast path:
      - inference only
      - exactly one token (batch * sequence == 1)
      - dense SwitchLinear expert weights, no quantized scales/biases
      - no sharding group

    Fallback path calls the original MoE block unchanged.
    """

    def __init__(self, base_block: nn.Module):
        super().__init__()
        self.base = base_block
        self.num_experts = getattr(base_block, "num_experts", None)
        self.top_k = getattr(base_block, "top_k", getattr(base_block, "num_experts_per_tok", None))
        self.norm_topk_prob = getattr(base_block, "norm_topk_prob", False)
        self.sharding_group = getattr(base_block, "sharding_group", None)

    def _supports_fast_path(self) -> bool:
        if self.training or getattr(self.base, "training", False):
            return False
        if getattr(self.base, "sharding_group", None) is not None:
            return False
        if not hasattr(self.base, "switch_mlp"):
            return False
        if not hasattr(self.base, "shared_expert") or not hasattr(self.base, "shared_expert_gate"):
            return False

        sw = self.base.switch_mlp
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sw, proj_name, None)
            if proj is None or not hasattr(proj, "weight"):
                return False
            # QuantizedSwitchLinear has scales/biases and packed uint weights. This dense
            # kernel deliberately does not try to decode that format.
            if hasattr(proj, "scales") or hasattr(proj, "biases"):
                return False
            if hasattr(proj, "bias"):
                return False
        return True

    def _route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        gates = self.base.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = int(self.top_k)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def __call__(self, x: mx.array) -> mx.array:
        d = int(x.shape[-1])
        n_tokens = int(x.size // d)

        if n_tokens != 1 or not self._supports_fast_path():
            return self.base(x)

        inds, scores = self._route(x)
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

        # Preserve the model's shared expert branch exactly as in mlx-lm Qwen-style blocks.
        shared = mx.sigmoid(self.base.shared_expert_gate(x)) * self.base.shared_expert(x)
        return routed + shared


def patch_single_token_moe(model: Any) -> Any:
    """Patch mlx-lm style model.layers[*].mlp MoE blocks in-place.

    Returns the same model for convenience.
    """
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "language_model"):
        layers = getattr(model.language_model, "layers", None)
    if layers is None:
        raise ValueError("Could not find model.layers; patch manually with FastSingleTokenMoeBlock(block).")

    patched = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "switch_mlp") and hasattr(mlp, "gate"):
            layer.mlp = FastSingleTokenMoeBlock(mlp)
            patched += 1

    if patched == 0:
        raise ValueError("No mlx-lm style MoE blocks found to patch.")
    return model


def reference_moe_block(base_block: nn.Module, x: mx.array) -> mx.array:
    """Reference implementation for numerical checks against the wrapped block."""
    return base_block(x)


def benchmark_decode_block(block: nn.Module, x: mx.array, iters: int = 200) -> float:
    """Return average milliseconds for a single-token MoE block.

    The call forces evaluation each iteration because MLX execution is lazy.
    """
    import time

    for _ in range(10):
        mx.eval(block(x))

    start = time.perf_counter()
    for _ in range(iters):
        mx.eval(block(x))
    return (time.perf_counter() - start) * 1000.0 / iters
