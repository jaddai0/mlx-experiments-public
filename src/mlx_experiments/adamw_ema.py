"""One-pass AdamW and EMA with FP32 or BF16 first moments for MLX adapter training on Metal.

Keep the clipping and bias correction arithmetic of MLX, including the
optimizer's current learning rate. Callers retain the ordinary MLX state tree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from .bf16_adamw import BFloat16AdamW
from .lora_plus_optimizer import LoRAPlusOptimizer, is_lora_b_parameter


@dataclass
class Update:
    parameters: dict[str, mx.array]
    ema: dict[str, mx.array]
    norm: mx.array | None


@lru_cache(maxsize=1)
def _adam_kernel():
    return mx.fast.metal_kernel(
        name="adapter_adamw_ema",
        input_names=["p", "grad", "moment", "variance", "shadow", "c"],
        output_names=["param_out", "moment_out", "variance_out", "ema_out"],
        header="#pragma clang fp contract(off)\n",
        source="""
            const uint i = thread_position_in_grid.x;
            const float g = grad[i] * c[0];
            // MLX multiplies beta and the previous moment at storage precision.
            // The gradient promotes the sum to float for the parameter update.
            const float prev = float(Moment(float(Moment(c[2])) * float(moment[i])));
            const float m = prev + c[3] * g;
            const float v = c[4] * variance[i] + c[5] * (g * g);
            const float denom = metal::precise::sqrt(v) * c[7] + c[8];
            const float updated = p[i] * c[1] - metal::precise::divide(c[6] * m, denom);
            param_out[i] = updated;
            moment_out[i] = Moment(m);
            variance_out[i] = v;
            const float e = shadow[i];
            if constexpr (incremental) {
                ema_out[i] = e + c[10] * (updated - e);
            } else {
                ema_out[i] = c[9] * e + c[10] * updated;
            }
        """,
    )


@lru_cache(maxsize=1)
def _square_kernel():
    return mx.fast.metal_kernel(
        name="adapter_partial_sqnorm",
        input_names=["x"],
        output_names=["y"],
        header="#pragma clang fp contract(off)\n",
        source="""
            const uint row = threadgroup_position_in_grid.y;
            const uint lane = thread_position_in_threadgroup.x;
            const uint width = threads_per_threadgroup.x;
            const uint n = x_shape[0];
            const uint span = (n + rows - 1) / rows;
            const uint end = min(n, (row + 1) * span);
            float acc = 0;
            for (uint i = row * span + lane * 4; i < end; i += width * 4) {
                if (i + 4 <= end) {
                    float a = x[i], b = x[i+1], c = x[i+2], d = x[i+3];
                    acc += a * a;
                    acc += b * b;
                    acc += c * c;
                    acc += d * d;
                } else {
                    for (uint j = i; j < end; ++j) acc += x[j] * x[j];
                }
            }
            threadgroup float partial[32];
            float s = simd_sum(acc);
            if (width > 32) {
                if ((lane & 31) == 0) partial[lane / 32] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 32) s = simd_sum(lane < width / 32 ? partial[lane] : 0.0f);
            }
            if (lane == 0) y[row] = s;
        """,
    )


def _squared_norm(x):
    # MLX 0.32.5 Metal all_reduce_dispatch, four reads per thread. Fuse
    # squaring into the first pass. Keep stock order for the final reduction.
    n = x.size
    rows = 1 if n <= 4096 else (128 if n <= 2**24 else 4096)
    threads = min(1024, 32 * ((n + 128 * rows - 1) // (128 * rows)))
    (partial,) = _square_kernel()(
        inputs=[x.reshape(-1)],
        template=[("rows", rows)],
        grid=(threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.float32],
    )
    return partial.sum() if rows > 1 else partial.reshape(())


def _adam_update(p, gradient, moment, variance, shadow, constants, incremental):
    return _adam_kernel()(
        inputs=[p, gradient, moment, variance, shadow, constants],
        template=[("incremental", incremental), ("Moment", moment.dtype)],
        grid=(p.size, 1, 1),
        threadgroup=(min(256, p.size), 1, 1),
        output_shapes=[p.shape] * 4,
        output_dtypes=[mx.float32, moment.dtype, mx.float32, mx.float32],
    )


@lru_cache(maxsize=2)
def _available(moment_dtype=mx.float32) -> bool:
    """Exercise both kernels once on private data before touching a real update."""
    try:
        x = mx.ones((4097,), mx.float32)
        if _squared_norm(x).item() != x.size:
            raise ValueError("incorrect partial norm")
        p = x[:33]
        prev = (p * 0.56640625).astype(moment_dtype)
        c = mx.array([0.5, 0.75, 0.9, 0.1, 0, 1, 0.125, 1, 0, 0.5, 0.5], mx.float32)
        m = 0.9 * prev + 0.1 * (p * 0.5)
        updated = 0.75 * p - 0.125 * m / 0.5
        for incremental in (False, True):
            actual = _adam_update(p, p, prev, p, p * 0.125, c, incremental)
            expected = (updated, m.astype(moment_dtype), 0.25, 0.0625 + 0.5 * updated)
            if not all(mx.all(a == b).item() for a, b in zip(actual, expected, strict=True)):
                raise ValueError("incorrect AdamW or EMA output")
    except (RuntimeError, ValueError, OSError) as exc:
        logging.getLogger(__name__).warning("Using stock AdamW and EMA after Metal probe failed: %s", exc)
        return False
    return True


def _constants(opt, step, clip, decay):
    b1, b2 = opt.betas
    lr = opt.learning_rate
    c1 = lr / (1.0 - b1**step) if opt.bias_correction else lr
    c2 = mx.rsqrt(1.0 - b2**step) if opt.bias_correction else mx.array(1.0)
    return mx.stack(
        [
            clip,
            1.0 - lr * opt.weight_decay,
            mx.array(b1),
            mx.array(1.0 - b1),
            mx.array(b2),
            mx.array(1.0 - b2),
            c1,
            c2,
            mx.array(opt.eps),
            mx.array(decay),
            mx.array(1.0 - decay),
        ]
    ).astype(mx.float32)


def _slot(value):
    return isinstance(value, dict) and len(value) == 2 and "m" in value and "v" in value


@dataclass(frozen=True)
class Prepared:
    """An eligible update held across the caller's finite check and LR change."""

    optimizer: optim.AdamW
    step: mx.array
    grads: dict
    parameters: dict
    slots: dict
    ema: dict
    norm: mx.array | None
    clip: mx.array
    wrapper: BFloat16AdamW | None = None

    def _stage(self, decay: float, incremental: bool = False):
        if self.optimizer.step is not self.step:
            raise RuntimeError("The prepared optimizer step is stale")
        next_step = self.step + 1
        constants = _constants(self.optimizer, next_step, self.clip, decay)
        output = {}
        for key, p in self.parameters.items():
            slot = self.slots[key]
            output[key] = _adam_update(p, self.grads[key], slot["m"], slot["v"], self.ema[key], constants, incremental)
        return output, next_step

    def _commit(self, output, next_step):
        for key, (_, first, second, _) in output.items():
            self.slots[key].update(m=first, v=second)
        self.optimizer.state["step"] = next_step
        if self.wrapper is not None:
            # The kernel performed the usual post-update cast in each output store.
            self.wrapper._total_casts += len(output)

    def apply(self, *, decay: float, incremental: bool = False) -> Update:
        output, next_step = self._stage(decay, incremental)
        mx.eval(output, next_step)
        self._commit(output, next_step)
        return Update(
            {k: v[0] for k, v in output.items()},
            {k: v[3] for k, v in output.items()},
            self.norm,
        )

    def apply_adapter(self, module, *, decay: float) -> dict:
        """Install a weighted EMA update on a native adapter. Return the new shadow tree."""
        result = self.apply(decay=decay)
        module.update(tree_unflatten(list(result.parameters.items())))
        return tree_unflatten(list(result.ema.items()))


def prepare(
    optimizer,
    gradients,
    parameters: dict[str, mx.array],
    ema: dict[str, mx.array],
    *,
    max_norm: float | None,
) -> Prepared | None:
    """Build a lazy clip coefficient without mutating weights, moments, LR or step."""
    wrapper = optimizer if type(optimizer) is BFloat16AdamW else None
    if wrapper is not None:
        if (
            not wrapper._cast_momentum
            or not wrapper._momentum_cast_complete
            or wrapper.momentum_precision != mx.bfloat16
        ):
            return None
        optimizer = wrapper.optimizer
    moment_dtype = mx.bfloat16 if wrapper is not None else mx.float32
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or type(optimizer) is not optim.AdamW
        or getattr(optimizer, "_schedulers", None) != {}
        or not isinstance(optimizer.state.get("learning_rate"), mx.array)
        or not isinstance(optimizer.state.get("step"), mx.array)
        or optimizer.learning_rate.dtype != mx.float32
        or optimizer.learning_rate.ndim
        or optimizer.step.dtype != mx.uint64
        or optimizer.step.ndim
        or not parameters
        or parameters.keys() != ema.keys()
        or (max_norm is not None and max_norm < 0)
    ):
        return None
    grads = tree_flatten(gradients, destination={})
    slots = tree_flatten(optimizer.state, is_leaf=_slot, destination={})
    if grads.keys() != parameters.keys() or slots.keys() != parameters.keys() | {
        "step",
        "learning_rate",
    }:
        return None
    for k, p in parameters.items():
        slot = slots[k]
        if (
            not _slot(slot)
            or not isinstance(p, mx.array)
            or not 0 < p.size < 2**31
            or p.dtype != mx.float32
            or not isinstance(slot["m"], mx.array)
            or slot["m"].dtype != moment_dtype
            or slot["m"].shape != p.shape
            or any(
                not isinstance(x, mx.array) or x.dtype != mx.float32 or x.shape != p.shape
                for x in (grads[k], ema[k], slot["v"])
            )
        ):
            return None
    if not _available(moment_dtype):
        return None
    if max_norm is None:
        norm, clip = None, mx.array(1.0)
    else:
        norm = mx.sqrt(sum(_squared_norm(g) for g in grads.values()))
        clip = mx.minimum(max_norm / (norm + 1e-6), 1.0)
    return Prepared(optimizer, optimizer.step, grads, parameters, slots, ema, norm, clip, wrapper)


@dataclass(frozen=True)
class PreparedLoRAPlus:
    """One global clipping decision followed by two independently scheduled updates."""

    a: Prepared
    b: Prepared
    keys: tuple[str, ...]
    norm: mx.array

    def apply_adapter(self, module, *, decay: float) -> dict:
        # Check both steps and finish all kernels before publishing either set of slots.
        a, step_a = self.a._stage(decay)
        b, step_b = self.b._stage(decay)
        mx.eval(a, b, step_a, step_b)
        updates = a | b
        weights = tree_unflatten([(k, updates[k][0]) for k in self.keys])
        shadow = tree_unflatten([(k, updates[k][3]) for k in self.keys])
        self.a._commit(a, step_a)
        self.b._commit(b, step_b)
        module.update(weights)
        return shadow


def _prepare_plus(optimizer, gradients, parameters, ema, max_norm):
    if optimizer._b_parameter_predicate is not is_lora_b_parameter:
        return None
    grads = tree_flatten(gradients, destination={})
    if grads.keys() != parameters.keys() or parameters.keys() != ema.keys():
        return None
    groups = []
    for is_b, opt in ((False, optimizer.optimizer_a), (True, optimizer.optimizer_b)):
        keys = [k for k in parameters if is_lora_b_parameter(k) == is_b]
        group = prepare(
            opt,
            {k: grads[k] for k in keys},
            {k: parameters[k] for k in keys},
            {k: ema[k] for k in keys},
            max_norm=None,
        )
        if group is None:
            return None
        groups.append(group)
    a, b = groups
    if a.optimizer is b.optimizer:
        return None
    # The stock trainer clips in gradient traversal order, before LoRA+ splits the tree.
    norm = mx.sqrt(sum(_squared_norm(g) for g in grads.values()))
    clip = mx.minimum(max_norm / (norm + 1e-6), 1.0)
    return PreparedLoRAPlus(replace(a, clip=clip), replace(b, clip=clip), tuple(parameters), norm)


def prepare_adapter(optimizer, gradients, module, shadow, max_norm: float) -> Prepared | PreparedLoRAPlus | None:
    """For trainers that check finiteness before accepting a step and changing LR.

    Use their existing no-clipping path when a non-positive bound disables clipping.
    Leave lazy initialization to the stock optimizer on update one.
    """
    if max_norm <= 0 or shadow is None or type(optimizer) not in (optim.AdamW, BFloat16AdamW, LoRAPlusOptimizer):
        return None
    parameters = tree_flatten(module.trainable_parameters(), destination={})
    ema = tree_flatten(shadow, destination={})
    if type(optimizer) is LoRAPlusOptimizer:
        return _prepare_plus(optimizer, gradients, parameters, ema, max_norm)
    return prepare(optimizer, gradients, parameters, ema, max_norm=max_norm)


def try_update(
    optimizer,
    gradients,
    parameters: dict[str, mx.array],
    ema: dict[str, mx.array],
    *,
    decay: float,
    max_norm: float | None,
    incremental: bool = False,
) -> Update | None:
    """Return None without advancing unsupported optimizers.

    Inputs are the original gradient tree and flat, name-matched parameters
    and shadow. For pre-clipped gradients pass max_norm=None. Select incremental
    for e + (1 - decay) * (p - e), weighted sums otherwise. On success install
    the returned parameters and EMA together. All kernels finish before any
    Adam state is published.
    """
    plan = prepare(optimizer, gradients, parameters, ema, max_norm=max_norm)
    return None if plan is None else plan.apply(decay=decay, incremental=incremental)


def lora_keys(paths):
    """Flatten the paired A, B arrays in the same order as the adapter checkpoint."""
    return tuple(f"{path}.lora_{side}" for path in paths for side in ("A", "B"))


def update_incremental(optimizer, gradients, keys, arrays, ema_box, install, *, decay, max_norm):
    """Update ordered FP32 LoRA arrays with an incremental EMA. None selects the standard path."""
    if max_norm is None or ema_box[0] is None:
        return None
    result = try_update(
        optimizer,
        gradients,
        dict(zip(keys, arrays, strict=True)),
        dict(zip(keys, ema_box[0], strict=True)),
        decay=decay,
        max_norm=max_norm,
        incremental=True,
    )
    if result is None:
        return None
    install([result.parameters[k] for k in keys])
    ema_box[0] = [result.ema[k] for k in keys]
    return result.norm
