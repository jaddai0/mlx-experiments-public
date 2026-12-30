"""One-time, inference-only LoRA projection copies. No global training switches."""

from collections.abc import Iterable, MutableMapping

import mlx.core as mx
from mlx import nn

from mflux.models.common.kernels import affine_gemm, frozen_gemm, lora_fold, lora_merge
from mflux.models.common.lora.layer.dense_weight import dense_weight
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear


class FoldedProjection(nn.Module):
    """Frozen (out, in) weight. Accumulate in float32 and round once to the activation dtype."""

    def __init__(self, weight: mx.array, *, transposed: bool | None = None):
        super().__init__()
        # Preserve the measured NN layout when selecting a subset of the wide MOSS projection.
        if transposed is None:
            transposed = weight.dtype == mx.float16 and weight.shape == (16384, 3072)
        self.transposed = transposed
        self.weight = mx.stop_gradient(mx.contiguous(weight.T).T if self.transposed else weight)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        if x.dtype != mx.bfloat16 or x.size == 0:
            return (x.astype(mx.float32) @ self.weight.astype(mx.float32).T).astype(x.dtype)
        return lora_fold.project(x, self.weight, inference=True, transposed=self.transposed)


def _merged(layer: nn.Module, dtype: mx.Dtype, *, allow_affine8: bool) -> mx.array | None:
    if type(layer) is LoRALinear:
        base, adapters = layer.linear, [layer]
    elif type(layer) is FusedLoRALinear:
        base, adapters = layer.base_linear, layer.loras
    else:
        return None

    # Skipping a whole stack preserves the order and semantics of e.g. LoKr and DoRA.
    dense = frozen_gemm.is_plain_linear(base) and base.weight.dtype == mx.bfloat16
    quantized = allow_affine8 and affine_gemm.supports_projection(base, "packed")
    if not dense and not quantized:
        return None
    if not adapters or any(type(a) is not LoRALinear or a.dropout for a in adapters):
        return None

    n, k = base.weight.shape
    if quantized:
        k *= 4
    if lora_fold.inference_tile(1, k, n) is None:
        return None
    # Decode straight into the accumulator. Requantizing the sum would discard
    # changes smaller than the group step, including many low-rank updates.
    weight = base.weight if dense else dense_weight(base, dtype=mx.float32)
    for i, adapter in enumerate(adapters):
        target = dtype if i + 1 == len(adapters) else mx.float32
        a, b, scale = adapter.lora_A, adapter.lora_B, adapter.effective_scale
        merged = lora_merge.try_merge(weight, a, b, scale, target, saturate=False)
        weight = merged if merged is not None else lora_fold.add_delta(weight.astype(mx.float32), a, b, scale)
    return weight.astype(dtype)


def fold_lora_projections(
    targets: Iterable[tuple[MutableMapping[str, nn.Module], str]], precision: str, *, allow_affine8: bool = False
) -> int:
    """Replace eligible projections in an inference model only, after the entire copy is ready.

    Set allow_affine8 only on a path with memory for expanded weights.
    Unsupported layers stay live. A failed probe or nonfinite copy leaves every supplied slot intact.
    The caller owns the model and must reload before editing adapters, training or exporting.
    """
    if precision not in lora_fold.COPY_DTYPES:
        raise ValueError(f"Unknown LoRA fold precision {precision!r}. Choose fp16 or fp32.")
    if mx.default_device() == mx.gpu:
        ok, reason = lora_fold.probe_forward(precision)
        if not ok:
            raise RuntimeError(f"LoRA fold probe failed: {reason}")

    replacements = []
    checks = []
    for owner, key in targets:
        weight = _merged(owner[key], lora_fold.COPY_DTYPES[precision], allow_affine8=allow_affine8)
        if weight is None:
            continue
        projection = FoldedProjection(weight)
        replacements.append((owner, key, projection))
        checks.append(mx.all(mx.isfinite(projection.weight)))
        if len(checks) % 16 == 0:
            # Bound the number of full precision temporaries, including during a multi-adapter load.
            mx.eval(checks[-16:])
    if not replacements:
        kind = "dense BF16 or affine Q8" if allow_affine8 else "dense BF16"
        raise ValueError(f"No bias-free {kind} projections with plain LoRAs to fold.")
    if not mx.all(mx.stack(checks)).item():
        raise ValueError(f"Nonfinite {precision} LoRA copy. Reload with higher precision or disable folding.")

    for owner, key, projection in replacements:
        owner[key] = projection
    return len(replacements)
