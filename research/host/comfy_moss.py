"""MOSS inference shortcuts for the persistent, single-request MLX worker."""

import hashlib
import inspect
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

TILE = (32, 64, 16, 1, 2, 1)
SHAPES = {
    "q": (3072, 3072), "k": (3072, 3072), "v": (3072, 3072), "o": (3072, 3072),
    "ffn_up_gate": (16384, 3072), "ffn_down": (3072, 8192),
}
KERNEL = "5a7c8f4f323a0886f8a2f86dca1ecbb8d414ddebe4a278df50cc6cd8897d1a0b"
# The newer launcher adds an optional FP32 output. C12 uses its measured BF16 default.
C12_KERNEL = "e834eb61c0d51c226c077d34be4d173d2d4ec3ca3cf662b126a6f8338ac1a500"
HEADERS = "57ac8d1d103001c7ab25c2eb22d4c4a25a36a48aadbbc882bd8e5339a97e5467"


def is_checkpoint(model_path):
    return re.fullmatch(r"moss-c[0-9]+-(raw|ema)", Path(model_path).name) is not None


def c12_kernels(request):
    """Opt in the two local C12 packs only, independent of resolution, CFG or sampler steps."""
    return (
        request["variant"] == "moss-image-base"
        and Path(request["model_path"]).name in {"moss-c12-raw", "moss-c12-ema"}
        and os.getenv("DP_MOSS_C12", "on").strip().lower() not in {"0", "off", "false"}
        and os.getenv("DP_MOSS_FAST", "auto").lower() not in {"0", "off", "false"}
    )


def inference_mode(*, checkpoint=False, c12=False):
    """Independent of weight layout. A persistent worker can switch between renders."""
    if os.getenv("DP_MOSS_FAST", "auto").lower() in {"0", "off", "false"}:
        return "off"
    if checkpoint and not c12:
        # Reuse identical inputs only. Keep all denoising operations at native precision.
        return "cached"
    mode = os.getenv("DP_MOSS_INFERENCE", "rounded" if c12 else "").strip().lower() or "off"
    if mode not in {"off", "cached", "rounded", "qn"}:
        raise ValueError("DP_MOSS_INFERENCE must be off, cached, rounded or qn.")
    return mode


def fast_vae(*, c12=False):
    """Enable only for requests whose recorded decoder can also replay them."""
    if os.getenv("DP_MOSS_FAST", "auto").lower() in {"0", "off", "false"}:
        return False
    mode = os.getenv("DP_MOSS_VAE", "fast" if c12 else "off").strip().lower()
    if mode not in {"off", "fast"}:
        raise ValueError("DP_MOSS_VAE must be off or fast.")
    return mode == "fast"


def inference_options(model, mode, fast_vae=False):
    if mode == "off" and not fast_vae:
        return {}
    parameters = inspect.signature(model.generate_image).parameters
    options = {}
    if mode != "off" and "inference_mode" in parameters:
        options["inference_mode"] = mode
    if fast_vae and "fast_vae" in parameters:
        options["fast_vae"] = True
    return options


def fold_precision(request, *, c12=False):
    """A folded model is a private, inference-only copy of a specific stack."""
    if not request["loras"] or os.getenv("DP_MOSS_FAST", "auto").lower() in {"0", "off", "false"}:
        return None
    mode = os.getenv("DP_MOSS_FOLD", "fp16" if c12 else "off").lower()
    if mode in {"", "off", "0", "false"}:
        return None
    if mode not in {"fp16", "fp32"}:
        raise ValueError("DP_MOSS_FOLD must be off, fp16 or fp32.")
    return mode


def eligible(request):
    if os.getenv("DP_MOSS_FAST", "auto").lower() in {"0", "off", "false"}:
        return False
    recipe = (request["width"], request["height"], request["steps"], request["guidance"])
    if request["loras"]:
        if request["variant"] == "moss-image-base":
            # Accelerate the original bake and preserve its rounding and adapter strengths.
            return recipe in {(1024, 1024, 8, 1.0), (1280, 768, 8, 1.0)}
        return request["variant"] == "moss-image-sft" and recipe == (1024, 1536, 8, 1.0)
    return request["variant"] in {"moss-image-sft", "moss-image-base"} and recipe == (1024, 1024, 50, 3.0)


def _targets(model, nn, mx, lora, fused):
    """Keep the adapter call, rounding and summation order. Only replace its dense base."""
    if model.bits is not None or model.ssd_stream or len(model.transformer.layers) != 42:
        return []
    targets = []
    for layer in model.transformer.layers:
        for name, shape in SHAPES.items():
            owner, key = layer.proj, name
            if type(owner[key]) is fused:
                owner, key = owner[key], "base_linear"
            elif type(owner[key]) is lora:
                owner, key = owner[key], "linear"
            base = owner[key]
            if type(base) is not nn.Linear or "bias" in base or base.weight.dtype != mx.bfloat16 or base.weight.shape != shape:
                return []
            targets.append((owner, key, base.weight))
    return targets


def _kernel_matches(gemm, *, c12=False):
    # Pin the Metal source, kernel builder, launch geometry and installed headers.
    # Other GEMM entry points (training, split-K, probes) do not run on this path.
    try:
        sources = (gemm.BODY, inspect.getsource(gemm._kernel), inspect.getsource(gemm.steel_mm))
        digest = hashlib.sha256("\0".join(sources).encode()).hexdigest()
        return (
            (digest == KERNEL or (c12 and digest == C12_KERNEL))
            and hashlib.sha256(gemm.backward_header().encode()).hexdigest() == HEADERS
        )
    except (AttributeError, OSError, TypeError):
        return False


def prepare(model, mx, *, c12=False):
    """Run once after the original loader has validated all weights and adapter matches."""
    if mx.__version__ != "0.32.5" or mx.device_info()["device_name"] != "Apple M3 Ultra" or mx.default_device() != mx.gpu:
        return False
    from mlx import nn
    from mflux.models.common.kernels import frozen_gemm
    from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    if not _kernel_matches(frozen_gemm, c12=c12):
        return False
    targets = _targets(model, nn, mx, LoRALinear, FusedLoRALinear)
    if not targets:
        return False

    class Projection(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = mx.contiguous(weight.T).T

        def __call__(self, x):
            n, k = self.weight.shape
            if x.dtype != mx.bfloat16 or x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != k:
                raise ValueError("Unexpected MOSS projection input")
            y = frozen_gemm.steel_mm(x.reshape(-1, k), self.weight.T, TILE, False)
            return y.reshape(1, x.shape[1], n)

    # Allocate and materialize first. A failed preparation leaves the original model intact.
    replacements = [Projection(weight) for _, _, weight in targets]
    mx.eval([proj.weight for proj in replacements])
    for (owner, key, _), replacement in zip(targets, replacements):
        owner[key] = replacement
    return True


@contextmanager
def folded_conditioning(transformer, mx):
    """Keep text-side adapters from promoting every folded image block to FP32."""
    original = transformer._conditioning

    def project(text, height, width, dtype):
        rope, projected = original(text, height, width, dtype)
        # Finish the live text stack before rounding once at the image boundary.
        if dtype == mx.bfloat16 and projected.dtype == mx.float32:
            projected = projected.astype(dtype)
        return rope, projected

    transformer._conditioning = project
    try:
        yield
    finally:
        del transformer._conditioning


@contextmanager
def conditioning(transformer):
    """Reuse identical inputs across steps only within this request and resolution."""
    original = getattr(transformer, "_conditioning", None)
    projected = []

    def cached(text, height, width, dtype):
        geometry = (height, width, dtype)
        for previous, key, pair in projected:
            if text is previous and key == geometry:
                return pair
        pair = original(text, height, width, dtype)
        projected.append((text, geometry, pair))
        return pair

    # Older mflux versions compute the positions outside the text projection.
    # Do not reuse their projection across two distinct position tensors.
    def cached_text(text, positions):
        for previous, key, output in projected:
            if text is previous and key is positions:
                return output
        result = embed(text, positions)
        projected.append((text, positions, result))
        return result

    if original is None:
        rope, embed = transformer.rope, transformer.text_embedder
        transformer.rope = lru_cache(maxsize=2)(rope)
        transformer.text_embedder = cached_text
    else:
        transformer._conditioning = cached
    transformer._modulation = lru_cache(maxsize=1)(transformer._modulation)
    try:
        yield
    finally:
        del transformer._modulation
        if original is None:
            transformer.text_embedder = embed
            transformer.rope = rope
        else:
            del transformer._conditioning
