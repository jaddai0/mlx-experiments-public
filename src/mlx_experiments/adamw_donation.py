"""Optional MLX 0.32.5 Metal AdamW for single-owner eager optimizer steps.

The C++ primitive only reuses storage whose last reader is the update.
Unsupported recipes take the regular fused path. Never retry after dispatch.
"""

from __future__ import annotations

import os
from functools import lru_cache, partial
from importlib import import_module
from importlib.metadata import version
from itertools import product
from math import isfinite

import mlx.core as mx

from . import fused_adamw


def requested() -> bool:
    return os.environ.get("MFLUX_ADAMW_DONATE") == "1"


@lru_cache(maxsize=32)
def _coefficients(lr, weight_decay, beta1, beta2, eps, step, ema_weight):
    k = fused_adamw.adam_scalars(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps, step=step)
    coef, small = fused_adamw.lerp_coefficient(ema_weight)
    scalars = (
        k["decay"],
        k["m_coef"],
        k["beta2"],
        k["one_minus_beta2"],
        k["bc2_sqrt"],
        k["eps"],
        k["neg_step_size"],
        coef,
    )
    return scalars, small


def _apply(extension, p, g, m, v, *, lr, beta1, beta2, eps, step, weight_decay, grad_scales, tracks, model_dtype):
    ((ema, weight),) = tracks
    (scale,) = grad_scales
    scalars, small = _coefficients(lr, weight_decay, beta1, beta2, eps, step, weight)
    new, moment, variance, shadow, copy = extension.update(
        [p, m, v, ema, g.astype(mx.float32), scale], scalars, small, model_dtype == mx.bfloat16
    )
    return new, moment, variance, [shadow], copy


def _check(extension):
    # The live-input and last-reader cases can use different Metal functions.
    # Check both for each model format and each side of the EMA lerp.
    inputs = mx.arange(1, 268, dtype=mx.float32) / 257.0
    for dtype, weight in product((mx.bfloat16, mx.float32), (0.2, 0.8)):
        kw = dict(
            lr=1.13e-5,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            step=3,
            weight_decay=0.01,
            grad_scales=(mx.array(0.73, dtype=mx.float32),),
            model_dtype=dtype,
        )

        def run(update, keep):
            p, g, m, v, e = inputs - 0.5, inputs * -0.77, inputs * 0.025, inputs * 0.05, inputs + 0.125
            mx.eval(p, g, m, v, e)
            mx.synchronize()
            a, b, c, (shadow,), copy = update(p, g, m, v, tracks=[(e, weight)], **kw)
            return [a, b, c, shadow, copy], ([p, m, v, e] if keep else [])

        expected, initial = run(fused_adamw.adamw_update, True)
        mx.eval(expected)
        for keep in (False, True):
            before = extension.stats()[2]
            result, live = run(lambda *a, **k: _apply(extension, *a, **k), keep)
            mx.eval(result)
            mx.synchronize()
            reused = extension.stats()[2] - before
            if reused != (0 if keep else 4 * inputs.nbytes):
                raise RuntimeError("Unexpected Metal AdamW probe buffer ownership")
            pairs = zip(result + live, expected + (initial if keep else []), strict=True)
            if not all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in pairs):
                raise RuntimeError("Metal AdamW donation probe disagrees with precise update")


@lru_cache(maxsize=1)
def _backend():
    try:
        if version("mlx") != "0.32.5":
            return None, "requires MLX 0.32.5"
        module = import_module("_mflux_adamw")
        _check(module)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return module, None


def backend():
    if not requested():
        return None, None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None, "the default device must be a Metal GPU"
    if mx.device_info().get("device_name") != "Apple M3 Ultra":
        return None, "qualified on Apple M3 Ultra only"
    return _backend()


def select(optimizer, gradients, scales, tracks):
    """Choose once, before stepping. Pass all other configurations through unchanged."""
    standard = fused_adamw.adamw_update
    if not requested() or optimizer.decay_to_base is not None or len(scales) != 1 or len(tracks) != 1:
        return standard
    if fused_adamw.VARIANT != "precise" or not fused_adamw.lerp_coefficient(1.0 - optimizer.betas[0])[1]:
        return standard
    (scale,) = scales
    if not isinstance(scale, mx.array) or scale.size != 1 or scale.dtype != mx.float32:
        return standard
    ((ema, weight),) = tracks
    if (
        not isinstance(weight, (int, float))
        or not isfinite(weight)
        or any(
            optimizer.model_dtypes[n] not in (mx.bfloat16, mx.float32)
            or optimizer.masters[n].dtype != mx.float32
            or not 0 < optimizer.masters[n].size <= 0xFFFFFFFF
            or gradients[n].shape != optimizer.masters[n].shape
            or gradients[n].dtype not in (mx.bfloat16, mx.float32)
            or (n in optimizer.m) != (n in optimizer.v)
            or any(
                n in state and (state[n].dtype != mx.float32 or state[n].shape != optimizer.masters[n].shape)
                for state in (optimizer.m, optimizer.v)
            )
            or n not in ema
            or ema[n].shape != optimizer.masters[n].shape
            or ema[n].dtype != mx.float32
            for n in optimizer.names
        )
    ):
        return standard
    extension, _ = backend()
    if extension is None:
        return standard
    return partial(_apply, extension)
