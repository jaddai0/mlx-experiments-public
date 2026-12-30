"""One-pass AdamW over float32 master weights, bit-identical to the unfused torch-order maths.

``adamw_update`` does, per element and in one Metal kernel, what the full fine-tune's optimizer step does as about a
dozen separate MLX elementwise passes over 2.09B parameters, plus the passes after it:

1. the gradient times each scale in order, each product rounded to float32 (the clip coefficient, any other
   multiplier the loop applies to the averaged gradient);
2. ``torch.optim.adam._single_tensor_adam`` with decoupled weight decay (no amsgrad, not capturable)::

       p = p * (1 - lr * wd)                      # only when wd != 0
       m = lerp(m, g, 1 - beta1)                  # torch.lerp: fma(w, g - m, m) for |w| < 0.5, else fma(w - 1, g - m, g)
       v = v * beta2 + ((1 - beta2) * g) * g
       denom = sqrt(v) / sqrt(1 - beta2**step) + eps
       p = p + (-(lr / (1 - beta1**step)) * m) / denom

   with every scalar formed in double precision on the host and rounded to float32 once, and every operation rounded
   to float32 (no contraction into fused multiply-adds beyond torch.lerp's own);
3. each EMA track ``shadow = lerp(shadow, p, weight)`` on the updated master (the EMA and the power-EMA tracks);
4. the model's copy of the weight, the master rounded to the model dtype.

Memory traffic per parameter falls from about 140 bytes (the unfused chain) to the 20 + 4 per track read and 12 + 4
per track + 2 written. ``reference_update`` is the unfused maths in MLX ops (the CPU path, and what the kernel is
checked against bit for bit on the GPU by ``probe()``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import mlx.core as mx
import numpy as np

_THREADS = 256


def lerp_coefficient(weight: float) -> tuple[float, bool]:
    """torch.lerp's coefficient for a python-float weight: (w, True) for |w| < 0.5 (``fma(w, end - start, start)``),
    else (w - 1, False) (``fma(w - 1, end - start, end)``), w and w - 1 in float32."""
    w = np.float32(weight)
    small = bool(abs(w) < np.float32(0.5))
    return float(w if small else np.float32(w - np.float32(1.0))), small


def adam_scalars(*, lr: float, weight_decay: float, beta1: float, beta2: float, eps: float, step: int) -> dict:
    """The step's float32 constants, formed as torch forms them (python doubles, one rounding each)."""
    if step < 1:
        raise ValueError(f"AdamW step counts from 1, got {step}")
    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    m_coef, m_small = lerp_coefficient(1.0 - beta1)
    return {
        "decay": float(np.float32(1.0 - lr * weight_decay)),
        "has_decay": weight_decay != 0.0,
        "m_coef": m_coef,
        "m_small": m_small,
        "beta2": float(np.float32(beta2)),
        "one_minus_beta2": float(np.float32(1.0 - beta2)),
        "bc2_sqrt": float(np.float32(bc2**0.5)),
        "eps": float(np.float32(eps)),
        "neg_step_size": float(np.float32(-(lr / bc1))),
    }


def _f32(x: float) -> mx.array:
    return mx.array(x, dtype=mx.float32)


@lru_cache(maxsize=None)
def _lerp_kernel():
    return mx.fast.metal_kernel(
        name="fused_adamw_reference_lerp",
        input_names=["start", "end", "w"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i >= start_shape[0]) return;
            float a = start[i];
            float b = end[i];
            float d = b - a;
            out[i] = metal::fma(w[0], d, w[1] != 0.0f ? a : b);
        """,
    )


def _lerp_ops(start: mx.array, end: mx.array, weight: float) -> mx.array:
    """torch.lerp with one rounding: on the GPU one metal::fma (the full fine-tune's own torch_lerp kernel), on the CPU
    float64 MLX ops (the product of two float32 is exact there)."""
    coef, small = lerp_coefficient(weight)
    if mx.default_device() == mx.gpu and start.size:
        a, b = start.astype(mx.float32).reshape(-1), end.astype(mx.float32).reshape(-1)
        out = _lerp_kernel()(
            inputs=[a, b, mx.array([coef, 1.0 if small else 0.0], dtype=mx.float32)],
            output_shapes=[a.shape],
            output_dtypes=[mx.float32],
            grid=(a.size, 1, 1),
            threadgroup=(_THREADS, 1, 1),
        )[0]
        return out.reshape(start.shape)
    d = (end - start).astype(mx.float64, stream=mx.cpu)
    base = (start if small else end).astype(mx.float64, stream=mx.cpu)
    out = mx.add(mx.multiply(mx.array(coef, dtype=mx.float64), d, stream=mx.cpu), base, stream=mx.cpu)
    return out.astype(mx.float32, stream=mx.cpu)


def _as_scale(s) -> mx.array:
    return (s if isinstance(s, mx.array) else _f32(float(s))).astype(mx.float32).reshape(())


def reference_update(
    p: mx.array,
    g: mx.array,
    m: mx.array,
    v: mx.array,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    step: int,
    weight_decay: float = 0.0,
    grad_scales: Sequence = (),
    tracks: Sequence[tuple[mx.array, float]] = (),
    model_dtype=None,
    lerp=_lerp_ops,
):
    """The unfused maths, operation by operation (the module docstring's order). ``lerp(start, end, weight)`` is the
    caller's torch.lerp (the CPU float64 form by default)."""
    k = adam_scalars(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps, step=step)
    g = g.astype(mx.float32)
    for s in grad_scales:
        g = g * _as_scale(s)
    if k["has_decay"]:
        p = p * _f32(k["decay"])
    m = lerp(m, g, 1.0 - beta1)
    v = v * _f32(k["beta2"]) + (_f32(k["one_minus_beta2"]) * g) * g
    denom = mx.sqrt(v) / _f32(k["bc2_sqrt"]) + _f32(k["eps"])
    p = p + (_f32(k["neg_step_size"]) * m) / denom
    new_tracks = [lerp(shadow, p, w) for shadow, w in tracks]
    return p, m, v, new_tracks, (None if model_dtype is None else p.astype(model_dtype))


# mx.fast.metal_kernel compiles with fast math: there a plain ``metal::sqrt`` and ``/`` are approximate, while MLX's own
# sqrt and divide kernels are correctly rounded. "precise" uses metal::precise::sqrt / divide and matches the unfused
# ops bit for bit on the measured M3 Ultra; "fast" (the plain forms) differed on 0.3% of the master weights in every
# probe case (sweep/fused_adamw_probe.json, docs/agent-reports/2026-12-09-mac-speed-3.md). Products and sums stay
# uncontracted under the clang pragma (the probe also tried writing them as explicit roundings: no difference).
VARIANTS = ("precise", "fast")
VARIANT = "precise"
# Whether ``FullFTAdamW`` (anima/training/fullft.py) runs its update through ``adamw_update``: set by the trainer from
# ``probe()`` (bit-identical to the unfused update, or the unfused update runs).
ENABLED = False


@lru_cache(maxsize=None)
def _kernel(n_scales: int, has_decay: bool, m_small: bool, track_small: tuple[bool, ...], has_model: bool, variant: str):
    if variant not in VARIANTS:
        raise ValueError(f"fused AdamW: unknown kernel variant {variant!r}")
    precise = variant == "precise"
    sqrt = "metal::precise::sqrt" if precise else "metal::sqrt"
    div = (lambda a, b: f"metal::precise::divide({a}, {b})") if precise else (lambda a, b: f"{a} / {b}")
    lines = [
        "const uint i = thread_position_in_grid.x;",
        "if (i >= uint(n[0])) return;",
        "float pp = p[i];",
        "float gg = static_cast<float>(g[i]);",
    ]
    lines += [f"gg = gg * scales[{j}];" for j in range(n_scales)]
    if has_decay:
        lines.append("pp = pp * c[0];")
    lines += [
        "float mm = m[i];",
        "float dm = gg - mm;",
        f"mm = metal::fma(c[1], dm, {'mm' if m_small else 'gg'});",
        "float vv = v[i];",
        "float t1 = vv * c[2];",
        "float t2 = c[3] * gg;",
        "float t3 = t2 * gg;",
        "vv = t1 + t3;",
        f"float sq = {sqrt}(vv);",
        f"float q = {div('sq', 'c[4]')};",
        "float den = q + c[5];",
        "float u = c[6] * mm;",
        f"float r = {div('u', 'den')};",
        "pp = pp + r;",
        "p_out[i] = pp;",
        "m_out[i] = mm;",
        "v_out[i] = vv;",
    ]
    for j, small in enumerate(track_small):
        lines += [
            f"float a{j} = s{j}[i];",
            f"float d{j} = pp - a{j};",
            f"s{j}_out[i] = metal::fma(c[{7 + j}], d{j}, {f'a{j}' if small else 'pp'});",
        ]
    if has_model:
        lines.append("w_out[i] = static_cast<W>(pp);")
    inputs = (
        ["p", "g", "m", "v", "c", "n"] + (["scales"] if n_scales else []) + [f"s{j}" for j in range(len(track_small))]
    )
    outputs = (
        ["p_out", "m_out", "v_out"] + [f"s{j}_out" for j in range(len(track_small))] + (["w_out"] if has_model else [])
    )
    tag = f"{n_scales}_{int(has_decay)}_{int(m_small)}_{''.join(str(int(s)) for s in track_small)}_{int(has_model)}"
    return mx.fast.metal_kernel(
        name=f"fused_adamw_{variant}_{tag}",
        input_names=inputs,
        output_names=outputs,
        # every product and sum rounds on its own, as the unfused MLX ops do; fma only where torch.lerp has one
        header="#pragma clang fp contract(off)\n",
        source="\n".join(lines),
        ensure_row_contiguous=True,
    )


def adamw_update(
    p: mx.array,
    g: mx.array,
    m: mx.array,
    v: mx.array,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    step: int,
    weight_decay: float = 0.0,
    grad_scales: Sequence = (),
    tracks: Sequence[tuple[mx.array, float]] = (),
    model_dtype=None,
    backend: str | None = None,
    variant: str | None = None,
):
    """One AdamW step of a float32 master ``p`` (module docstring), bit-identical to ``reference_update``.

    ``g`` is the averaged gradient (any float dtype; upcast exactly), ``grad_scales`` python floats or float32 scalar
    arrays multiplied into it in order, ``m``/``v`` the float32 moments (zeros at step 1), ``tracks`` (shadow, weight)
    pairs lerped toward the updated master, ``model_dtype`` the dtype of the model's copy (None: no copy).
    Returns ``(p, m, v, [shadow, ...], model_weight | None)``, lazy."""
    backend = backend or ("metal" if mx.default_device() == mx.gpu and mx.metal.is_available() else "ops")
    if backend != "metal" or p.size == 0:
        return reference_update(
            p,
            g,
            m,
            v,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            step=step,
            weight_decay=weight_decay,
            grad_scales=grad_scales,
            tracks=tracks,
            model_dtype=model_dtype,
        )
    for name, a in (("p", p), ("m", m), ("v", v)):
        if a.dtype != mx.float32:
            raise ValueError(f"fused AdamW: {name} must be float32, got {a.dtype}")
    shape = p.shape
    for name, a in (("g", g), ("m", m), ("v", v)):
        if a.shape != shape:
            raise ValueError(f"fused AdamW: {name} shape {a.shape} != master shape {shape}")
    k = adam_scalars(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps, step=step)
    coefs = [lerp_coefficient(w) for _, w in tracks]
    consts = [k["decay"], k["m_coef"], k["beta2"], k["one_minus_beta2"], k["bc2_sqrt"], k["eps"], k["neg_step_size"]]
    consts += [c for c, _ in coefs]
    size = p.size
    inputs = [
        p.reshape(-1),
        g.reshape(-1),
        m.reshape(-1),
        v.reshape(-1),
        mx.array(consts, dtype=mx.float32),
        mx.array([size], dtype=mx.uint32),
    ]
    if grad_scales:
        inputs.append(mx.stack([_as_scale(s) for s in grad_scales]))
    for shadow, _ in tracks:
        if shadow.dtype != mx.float32 or shadow.shape != shape:
            raise ValueError(f"fused AdamW: an EMA track must be float32 of shape {shape}")
        inputs.append(shadow.reshape(-1))
    n_out = 3 + len(tracks) + (model_dtype is not None)
    kernel = _kernel(
        len(grad_scales), k["has_decay"], k["m_small"], tuple(s for _, s in coefs), model_dtype is not None,
        variant or VARIANT,
    )
    outs = kernel(
        inputs=inputs,
        template=[("W", model_dtype)] if model_dtype is not None else None,
        output_shapes=[(size,)] * n_out,
        output_dtypes=[mx.float32] * (3 + len(tracks)) + ([model_dtype] if model_dtype is not None else []),
        grid=(size, 1, 1),
        threadgroup=(_THREADS, 1, 1),
    )
    outs = [o.reshape(shape) for o in outs]
    p2, m2, v2 = outs[:3]
    new_tracks = outs[3 : 3 + len(tracks)]
    return p2, m2, v2, new_tracks, (outs[-1] if model_dtype is not None else None)


def probe(seed: int = 0, variants: Sequence[str] | None = None) -> dict:
    """On the GPU: ``adamw_update`` against ``reference_update`` (the unfused MLX ops, on the GPU) bit for bit over
    several configurations and value ranges (zeros, tiny, huge, both lerp branches, first and late steps, bf16 and fp32
    gradients, with and without decay, scales, tracks and the model copy). ``{"ok": bool, "cases": [...]}`` for
    ``VARIANT``; with ``variants``, also ``{"variants": {name: {"ok", "mismatches"}}}`` for each (a variant that does not
    compile reports its error)."""
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return {"ok": False, "reason": "no Metal GPU"}
    key = mx.random.key(seed)
    k1, k2, k3, k4, k5 = mx.random.split(key, 5)
    n = 1 << 18
    p = mx.random.normal((n,), key=k1) * 0.02
    p = mx.where(mx.arange(n) % 89 == 0, -0.0, p)
    g = mx.random.normal((n,), key=k2) * mx.exp(mx.random.uniform(-20.0, 4.0, (n,), key=k3))
    g = mx.where(mx.arange(n) % 97 == 0, 0.0, mx.where(mx.arange(n) % 101 == 0, -0.0, g))
    m = mx.random.normal((n,), key=k4) * 1e-3
    v = mx.abs(mx.random.normal((n,), key=k5)) * 1e-6
    shadow = p + 1e-4
    mx.eval(p, g, m, v, shadow)
    cases = [
        dict(step=1, beta1=0.9, beta2=0.99, wd=0.0, scales=(), tracks=(0.999,), model="bfloat16", zero_state=True),
        dict(step=7, beta1=0.9, beta2=0.99, wd=0.0, scales=(0.25, "coef"), tracks=(0.001, 0.0123, 0.4), model="bfloat16"),
        dict(step=4000, beta1=0.4, beta2=0.999, wd=0.01, scales=("coef",), tracks=(0.6, 1.0), model="float16"),
        dict(step=2, beta1=0.9, beta2=0.99, wd=0.1, scales=(), tracks=(), model=None, bf16_grad=True),
        dict(step=3, beta1=0.9, beta2=0.99, wd=0.0, scales=("coef",), tracks=(0.001, 0.05, 0.1), model="bfloat16"),
    ]
    coef = mx.minimum(_f32(1.0) / (mx.sqrt((g * g).sum()) + _f32(1e-6)), _f32(1.0))
    flat = lambda r: [r[0], r[1], r[2], *r[3]] + ([r[4]] if r[4] is not None else [])  # noqa: E731
    refs = []
    for case in cases:
        mm, vv = (mx.zeros_like(m), mx.zeros_like(v)) if case.get("zero_state") else (m, v)
        kw = dict(
            lr=1.13e-5,
            beta1=case["beta1"],
            beta2=case["beta2"],
            eps=1e-8,
            step=case["step"],
            weight_decay=case["wd"],
            grad_scales=[coef if s == "coef" else s for s in case["scales"]],
            tracks=[(shadow, w) for w in case["tracks"]],
            model_dtype=None if case["model"] is None else getattr(mx, case["model"]),
        )
        gg = g.astype(mx.bfloat16) if case.get("bf16_grad") else g
        ref = flat(reference_update(p, gg, mm, vv, **kw))
        mx.eval(ref)
        refs.append((case, (p, gg, mm, vv), kw, ref))

    def run(variant: str) -> dict:
        results, ok = [], True
        for case, args, kw, ref in refs:
            got = flat(adamw_update(*args, backend="metal", variant=variant, **kw))
            mism = [int((a != b).sum().item()) - int((mx.isnan(a) & mx.isnan(b)).sum().item()) for a, b in zip(got, ref)]
            results.append({"case": case, "mismatches": mism})
            ok = ok and not any(mism)
        return {"ok": ok, "cases": results}

    out = run(VARIANT)
    out["variant"] = VARIANT
    if variants:
        out["variants"] = {}
        for name in variants:
            try:
                r = run(name)
                out["variants"][name] = {"ok": r["ok"], "mismatches": [c["mismatches"] for c in r["cases"]]}
            except Exception as exc:  # noqa: BLE001 - a kernel that does not compile, for instance
                out["variants"][name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return out
