"""Round-4 build 1 (LoRA fold): the adapter folded into a copy of each frozen weight.

Today an adapted layer runs, around the frozen forward and input-gradient GEMMs, six thin LoRA GEMMs: the down
projection, the up projection added into the output, the down projection's input gradient added into the frozen one,
the up projection's input gradient, and the A and B gradients. With ``Wm = W + s * (A @ B).T`` (mflux stores
``lora_A`` as (in, r) and ``lora_B`` as (r, out)) the forward is one GEMM ``x @ Wm.T`` and the input gradient one GEMM
``dy @ Wm``; the A and B gradients keep today's formulas, values and kernels.

* ``merged_weight(w, a, b, scale)`` builds the copy from the frozen weight and the fp32 master adapters, always from
  ``W`` (never onto a previous copy), under ``mx.stop_gradient``: autograd never differentiates through the merge
  (that would form the full weight gradient, a GEMM as large as the frozen one).
* ``folded(x, wm, a, b, scale)``: forward, the tile on ``(x, wm)``; VJP ``dys = scale * dy``, ``h = x @ a`` (here, in
  the backward: the forward no longer needs it), ``dh = dys @ b.T``, ``dA = weight_grad(x, dh)``,
  ``dB = weight_grad(h, dys)``, ``dx`` the input-gradient tile on ``(dy, wm)``; no gradient for ``wm``. The casts and
  the ``weight_grad`` backend are those of ``weight_grad.base_and_down`` + ``waddmm`` (LoRALinear's fused path), so
  ``dA`` and ``dB`` are today's for the same ``dy``. ``folded_group`` is the same over several adapters that read one
  input (the stacked q/k/v of ``shared_input.project_shared_input``), with today's concatenated down projection.
* The kernel is ``frozen_gemm.BODY`` with the weight operand given its own element type ``TW`` (two substitutions on
  the string, each asserted to match once), so the production body, ragged-row path included, stays the single
  source. With the same values in the copy it reproduces the frozen tile bit for bit (the MMA fragments are fp32
  either way).

The fold adds the adapter before the output's one rounding instead of after it, so it is closer to fp32 than today's
path (diagnostics/mac-round4-20261211/fold/REPORT.md).

``ENABLED`` is the trainers' switch, set from ``probe()`` by ``apply_fused_kernels``: in the default part list since
2026-12-11 (Anima ``ANIMA_FUSED_KERNEL_PARTS``, MOSS ``MOSS_LORA_FOLD``), so on wherever the fused kernels are and the
probe passes; off, nothing here runs. Off Metal (tests) ``folded`` computes the same maths with MLX
ops: an fp32 product rounded once. Plan: diagnostics/mac-gemm-limits-20261210/fable/ROUND4_PLAN.md section 3.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from . import frozen_gemm, lora_merge
from .attention import backward_header
from .weight_grad import weight_grad

ENABLED = False

# The copy's element type (fold/REPORT.md). float32: passes every T1 check (a zero adapter gives the frozen tile bit for
# bit, the whole adapter contribution reaches the output at every size) and runs 3-9% under the bf16 tile. float16: the
# bf16 tile's rate (forward) or 1-4% under it (input gradient), error 1-4% above the fp32 copy's and well under today's
# path, more of a small adapter reaches the output than today (4.5% at 1e-5 of the weight, 43% at 1e-4; today 0.6% and
# 6%), but a zero adapter is not the frozen tile bit for bit (bf16 weights under fp16's normal range lose bits).
# Stage A at Anima LoRA batch 4 (fold/raw/stageA_anima_b4*.json): fp32 about 0%, fp16 about 2.9% per image-step, so
# the copy is float16; MFLUX_LORA_FOLD_COPY=fp32 keeps the fp32 copy selectable at import.
COPY_DTYPES = {"fp32": mx.float32, "fp16": mx.float16}
COPY_ENV = "MFLUX_LORA_FOLD_COPY"


def copy_dtype(environ=None) -> mx.Dtype:
    """The merged copy's dtype: float16 unless ``MFLUX_LORA_FOLD_COPY=fp32`` (unset or empty: float16)."""
    return COPY_DTYPES[(os.environ if environ is None else environ).get(COPY_ENV) or "fp16"]


COPY_DTYPE = copy_dtype()
FP16_MAX = 65504.0

# Tile for the copy keyed by the production tile ``frozen_gemm.choose`` gives the same GEMM; a key that is absent keeps
# the production tile. From the sweep with an fp32 weight operand at the batch-4 shapes (diagnostics/
# mac-gemm-limits-20261210/fable/raw/probe_run3.json, eight tiles per layout): the forward is fastest on the production
# 64 x 64 tile (3.8-5.6% under the bf16 weight); the input gradient gains 1.2-2.0% on Anima's three shapes and 5.1% on
# MOSS's from a 64 x 32 tile with 2 x 1 simdgroups over the production 32 x 64 one (then 5.7-6.7% under bf16 on Anima).
COPY_TILES: dict[tuple, tuple] = {frozen_gemm.NN_TUNED: (64, 32, 16, 2, 1, 1)}

_LOADER_B = "    using loader_b_t = typename gemm_kernel::loader_b_t;\n"
_LOADER_B_TW = (
    "    constexpr short padb = gemm_kernel::tgp_padding_b;\n"
    "    using loader_b_t = BlockLoader<TW, TB ? BN : BK, TB ? BK : BN, TB ? BK + padb : BN + padb, TB, WM * WN * 32>;\n"
)
_STAGE_B = "    threadgroup T Bs[gemm_kernel::tgp_mem_size_b];\n"
_STAGE_B_TW = "    threadgroup TW Bs[gemm_kernel::tgp_mem_size_b];\n"


def _tw_body(body: str) -> str:
    for old in (_LOADER_B, _STAGE_B):
        if body.count(old) != 1:
            raise RuntimeError(f"lora_fold: frozen_gemm.BODY changed; expected exactly one {old.strip()!r}")
    return body.replace(_LOADER_B, _LOADER_B_TW).replace(_STAGE_B, _STAGE_B_TW)


BODY = _tw_body(frozen_gemm.BODY)


@lru_cache(maxsize=None)
def _kernel():
    return mx.fast.metal_kernel(
        name="lora_fold_steel",
        input_names=["a", "b", "dims"],
        output_names=["out"],
        source=BODY,
        header=backward_header(),
        ensure_row_contiguous=True,
    )


def tw_mm(a2: mx.array, w: mx.array, tile, tb: bool) -> mx.array:
    """a2 (M, K) in bf16/fp16/fp32 @ (w.T if tb else w), w (N, K) if tb else (K, N) stored in its own dtype; fp32
    accumulation, one rounding to ``a2.dtype``. Any M; N % BN == 0 and K % BK == 0."""
    bm, bn, bk, wm, wn, swz = tile
    M, K = a2.shape
    N = w.shape[0] if tb else w.shape[1]
    tm, tn = (M + bm - 1) // bm, N // bn
    gx, gy = tn << swz, (tm + (1 << swz) - 1) >> swz
    return _kernel()(
        inputs=[a2, w, mx.array([M, N, K], dtype=mx.int32)],
        template=[
            ("T", a2.dtype),
            ("TW", w.dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("TB", tb),
            ("SWZ", swz),
        ],
        grid=(gx * 32, gy * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(M, N)],
        output_dtypes=[a2.dtype],
    )[0]


_WIDE_REDUCTIONS = {
    ("nn", 16384, 3072),  # MOSS gate input gradient
    ("nt", 8192, 3072),  # MOSS down projection
    ("nn", 8192, 2048),  # Anima up input gradient
    ("nt", 8192, 2048),  # Anima down projection
}


def tile_for(op: str, M: int, K: int, N: int):
    """The copy's tile for ``op`` ("nt": x @ Wm.T, "nn": dy @ Wm) with M rows, reduction K and N columns, or None
    where MLX keeps its matmul. Wide feed-forward folds are opt-in."""
    tile = frozen_gemm.choose(op, M, K, N)
    if tile is None:
        # Anima and MOSS feed-forward projections at large row counts. MLX's
        # long reduction is fast alone, but retaining the folded weight can
        # avoid both the low-rank projections and a weight cast each micro-step.
        if (
            M >= 3072
            and COPY_DTYPE == mx.float16
            and (op, K, N) in _WIDE_REDUCTIONS
            and os.getenv("MFLUX_LORA_FOLD_WIDE") == "1"
        ):
            return inference_tile(M, K, N, transposed=op == "nn")
        return None
    tile = COPY_TILES.get(tile, tile)
    return tile if N % tile[1] == 0 and K % tile[2] == 0 else None


def _metal() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def fits(M: int, d_in: int, d_out: int, dtype) -> bool:
    """Whether a layer d_in -> d_out at M rows of ``dtype`` activations takes the fold: a Metal GPU, 16-bit
    activations and a copy tile for both the forward and the input gradient."""
    if M <= 0 or dtype not in (mx.bfloat16, mx.float16) or not _metal():
        return False
    return tile_for("nt", M, d_in, d_out) is not None and tile_for("nn", M, d_out, d_in) is not None


def inference_tile(rows: int, inputs: int, outputs: int, *, transposed: bool = False):
    # choose() compares against same-precision MLX matmul. With a mixed weight, falling
    # back would instead upcast the full matrix on each call (e.g. 8192 -> 3072 at 4K rows).
    tile = frozen_gemm.NN_TUNED if transposed else frozen_gemm.TUNED
    if rows > 0 and inputs > 0 and outputs > 0 and outputs % tile[1] == 0 and inputs % tile[2] == 0:
        return tile
    return None


def project(x: mx.array, wm: mx.array, *, inference: bool = False, transposed: bool = False) -> mx.array:
    """Forward projection shared by training and inference for nonempty 16-bit activations."""
    K, N = x.shape[-1], wm.shape[0]
    M = x.size // K
    tile = None
    if _metal():
        tile = inference_tile(M, K, N, transposed=transposed) if inference else tile_for("nt", M, K, N)
    if tile is None:  # off Metal: the same maths, an fp32 product rounded once
        return (x.astype(mx.float32) @ wm.astype(mx.float32).T).astype(x.dtype)
    if transposed:
        return tw_mm(x.reshape(M, K), wm.T, tile, False).reshape(*x.shape[:-1], N)
    return tw_mm(x.reshape(M, K), wm, tile, True).reshape(*x.shape[:-1], N)


def _nn(dy: mx.array, wm: mx.array) -> mx.array:
    n_red, k_out = wm.shape
    M = dy.size // n_red
    tile = tile_for("nn", M, n_red, k_out) if _metal() else None
    if tile is None:
        return (dy.astype(mx.float32) @ wm.astype(mx.float32)).astype(dy.dtype)
    return tw_mm(dy.reshape(M, n_red), wm, tile, False).reshape(*dy.shape[:-1], k_out)


def add_delta(w32: mx.array, a: mx.array, b: mx.array, scale: float) -> mx.array:
    """Accumulate one scaled adapter into a float32 weight, without rounding between adapters."""
    if float(scale) == 0.0:
        # MLX 0.32's GPU addmm with alpha=0.0 returns wrong values (fold/REPORT.md).
        return w32
    return mx.addmm(w32, b.astype(mx.float32).T, a.astype(mx.float32).T, alpha=float(scale), beta=1.0)


def merged_weight(w: mx.array, a: mx.array, b: mx.array, scale: float) -> mx.array:
    """``W + scale * (a @ b).T`` as ``COPY_DTYPE`` from the frozen weight ``w`` (out, in) and the master adapters
    ``a`` (in, r) and ``b`` (r, out), summed in fp32; no gradient flows through it."""
    merged = lora_merge.try_merge(w, a, b, scale, COPY_DTYPE, saturate=True)
    if merged is not None:
        return mx.stop_gradient(merged)
    wm = add_delta(w.astype(mx.float32), a, b, scale)
    return mx.stop_gradient(wm if COPY_DTYPE == mx.float32 else _to_copy(wm))


def _to_copy(wm32: mx.array) -> mx.array:
    if COPY_DTYPE == mx.float16:  # saturate instead of inf past fp16's range (no real weight is near it)
        wm32 = mx.clip(wm32, -FP16_MAX, FP16_MAX)
    return wm32.astype(COPY_DTYPE)


def _cotangent(c):
    return c[0] if isinstance(c, (list, tuple)) else c


@lru_cache(maxsize=None)
def _folded_fn(scale: float, backend: str):
    @mx.custom_function
    def folded_fn(x, wm, a, b):
        return project(x, wm)

    @folded_fn.vjp
    def folded_vjp(primals, cotangent, output):
        x, wm, a, b = primals
        dy = _cotangent(cotangent)
        # today's values: waddmm's dys = alpha * dy (exact skip at 1.0) and its dx, base_and_down's down projection
        dys = dy if scale == 1.0 else scale * dy
        h = x @ a.astype(x.dtype)
        dh = dys.astype(x.dtype) @ b.astype(x.dtype).T
        dx = _nn(dy.astype(x.dtype), wm)
        return dx, mx.zeros_like(wm), weight_grad(x, dh, a.dtype, backend), weight_grad(h, dys, b.dtype, backend)

    return folded_fn


def folded(x: mx.array, wm: mx.array, a: mx.array, b: mx.array, scale: float, backend: str = "metal") -> mx.array:
    """``x @ wm.T`` with ``wm = merged_weight(W, a, b, scale)``, gradients for ``x``, ``a`` and ``b`` (module
    docstring). ``backend`` is the ``weight_grad`` backend today's LoRALinear path would use ("metal" or "ops")."""
    return _folded_fn(float(scale), backend)(x, wm, a, b)


def _split_points(sizes) -> list[int]:
    points, total = [], 0
    for size in sizes[:-1]:
        total += size
        points.append(total)
    return points


@lru_cache(maxsize=None)
def _folded_group_fn(scales: tuple[float, ...], outs: tuple[int, ...], ranks: tuple[int, ...], backend: str):
    @mx.custom_function
    def folded_group_fn(x, wm, a_cat, *bs):
        return project(x, wm)

    @folded_group_fn.vjp
    def folded_group_vjp(primals, cotangent, output):
        x, wm, a_cat, *bs = primals
        dy = _cotangent(cotangent)
        # as project_shared_input today: one down projection over the concatenated A split per adapter, each
        # adapter's waddmm backward, and the concatenated A's gradient from the concatenated dh
        hs = mx.split(x @ a_cat.astype(x.dtype), _split_points(ranks), axis=-1)
        dhs, dbs = [], []
        for s, b, h, d in zip(scales, bs, hs, mx.split(dy, _split_points(outs), axis=-1), strict=True):
            dys = d if s == 1.0 else s * d
            dhs.append(dys.astype(x.dtype) @ b.astype(x.dtype).T)
            dbs.append(weight_grad(h, dys, b.dtype, backend))
        dx = _nn(dy.astype(x.dtype), wm)
        da = weight_grad(x, mx.concatenate(dhs, axis=-1), a_cat.dtype, backend)
        return (dx, mx.zeros_like(wm), da, *dbs)

    return folded_group_fn


def folded_group(x: mx.array, wm: mx.array, a_cat: mx.array, bs, scales, backend: str = "metal") -> mx.array:
    """``x @ wm.T`` where ``wm`` stacks the copies of several adapted layers that read ``x`` (output columns in that
    order), ``a_cat`` concatenates their down projections on the rank axis and ``bs`` are their up projections."""
    outs = tuple(int(b.shape[1]) for b in bs)
    ranks = tuple(int(b.shape[0]) for b in bs)
    return _folded_group_fn(tuple(float(s) for s in scales), outs, ranks, backend)(x, wm, a_cat, *bs)


_PROBE_RESULT: tuple[bool, str | None] | None = None


@lru_cache(maxsize=2)
def _probe_forward(precision: str) -> None:
    # TW changes the compiled Metal kernel. Training may have probed a different TW.
    keys = mx.random.split(mx.random.key(20261224), 4)
    for m, k, n in ((128, 256, 192), (203, 128, 256), (13, 512, 320)):
        x = mx.random.normal((m, k), key=keys[0]).astype(mx.bfloat16)
        w = mx.random.normal((n, k), key=keys[1]) * k**-0.5
        a = mx.random.normal((k, 8), key=keys[2]) * k**-0.5
        b = mx.random.normal((8, n), key=keys[3]) * 0.01
        wm = add_delta(w, a, b, -0.5).astype(COPY_DTYPES[precision])
        want = x.astype(mx.float32) @ (w - 0.5 * (b.T @ a.T)).T
        for transposed in ((False, True) if precision == "fp16" else (False,)):
            got = project(x, wm, inference=True, transposed=transposed).astype(mx.float32)
            error = float(mx.max(mx.abs(got - want))) / (float(mx.max(mx.abs(want))) + 1e-6)
            if not error <= 1e-2:
                raise RuntimeError(f"{precision} fold {m}x{k}x{n} differs from float32 (rel {error:.3g})")


def probe_forward(precision: str) -> tuple[bool, str | None]:
    """Test just the requested inference specialization, independently of the training switch."""
    if not _metal():
        return False, "the default device is not a Metal GPU"
    try:
        _probe_forward(precision)  # Only successful probes get cached. Retry a transient failure on the next load.
    except Exception as exc:  # noqa: BLE001 - the live projection slots are still untouched
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def probe() -> tuple[bool, str | None]:
    """The copy kernel on the GPU against float32 for the forward and the input gradient, aligned and ragged row
    counts, on every tile the fold uses, plus "a zero adapter gives the frozen tile's output bit for bit":
    ``(True, None)`` or ``(False, reason)``. Cached per process once tried on the GPU."""
    global _PROBE_RESULT
    if not _metal():
        return (False, "the default device is not a Metal GPU")  # not cached: tests switch devices
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    try:
        keys = mx.random.split(mx.random.key(20261214), 5)
        nt_tiles = {COPY_TILES.get(frozen_gemm.TUNED, frozen_gemm.TUNED)}
        nn_tiles = {COPY_TILES.get(t, t) for t in (frozen_gemm.NN_TUNED, frozen_gemm.SMALL_NN_TUNED)}
        for M, K, N in ((128, 256, 192), (203, 128, 256), (130, 512, 320), (1100, 256, 1024)):
            x = mx.random.normal((M, K), key=keys[0]).astype(mx.bfloat16)
            w = (mx.random.normal((N, K), key=keys[1]) * K**-0.5).astype(mx.bfloat16)
            dy = mx.random.normal((M, N), key=keys[2]).astype(mx.bfloat16)
            a = mx.random.normal((K, 16), key=keys[3]) * K**-0.5
            b = mx.random.normal((16, N), key=keys[4]) * 1e-2
            for scale in (0.0, 0.5):
                wm = merged_weight(w, a, b, scale)
                w32 = wm.astype(mx.float32)
                want = w.astype(mx.float32) + scale * (b.T @ a.T)
                err = float(mx.max(mx.abs(w32 - want))) / (float(mx.max(mx.abs(want))) + 1e-6)
                if not err <= (1e-5 if COPY_DTYPE == mx.float32 else 1e-2):
                    _PROBE_RESULT = (
                        False,
                        f"fold merged weight at scale {scale} differs from W + s*(AB)^T (rel {err:.3g})",
                    )
                    return _PROBE_RESULT
                checks = [
                    (f"forward {t}", tw_mm(x, wm, t, True), x.astype(mx.float32) @ w32.T)
                    for t in nt_tiles
                    if N % t[1] == 0 and K % t[2] == 0
                ]
                checks += [
                    (f"input gradient {t}", tw_mm(dy, wm, t, False), dy.astype(mx.float32) @ w32)
                    for t in nn_tiles
                    if K % t[1] == 0 and N % t[2] == 0
                ]
                for name, got, ref in checks:
                    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref))) / (float(mx.max(mx.abs(ref))) + 1e-6)
                    if not err <= 1e-2:  # one bf16 rounding of a float32 sum; also catches NaN and a bad edge tile
                        _PROBE_RESULT = (False, f"fold {name} {M}x{K}x{N} differs from float32 (rel {err:.3g})")
                        return _PROBE_RESULT
                tile = frozen_gemm.TUNED
                if (
                    scale == 0.0
                    and COPY_DTYPE == mx.float32
                    and COPY_TILES.get(tile, tile) == tile
                    and N % tile[1] == 0
                    and K % tile[2] == 0
                ):
                    if not mx.array_equal(tw_mm(x, wm, tile, True), frozen_gemm.steel_mm(x, w, tile, True)).item():
                        _PROBE_RESULT = (
                            False,
                            f"fold with a zero adapter is not the frozen tile bit for bit ({M}x{K}x{N})",
                        )
                        return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - any build or dispatch failure means "keep today's LoRA path"
        _PROBE_RESULT = (False, f"{type(exc).__name__}: {exc}")
        return _PROBE_RESULT
    _PROBE_RESULT = (True, None)
    return _PROBE_RESULT
