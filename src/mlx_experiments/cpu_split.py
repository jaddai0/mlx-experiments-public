"""Optional Accelerate row split for large bf16 Steel projections on Apple silicon."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module

ENABLED = False
_PROBE_RESULT: tuple[bool, str | None] | None = None


def takes(op: str, M: int, K: int, N: int) -> bool:
    """Use the measured Anima batch-four row count and the large MLP/QKV widths."""
    return op in ("nt", "nn") and M >= 11_263 and K * N >= 2048 * 6144


@lru_cache(maxsize=1)
def _native():
    try:
        return import_module("_mflux_row_split")
    except ImportError:
        return None


@lru_cache(maxsize=None)
def _shader(tile, transpose):
    from . import frozen_gemm
    from .attention import _paste

    constants = "\n".join(
        f"constexpr int {key} = {value};"
        for key, value in zip(("BM", "BN", "BK", "WM", "WN", "SWZ"), tile, strict=True)
    )
    name = "mflux_cpu_split_" + ("nt_" if transpose else "nn_") + "_".join(map(str, tile))
    source = _paste(["bf16.h", "complex.h"]) + "\n" + frozen_gemm.backward_header()
    source += f"""
kernel void {name}(device const bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]],
                   constant const int* dims [[buffer(2)]], device bfloat* out [[buffer(3)]],
                   uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                   uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                   uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
    using T = bfloat;
    constexpr bool TB = {str(transpose).lower()};
    {constants}
    {frozen_gemm.BODY}
}}
"""
    return name, source


def run(op: str, a2, w, tile):
    """Schedule a shared-output Metal/Accelerate GEMM through the MLX stream."""
    import mlx.core as mx

    from . import frozen_gemm

    native = _native()
    transpose = op == "nt"
    if native is None or a2.dtype != mx.bfloat16:
        return frozen_gemm.steel_mm(a2, w, tile, transpose)
    name, source = _shader(tile, transpose)
    return native.run(a2, w, transpose, tile, name, source)


def probe() -> tuple[bool, str | None]:
    """Check the optional native extension and both layouts on a ragged bf16 matrix."""
    import mlx.core as mx

    from . import frozen_gemm

    global _PROBE_RESULT
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False, "the default device is not a Metal GPU"
    if _PROBE_RESULT is not None:
        return _PROBE_RESULT
    if _native() is None:
        return False, "the optional mflux row-split extension is not installed"
    try:
        x = mx.random.normal((513, 256), key=mx.random.key(412)).astype(mx.bfloat16)
        for op, transpose, tile in (("nt", True, frozen_gemm.TUNED), ("nn", False, frozen_gemm.NN_TUNED)):
            w = mx.random.normal((256, 256), key=mx.random.key(413)).astype(mx.bfloat16)
            ref = x.astype(mx.float32) @ (w.T if transpose else w).astype(mx.float32)
            base = frozen_gemm.steel_mm(x, w, tile, transpose).astype(mx.float32)
            split = run(op, x, w, tile).astype(mx.float32)
            base_error, split_error = (mx.abs(y - ref) for y in (base, split))
            if not (
                float(mx.max(split_error)) <= 1.02 * float(mx.max(base_error))
                and float(mx.sum(mx.square(split_error))) <= 1.02**2 * float(mx.sum(mx.square(base_error)))
            ):
                _PROBE_RESULT = False, f"{op} failed the fp32 error check"
                return _PROBE_RESULT
    except Exception as exc:  # noqa: BLE001 - optional Metal and native-library failures leave the switch off
        _PROBE_RESULT = False, f"{type(exc).__name__}: {exc}"
        return _PROBE_RESULT
    _PROBE_RESULT = True, None
    return _PROBE_RESULT
