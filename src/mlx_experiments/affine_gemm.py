"""Inference projections for large affine-8 layers on Metal.

The inline path reads the packed weights directly. The dense path replaces a
frozen layer once, trading memory for throughput without re-quantizing anything.
Both reuse the forward GEMM and partial-row handling in frozen_gemm. Install
before compiling the calling block, never on an active trainer.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx import nn

from . import frozen_gemm

# One scale and bias per 64 contiguous input channels. A half-group always
# starts on a 4-byte boundary. Consecutive lanes fill contiguous staging rows.
_TILE = (64, 64, 32, 2, 2, 2)
_SETUP = """
    constexpr int READS = BN*BK/(32*WM*WN);
    constexpr int LD = BK + gemm_kernel::tgp_padding_b;
    const int lane = sg * 32 + ln;
    const int row = lane * READS / BK;
    const int col = (lane * READS) % BK;
    const size_t position = size_t(c_col+row) * K;
    const device uchar *packed = reinterpret_cast<const device uchar*>(b) + position + col;
    const device T *S = scales + position/64;
    const device T *B = biases + position/64;
    threadgroup T *dst = Bs + row*LD + col;
"""
_LOAD = """
        const float scale = float(S[kk * BK / 64]);
        const float offset = float(B[kk * BK / 64]);
        for (int i=0; i<READS; i+=4) {
            const uchar4 q = *reinterpret_cast<const device uchar4*>(packed + kk*BK + i);
            float4 v = float4(q) * scale + offset;
            for (int j=0;j<4;j++) dst[i+j] = T(v[j]);
        }
"""


def _body() -> str:
    source = frozen_gemm.BODY
    for old, new, count in (
        ("using loader_b_t = typename gemm_kernel::loader_b_t;", "", 1),
        ("thread loader_b_t loader_b(b + (TB ? size_t(c_col) * ldb : size_t(c_col)), ldb, Bs, sg, ln);", _SETUP, 1),
        ("loader_b.load_unsafe();", _LOAD, 2),
        ("loader_b.next();", "", 2),
    ):
        if source.count(old) != count:
            raise RuntimeError(f"Unexpected frozen_gemm loader: {old}")
        source = source.replace(old, new)
    return source


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="affine8_steel",
        input_names=["a", "b", "scales", "biases", "dims"],
        output_names=["out"],
        source=_body(),
        header=frozen_gemm.backward_header(),
        ensure_row_contiguous=True,
    )


def _packed(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    bm, bn, bk, wm, wn, swz = _TILE
    k, n = x.shape[-1], weight.shape[0]
    m = x.size // k
    gx = (n // bn) << swz
    gy = (m + (bm << swz) - 1) // (bm << swz)
    result = _kernel()(
        inputs=[x.reshape(m, k), weight, scales, biases, mx.array([m, n, k], dtype=mx.int32)],
        template=[
            ("T", x.dtype),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("WN", wn),
            ("TB", True),
            ("SWZ", swz),
        ],
        grid=(gx * 32, gy * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]
    return result.reshape(*x.shape[:-1], n)


def _compatible(layer: nn.Module) -> bool:
    if not isinstance(layer, nn.QuantizedLinear) or "bias" in layer:
        return False
    if layer.mode != "affine" or layer.bits != 8 or layer.group_size != 64:
        return False
    w, s, b = layer.weight, layer.scales, layer.biases
    return (
        w.ndim == 2
        and w.dtype == mx.uint32
        and s.dtype == b.dtype == mx.bfloat16
        and w.shape[0] % 64 == w.shape[1] % 16 == 0
        and w.size > 0
        and s.shape == b.shape == (w.shape[0], w.shape[1] // 16)
    )


def _supports(x: mx.array, k: int) -> bool:
    return (
        x.ndim >= 2
        and x.dtype == mx.bfloat16
        and x.shape[-1] == k
        and x.size >= k * 256
        and mx.default_device() == mx.gpu
    )


class PackedProjection(nn.QuantizedLinear):
    def __init__(self, layer: nn.QuantizedLinear):
        # Construct from the existing arrays without allocating a random full-size layer.
        nn.Module.__init__(self)
        self.group_size, self.bits, self.mode = layer.group_size, layer.bits, layer.mode
        self.weight, self.scales, self.biases = layer.weight, layer.scales, layer.biases
        self.metal_traces = self.native_traces = 0
        self.freeze()

    def __call__(self, x):
        if _compatible(self) and _supports(x, self.weight.shape[1] * 4):
            self.metal_traces += 1
            return _packed(x, self.weight, self.scales, self.biases)
        self.native_traces += 1
        return super().__call__(x)


class DenseProjection(nn.Linear):
    def __init__(self, weight: mx.array):
        nn.Module.__init__(self)
        self.weight = weight
        self.metal_traces = self.native_traces = 0
        self.freeze()

    def __call__(self, x):
        w = self.weight
        if (
            w.dtype == mx.bfloat16
            and w.ndim == 2
            and "bias" not in self
            and w.size
            and w.shape[0] % frozen_gemm.TUNED[1] == 0
            and w.shape[1] % frozen_gemm.TUNED[2] == 0
            and _supports(x, w.shape[1])
        ):
            self.metal_traces += 1
            return frozen_gemm.steel_mm(x.reshape(-1, w.shape[1]), w, frozen_gemm.TUNED, True).reshape(
                *x.shape[:-1], w.shape[0]
            )
        self.native_traces += 1
        return super().__call__(x)


@lru_cache(maxsize=2)
def _verify(backend: str) -> None:
    keys = mx.random.split(mx.random.key(817), num=2)
    x = mx.random.normal((1, 265, 256), key=keys[0]).astype(mx.bfloat16)
    w = mx.random.normal((128, 256), key=keys[1]).astype(mx.bfloat16)
    packed, scales, biases = mx.quantize(w, group_size=64, bits=8)
    weight = mx.dequantize(packed, scales, biases, group_size=64, bits=8)
    rounded_target = x.astype(mx.float32) @ weight.astype(mx.float32).T
    full_weight = mx.dequantize(packed, scales.astype(mx.float32), biases.astype(mx.float32), group_size=64, bits=8)
    target = x.astype(mx.float32) @ full_weight.T
    native = mx.quantized_matmul(x, packed, scales, biases, transpose=True, group_size=64, bits=8)
    if backend == "packed":
        output = _packed(x, packed, scales, biases)
    else:
        dense = DenseProjection(weight)
        output = dense(x)
        if dense.metal_traces != 1:
            raise ValueError("dense projection did not dispatch to Metal")
    # Native quantized_matmul and dense GEMM can reduce in different orders at
    # small sizes. Compare to FP32 with one BF16 rounding and FP32 summation error.
    error = mx.linalg.norm(output.astype(mx.float32) - target)
    reference_error = mx.linalg.norm(native.astype(mx.float32) - target)
    if not (error <= reference_error + 1e-4 * mx.linalg.norm(target)).item():
        raise ValueError(f"{backend} error exceeds native relative to FP32 affine weights")
    if not mx.allclose(output.astype(mx.float32), rounded_target, rtol=0.004, atol=2e-4).item():
        raise ValueError(f"{backend} affine-8 Metal probe outside BF16 rounding tolerance")


def probe(backend: str) -> str | None:
    if backend not in ("packed", "dense"):
        raise ValueError(f"Unknown projection backend {backend!r}")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "Metal GPU required"
    try:
        _verify(backend)
    except (RuntimeError, ValueError, OSError) as exc:
        return str(exc)
    return None


def supports_projection(layer: nn.Module, backend: str) -> bool:
    """Check a whole candidate before allocating any expanded matrices. Never unwrap an adapter."""
    if type(layer) is nn.QuantizedLinear:
        return backend in ("packed", "dense") and _compatible(layer)
    if backend != "dense" or type(layer) not in (nn.Linear, DenseProjection) or "bias" in layer:
        return False
    w = layer.weight
    return (
        w.dtype == mx.bfloat16
        and w.ndim == 2
        and w.size > 0
        and w.shape[0] % frozen_gemm.TUNED[1] == 0
        and w.shape[1] % frozen_gemm.TUNED[2] == 0
    )


def projection(layer: nn.Module, backend: str) -> nn.Module:
    """Install only on eligible plain frozen projections after the backend probe."""
    if not supports_projection(layer, backend):
        return layer
    if type(layer) in (nn.Linear, DenseProjection):
        # A baked BF16 matrix can be used directly without a second copy or requantization.
        return DenseProjection(layer.weight)
    if backend == "packed":
        return PackedProjection(layer)
    w = mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=64, bits=8)
    mx.eval(w)
    return DenseProjection(w)
