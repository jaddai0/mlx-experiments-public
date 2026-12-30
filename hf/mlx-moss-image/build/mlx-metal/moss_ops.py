"""Forward-only MOSS operations. Use on trusted, shape-checked MLX arrays."""
import mlx.core as mx
from .moss_inference import _situ_kernel
from .frozen_gemm import steel_mm


def situ(u):
    """Fused SITU on packed [hidden, gate] along the last dimension."""
    if (not u.ndim or not 0 < u.size < 2**32 or u.shape[-1] % 2
            or u.dtype != mx.bfloat16 or mx.default_device() != mx.gpu or not mx.metal.is_available()):
        raise ValueError("Expected nonempty BF16 hidden/gate pairs on Metal")
    width = u.shape[-1] // 2
    return _situ_kernel()(
        inputs=[u], template=[('T', u.dtype), ('F', width)],
        grid=(u.size // 2, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(*u.shape[:-1], width)], output_dtypes=[u.dtype],
    )[0]


def project(x, weight):
    """C12 dense tile on a single batch. Weight is [out, in]."""
    if (x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 2 or weight.shape[1] != x.shape[2]
            or x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16
            or not 0 < x.size < 2**31 or not 0 < weight.size < 2**31
            or x.shape[1] * weight.shape[0] >= 2**31 or x.shape[2] % 16 or weight.shape[0] % 64
            or mx.default_device() != mx.gpu or not mx.metal.is_available()):
        raise ValueError("Expected Metal BF16 [1,L,K], [N,K] with K divisible by 16 and N by 64")
    y = steel_mm(x.reshape(-1, x.shape[-1]), mx.contiguous(weight.T), (32,64,16,1,2,1), False)
    return y.reshape(1, x.shape[1], weight.shape[0])
