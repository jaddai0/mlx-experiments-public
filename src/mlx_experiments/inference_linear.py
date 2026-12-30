"""Per-instance dense inference dispatch using the shared training tiles."""

import mlx.core as mx
from mlx import nn

from . import frozen_gemm


def set_transposed_layout(layer, enabled: bool) -> bool:
    """Choose the physical layout without changing parameter names, shapes or values.

    Evaluate before replacing each matrix to bound temporary storage to one projection.
    """
    if type(layer) is not nn.Linear or layer.weight.dtype != mx.bfloat16:
        return False
    weight = mx.contiguous(layer.weight.T).T if enabled else mx.contiguous(layer.weight)
    mx.eval(weight)
    layer.weight = weight
    return True


def inference_linear(layer, x: mx.array, tuned: bool, *, transposed: bool = False) -> mx.array:
    """Per-model forward dispatch. Adapters, custom modules and quantized weights keep their own semantics.

    For biased projections the GEMM result rounds to the activation dtype before the bias add.
    """
    if tuned and type(layer) is nn.Linear and x.ndim >= 2 and x.dtype == layer.weight.dtype:
        n, k = layer.weight.shape
        if k and x.shape[-1] == k:
            m = x.size // k
            tile = frozen_gemm.NN_TUNED if transposed else frozen_gemm.choose("nt", m, k, n)
            if frozen_gemm._fits(m, n, k, x.dtype, tile):
                if transposed:
                    # This is a forward projection. Ignore training-only input gradient and CPU split switches.
                    result = frozen_gemm.steel_mm(x.reshape(m, k), layer.weight.T, tile, False)
                    result = result.reshape(*x.shape[:-1], n)
                else:
                    result = frozen_gemm.nt(x, layer.weight, tile)
                return result + layer.bias if "bias" in layer else result
    return layer(x)
