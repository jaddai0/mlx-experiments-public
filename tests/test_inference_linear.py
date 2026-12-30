import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_experiments import frozen_gemm
from mlx_experiments.inference_linear import inference_linear


def test_biased_inference_projection_dispatch_and_rounding(monkeypatch):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires a leased Metal device")
    layer = nn.Linear(512, 256)
    layer.weight = mx.random.normal((256, 512), key=mx.random.key(3)).astype(mx.bfloat16)
    layer.bias = mx.random.normal((256,), key=mx.random.key(4)).astype(mx.bfloat16)
    x = mx.random.normal((1, 4113, 512), key=mx.random.key(5)).astype(mx.bfloat16)
    calls = []
    impl = frozen_gemm.nt

    def record(*args):
        calls.append(args[0].shape)
        return impl(*args)

    monkeypatch.setattr(frozen_gemm, "nt", record)
    actual = mx.compile(lambda z: inference_linear(layer, z, tuned=True))(x)
    # The bias is applied after the GEMM's one BF16 rounding.
    fp32 = x.astype(mx.float32) @ layer.weight.astype(mx.float32).T
    expected = fp32.astype(mx.bfloat16) + layer.bias
    assert calls == [x.shape]
    assert mx.array_equal(actual, expected).item()
    native = layer(x).astype(mx.float32)
    assert (mx.linalg.norm(actual.astype(mx.float32) - native) < 0.005 * mx.linalg.norm(native)).item()
