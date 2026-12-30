import os

import mlx.core as mx
import pytest

from mlx_experiments.head_groups import attention_output


@pytest.mark.parametrize(
    "heads,kv,group,kind",
    [(24, 24, 8, None), (18, 18, 9, None), (48, 12, 8, None), (12, 3, 6, None),
     (12, 3, 5, None), (12, 3, 0, None), (12, 3, 4, "causal"), (12, 3, 4, "heads")],
)
def test_scheduled_output(heads, kv, group, kind):
    keys = mx.random.split(mx.random.key(7), 3)
    q, k, v = [
        mx.random.normal((2, tokens, h, 16), key=key).transpose(0, 2, 1, 3)
        for tokens, h, key in zip((9, 13, 13), (heads, kv, kv), keys)
    ]
    mask = mx.arange(heads * 13).reshape(1, heads, 1, 13) % 3 != 1 if kind == "heads" else kind
    gold = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.25, mask=mask)
    gold = gold.transpose(0, 2, 1, 3).reshape(2, 9, -1)

    @mx.compile
    def scheduled(a, b, c):
        return attention_output(a, b, c, scale=0.25, group_size=group, mask=mask)

    result = scheduled(q, k, v)
    assert result.shape == gold.shape
    assert mx.allclose(result, gold, atol=2e-6, rtol=2e-6).item()


def test_shared_keys_and_values_gradient():
    q, k, v = [
        mx.random.normal((2, heads, 7, 16), key=key)
        for heads, key in zip((12, 3, 3), mx.random.split(mx.random.key(42), 3))
    ]

    def gradients(group):
        def objective(a, b, c):
            y = attention_output(a, b, c, group_size=group, scale=0.25)
            return mx.sum(y * y)

        return mx.grad(objective, argnums=(0, 1, 2))(q, k, v)

    for expected, got in zip(gradients(0), gradients(4)):
        assert mx.allclose(got, expected, atol=2e-5, rtol=2e-5).item()


@pytest.mark.parametrize("heads,kv,group", [(48, 12, 12), (24, 24, 8), (18, 18, 9)])
@pytest.mark.parametrize("compiled", [False, True])
def test_strided_values_backward(heads, kv, group, compiled):
    _compare_backward(heads, kv, group, compiled, 19, 23)


def _compare_backward(heads, kv, group, compiled, q_len, k_len):
    """Exercise nonzero slice offsets in the transposed BF16 value layout used by the trainers."""
    keys = mx.random.split(mx.random.key(980), 4)
    q, k, v, g = [
        mx.random.normal((1, n, h, 128), key=key).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        for key, n, h in zip(keys, (q_len, k_len, k_len, q_len), (heads, kv, kv, heads))
    ]
    q, k = mx.contiguous(q), mx.contiguous(k)
    g = g.transpose(0, 2, 1, 3).reshape(1, q_len, -1)
    mx.eval(q, k, v, g)

    def run(size):
        def forward(a, b, c):
            return attention_output(a, b, c, scale=128**-0.5, group_size=size)

        def backward(a, b, c, grad):
            values, gradients = mx.vjp(forward, [a, b, c], [grad])
            return [*values, *gradients]

        result = (mx.compile(backward) if compiled else backward)(q, k, v, g)
        mx.eval(result)
        return result

    for label, ref, result in zip(("out", "dq", "dk", "dv"), run(0), run(group)):
        assert mx.all(mx.isfinite(result)).item(), label
        rel = mx.linalg.norm((result - ref).astype(mx.float32)) / mx.linalg.norm(ref.astype(mx.float32))
        assert rel.item() < 0.01, (label, rel.item())


@pytest.mark.skipif(os.environ.get("MFLUX_ATTENTION_GPU_TEST") != "1", reason="requires opt-in with a GPU lease")
@pytest.mark.parametrize("heads,kv,group", [(48, 12, 12), (24, 24, 8), (18, 18, 9)])
def test_metal_strided_values_backward(heads, kv, group):
    previous = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        for compiled in (False, True):
            for n, m in ((19, 23), (2049, 2177)):
                _compare_backward(heads, kv, group, compiled, n, m)
    finally:
        mx.set_default_device(previous)


def test_negative_group_size_is_an_error():
    q = mx.zeros((1, 1, 4, 16))
    with pytest.raises(ValueError, match="group_size"):
        attention_output(q, q, q, scale=0.25, group_size=-1)
