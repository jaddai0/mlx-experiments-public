"""Live prefix masks and head-grouped gradients in the same compiled graph."""
import mlx.core as mx
import pytest

from mlx_experiments import attention

pytestmark = pytest.mark.fast


def test_grouped_prefix_rejects_splitting_kv_heads():
    q = mx.ones((1, 12, 16, 128))
    k = mx.ones((1, 3, 16, 128))
    for width in [-1, 1, 6]:
        with pytest.raises(ValueError, match="backward_heads"):
            attention.prefix_sdpa(q, k, k, valid_keys=mx.array([10]), scale=0.1, fitted=True, backward_heads=width)


@pytest.mark.parametrize(("heads", "kv", "group", "d"), [(12, 3, 8, 128), (3, 3, 2, 256)])
def test_prefix_groups_preserve_live_length_forward_and_every_gradient(heads, kv, group, d):
    dtype = mx.bfloat16 if mx.default_device() == mx.gpu else mx.float32
    inputs = [
        mx.random.normal((1, h, n, d), key=key).astype(dtype)
        for h, n, key in zip((heads, kv, kv, heads), (73, 135, 135, 73), mx.random.split(mx.random.key(43), 4))
    ]
    traces = []

    def pair(q, k, v, dy, length, width):
        def attend(a, b, c):
            return attention.prefix_sdpa(
                a, b, c, scale=d**-0.5, fitted=True, valid_keys=length, backward_heads=width
            )

        result, gradients = mx.vjp(attend, [q, k, v], [dy])
        return [*result, *gradients]

    @mx.compile
    def run(q, k, v, dy, length):
        traces.append(True)
        return pair(q, k, v, dy, length, group), pair(q, k, v, dy, length, 0)

    for n in [65, 133, 1, 135]:
        grouped, full = run(*inputs, mx.array([n]))
        for g, f in zip(grouped, full, strict=True):
            assert mx.array_equal(g, f).item()
        if n < 135:
            for grad in grouped[-2:]:
                assert not mx.any(grad[:, :, n:] != 0).item()
    assert len(traces) == 1
