"""Check identical rows at decode length one. No checkpoint required."""


def probe_rope_primitive() -> dict:
    """Is `mx.fast.rope` itself correct at length 1 with more than one row?

    Rows are fed identical inputs, so a correct implementation must return
    identical outputs. Model-independent: this is the bug, not its blast radius.
    """
    import mlx.core as mx
    import numpy as np

    heads, dim, rows = 32, 128, 4
    one = np.random.default_rng(0).normal(0, 0.5, (1, heads, 1, dim)).astype(np.float32)
    x = mx.array(np.repeat(one, rows, axis=0))
    mx.eval(x)
    y = mx.fast.rope(x, dim, traditional=False, base=10000.0, scale=1.0, offset=5)
    mx.eval(y)
    got = np.asarray(y, dtype=np.float64)
    spread = float(max(np.max(np.abs(got[i] - got[0])) for i in range(1, rows)))
    return {"row_to_row_spread": spread, "healthy": spread < 1e-5}


if __name__ == '__main__':
    import mlx.core as mx

    result = probe_rope_primitive()
    print(mx.__version__, mx.default_device(), result)
    raise SystemExit(0 if result['healthy'] else 1)
