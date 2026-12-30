"""The fused AdamW kernel's reference maths against torch.optim.AdamW (single-tensor path) bit for bit on the CPU, and
the switch/validation behaviour. The Metal kernel itself is checked against the reference on the GPU by
``fused_adamw.probe()`` (diagnostics/mac-speed-3-20261209/fused_adamw_check.py), which the full fine-tune runs before it
turns the kernel on."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments import fused_adamw


def test_lerp_coefficient_branches():
    assert fused_adamw.lerp_coefficient(0.1) == (float(np.float32(0.1)), True)
    coef, small = fused_adamw.lerp_coefficient(0.75)
    assert not small and coef == float(np.float32(np.float32(0.75) - np.float32(1.0)))
    assert fused_adamw.lerp_coefficient(1.0) == (0.0, False)


def test_reference_matches_torch_adamw_and_lerp_bit_for_bit():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n = 4096
    p0 = (rng.standard_normal(n) * 0.02).astype(np.float32)
    lr, betas, eps, wd = 1.13e-5, (0.9, 0.99), 1e-8, 0.01
    tp = torch.nn.Parameter(torch.from_numpy(p0.copy()))
    opt = torch.optim.AdamW([tp], lr=lr, betas=betas, eps=eps, weight_decay=wd, foreach=False, fused=False)
    ema_t = torch.from_numpy(p0.copy())
    p = mx.array(p0)
    m = mx.zeros((n,), dtype=mx.float32)
    v = mx.zeros((n,), dtype=mx.float32)
    ema = mx.array(p0)
    for step in range(1, 4):
        g0 = (rng.standard_normal(n) * np.exp(rng.uniform(-12, 2, n))).astype(np.float32)
        scale = np.float32(0.3)
        tp.grad = torch.from_numpy(g0) * torch.tensor(scale)
        opt.step()
        w = 1.0 - min(0.999, 1.0 - (1.0 + step) ** -0.75)
        with torch.no_grad():
            ema_t.lerp_(tp.detach(), w)
        p, m, v, (ema,), model = fused_adamw.reference_update(
            p,
            mx.array(g0),
            m,
            v,
            lr=lr,
            beta1=betas[0],
            beta2=betas[1],
            eps=eps,
            step=step,
            weight_decay=wd,
            grad_scales=[float(scale)],
            tracks=[(ema, w)],
            model_dtype=mx.bfloat16,
        )
        mx.eval(p, m, v, ema, model)
        state = opt.state[tp]
        assert np.array_equal(np.array(p), tp.detach().numpy()), step
        assert np.array_equal(np.array(m), state["exp_avg"].numpy()), step
        assert np.array_equal(np.array(v), state["exp_avg_sq"].numpy()), step
        assert np.array_equal(np.array(ema), ema_t.numpy()), step
        assert np.array_equal(np.array(model.astype(mx.float32)), tp.detach().bfloat16().float().numpy()), step


def test_ops_backend_is_the_reference():
    rng = np.random.default_rng(1)
    shape = (3, 5, 7)
    p, g, m, v, s = (mx.array(rng.standard_normal(shape).astype(np.float32)) for _ in range(5))
    v = mx.abs(v)
    kw = dict(
        lr=1e-4,
        beta1=0.4,
        beta2=0.999,
        eps=1e-8,
        step=12,
        weight_decay=0.0,
        grad_scales=[mx.array(0.5)],
        tracks=[(s, 0.6)],
        model_dtype=None,
    )
    a = fused_adamw.adamw_update(p, g, m, v, backend="ops", **kw)
    b = fused_adamw.reference_update(p, g, m, v, **kw)
    for x, y in zip([a[0], a[1], a[2], *a[3]], [b[0], b[1], b[2], *b[3]]):
        assert mx.array_equal(x, y).item()
    assert a[4] is None and a[0].shape == shape


def test_metal_path_validates_before_launching():
    p = mx.zeros((4,), dtype=mx.float32)
    kw = dict(lr=1e-4, beta1=0.9, beta2=0.99, eps=1e-8, step=1)
    with pytest.raises(ValueError, match="float32"):
        fused_adamw.adamw_update(p, p, p.astype(mx.bfloat16), p, backend="metal", **kw)
    with pytest.raises(ValueError, match="shape"):
        fused_adamw.adamw_update(p, mx.zeros((5,)), p, p, backend="metal", **kw)
    with pytest.raises(ValueError, match="variant"):
        fused_adamw._kernel(0, False, True, (), False, "nope")
    with pytest.raises(ValueError, match="step"):
        fused_adamw.adam_scalars(lr=1e-4, weight_decay=0.0, beta1=0.9, beta2=0.99, eps=1e-8, step=0)
