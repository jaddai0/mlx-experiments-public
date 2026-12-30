"""Ordered clipping, full state and safe fallback on unsupported optimizers."""

import mlx.core as mx
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten

from mlx_experiments import adamw_ema as fused


def tensors():
    x = mx.random.normal((123, 41), key=mx.random.key(3))
    return {"layers": [{"A": x, "B": x[:5, ::2]}, {"A": x.T}, {"B": x[:1, :1]}]}


def adam():
    return optim.AdamW(learning_rate=3e-4, betas=[0.9, 0.99], eps=1e-8, weight_decay=0.01, bias_correction=True)


def flat(tree):
    return dict(tree_flatten(tree))


def test_fallback_leaves_step_state_and_ema_alone():
    p = tensors()
    opt = adam()
    params = flat(p)
    ema = dict(params)
    assert fused.try_update(opt, p, params, ema, decay=0.9, max_norm=1.0) is None
    assert int(opt.step) == 0
    opt.init(p)
    before = flat(opt.state)
    for invalid in ({}, {k: v.astype(mx.float16) for k, v in params.items()}):
        assert fused.try_update(opt, p, params, invalid, decay=0.9, max_norm=1.0) is None
    scheduled = optim.AdamW(lambda t: mx.array(0.1))
    scheduled.init(p)
    assert fused.try_update(scheduled, p, params, ema, decay=0.9, max_norm=1.0) is None
    assert int(scheduled.step) == 0
    with mx.stream(mx.cpu):
        assert fused.try_update(opt, p, params, ema, decay=0.9, max_norm=1.0) is None
    assert all(flat(opt.state)[k] is v for k, v in before.items())
    assert all(ema[k] is v for k, v in params.items())


@pytest.mark.parametrize("incremental", [True, False])
@pytest.mark.parametrize("limit", [None, 1.0, 1000.0])
def test_metal_matches_stock_through_resume_and_final_zero_lr(incremental, limit):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires leased Metal")
    left, right = adam(), adam()
    params = tensors()
    left.init(params)
    right.init(params)
    shadow = flat(params)
    for i, decay in enumerate((0.0, 0.4, 0.91, 0.999)):
        if i == 2:
            old, right = right, adam()
            right.state = old.state
        left.learning_rate = right.learning_rate = 0.0 if i == 3 else 2e-5
        gradients = tensors()
        actual = fused.try_update(
            right, gradients, flat(params), shadow, decay=decay, max_norm=limit, incremental=incremental
        )
        assert actual is not None and left.step.item() == i and right.step.item() == i + 1
        if limit is not None:
            gradients, norm = optim.clip_grad_norm(gradients, limit)
            assert norm.item() == actual.norm.item()
        else:
            assert actual.norm is None
        params = left.apply_gradients(gradients, params)
        for k, v in flat(params).items():
            assert mx.array_equal(actual.parameters[k], v).item()
            e = shadow[k]
            shadow[k] = e + (1.0 - decay) * (v - e) if incremental else decay * e + (1.0 - decay) * v
            assert mx.array_equal(actual.ema[k], shadow[k]).item()
        assert set(flat(left.state)) == set(flat(right.state))
        for k, v in flat(left.state).items():
            assert mx.array_equal(flat(right.state)[k], v).item()


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 1e30])
def test_adapter_rejects_bad_norm_before_scheduler_and_commits_once(bad):
    from mlx import nn

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires leased Metal")
    layer = nn.Linear(19, 37, bias=False)
    ref = nn.Linear(19, 37, bias=False)
    ref.weight = layer.weight
    opt = adam()
    control = adam()
    shadow = {"weight": layer.weight * 0.3}
    gradients = {"weight": mx.ones_like(layer.weight)}
    assert fused.prepare_adapter(opt, gradients, layer, shadow, 1.0) is None
    opt.init(layer.trainable_parameters())
    assert fused.prepare_adapter(opt, gradients, layer, shadow, 0.0) is None
    before = flat(opt.state)
    params = layer.weight
    refused = fused.prepare_adapter(opt, {"weight": gradients["weight"] * bad}, layer, shadow, 1.0)
    assert refused is not None and not mx.isfinite(refused.norm).item()
    assert layer.weight is params and all(flat(opt.state)[k] is v for k, v in before.items())
    pending = fused.prepare_adapter(opt, gradients, layer, shadow, 1.0)
    clipped, norm = optim.clip_grad_norm(gradients, 1.0)
    assert pending is not None and pending.norm.item() == norm.item()
    control.learning_rate = opt.learning_rate = 7e-5
    control.update(ref, clipped)
    updated = pending.apply_adapter(layer, decay=0.7)
    assert mx.array_equal(layer.weight, ref.weight).item()
    assert mx.array_equal(updated["weight"], 0.7 * shadow["weight"] + 0.3 * ref.weight).item()
    assert all(mx.array_equal(flat(opt.state)[k], v).item() for k, v in flat(control.state).items())
    with pytest.raises(RuntimeError, match="stale"):
        pending.apply_adapter(layer, decay=0.7)
    assert opt.step.item() == control.step.item() == 1


@pytest.mark.parametrize("n", [1, 4, 127, 128, 129, 4095, 4096, 4097, 32769, 65536, 1100001])
def test_gradient_norm_reduction_tails(n):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires leased Metal")
    x = mx.random.normal((n,), key=mx.random.key(77))
    assert fused._squared_norm(x).item() == x.square().sum().item()


def test_unsupported_arrays_and_probe_failure_leave_optimizer_untouched(monkeypatch):
    opt = adam()
    p = tensors()
    opt.init(p)
    params = flat(p)
    before = flat(opt.state)
    # Exercise the eligibility checks without dispatching a kernel on CPU.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    invalid = {**params, next(iter(params)): None}
    assert fused.prepare(opt, p, invalid, params, max_norm=1.0) is None
    assert fused.prepare(opt, p, params, invalid, max_norm=1.0) is None
    assert fused.prepare(opt, invalid, params, params, max_norm=1.0) is None
    monkeypatch.setattr(fused, "_available", lambda *args: False)
    assert fused.prepare(opt, p, params, params, max_norm=1.0) is None
    assert all(flat(opt.state)[k] is v for k, v in before.items())


def test_failed_kernel_check_is_cached(monkeypatch, caplog):
    calls = []

    def reject(x):
        calls.append(x.shape)
        raise RuntimeError("metal compiler unavailable")

    monkeypatch.setattr(fused, "_squared_norm", reject)
    fused._available.cache_clear()
    try:
        assert not fused._available() and not fused._available()
        assert len(calls) == 1
        assert "metal compiler unavailable" in caplog.text
    finally:
        fused._available.cache_clear()


def test_bf16_eligibility_requires_complete_native_moments(monkeypatch):
    from mlx import nn

    from mlx_experiments.bf16_adamw import BFloat16AdamW

    layer = nn.Linear(19, 3, bias=False)
    params = {"weight": layer.weight}
    opt = BFloat16AdamW()
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(fused, "_available", lambda *args: True)
    assert fused.prepare(opt, params, params, params, max_norm=None) is None
    opt.update(layer, params)
    before = flat(opt.state)
    assert fused.prepare(opt, params, params, params, max_norm=None) is not None
    assert fused.prepare(opt.optimizer, params, params, params, max_norm=None) is None
    monkeypatch.setattr(fused, "_available", lambda *args: False)
    assert fused.prepare(opt, params, params, params, max_norm=None) is None
    assert all(flat(opt.state)[k] is v for k, v in before.items())
    assert opt.get_stats()["total_casts"] == 1
    monkeypatch.setattr(fused, "_available", lambda *args: True)
    opt.state["weight"]["m"] = layer.weight
    assert fused.prepare(opt, params, params, params, max_norm=None) is None


@pytest.mark.parametrize("bias,beta", [(True, 0.863), (False, 0.9)])
def test_metal_bf16_matches_stock_through_resume_and_rejected_step(bias, beta):
    from mlx import nn

    from mlx_experiments.bf16_adamw import BFloat16AdamW

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("requires leased Metal")

    def make():
        opt = BFloat16AdamW(betas=[beta, 0.999])
        opt.optimizer.bias_correction = bias
        return opt

    left, right = make(), make()
    ref, layer = nn.Linear(223, 199), nn.Linear(223, 199)
    shadow = ref.trainable_parameters()
    layer.update(shadow)
    for i, decay in enumerate((0.0, 0.4, 0.91, 0.999)):
        if i == 2:
            old, right = right, make()
            right.state = old.state
        gradients = {k: mx.random.normal(v.shape, key=mx.random.key(i + 35)) for k, v in shadow.items()}
        clipped, norm = optim.clip_grad_norm(gradients, 1.0)
        plan = fused.prepare_adapter(right, gradients, layer, shadow, 1.0)
        left.learning_rate = right.learning_rate = 0.0 if i == 3 else 7e-5
        left.update(ref, clipped)
        if i == 0:
            assert plan is None
            right.update(layer, clipped)
            actual = layer.trainable_parameters()
        else:
            assert plan is not None and plan.norm.item() == norm.item()
            bad = {k: v * 1e30 for k, v in gradients.items()}
            refused = fused.prepare_adapter(right, bad, layer, shadow, 1.0)
            assert refused is not None and not mx.isfinite(refused.norm).item()
            actual = plan.apply_adapter(layer, decay=decay)
            with pytest.raises(RuntimeError, match="stale"):
                plan.apply_adapter(layer, decay=decay)
        for k, v in ref.trainable_parameters().items():
            assert mx.array_equal(layer[k], v).item()
            shadow[k] = decay * shadow[k] + (1.0 - decay) * v
            assert mx.array_equal(actual[k], shadow[k]).item()
        assert right.get_stats()["total_casts"] == 2 * (i % 2 + 1)
        assert flat(left.state).keys() == flat(right.state).keys()
        for key, value in flat(left.state).items():
            other = flat(right.state)[key]
            assert value.dtype == other.dtype and mx.array_equal(value, other).item(), key


def _adapter_pair():
    from mlx import nn

    module = nn.Module()
    module.layers = [nn.Module(), nn.Module()]
    module.layers[0].lora_A = mx.ones((7, 9))
    module.layers[0].lora_B = mx.ones((9, 7)) * 20.0
    module.layers[1].lora_A = nn.Linear(11, 5, bias=False)
    module.layers[1].lora_B = nn.Linear(5, 11, bias=False)
    return module


def test_plus_requires_both_native_groups_and_stages_before_publishing(monkeypatch):
    from mlx_experiments.lora_plus_optimizer import LoRAPlusOptimizer

    layer = _adapter_pair()
    grads = layer.trainable_parameters()
    opt = LoRAPlusOptimizer(optimizer_a=adam(), optimizer_b=adam(), lr_ratio=2)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(fused, "_available", lambda *args: True)
    monkeypatch.setattr(fused, "_squared_norm", lambda x: (x * x).sum())
    assert fused.prepare_adapter(opt, grads, layer, grads, 1.0) is None
    opt.update(layer, grads)
    assert fused.prepare_adapter(opt, grads, layer, {}, 1.0) is None
    custom = LoRAPlusOptimizer(
        optimizer_a=opt.optimizer_a, optimizer_b=opt.optimizer_b, lr_ratio=2, b_parameter_predicate=lambda *_: False
    )
    assert fused.prepare_adapter(custom, grads, layer, grads, 1.0) is None
    pending = fused.prepare_adapter(opt, grads, layer, grads, 1.0)
    assert pending is not None
    assert pending.norm.item() == optim.clip_grad_norm(grads, 1.0)[1].item()
    before = flat(opt.state)
    weights = flat(layer.trainable_parameters())

    def stage(p, gradient, moment, variance, shadow, constants, incremental):
        if p.shape == (9, 7):
            raise RuntimeError("failed on B")
        return p + 1, moment + 1, variance + 1, shadow + 1

    monkeypatch.setattr(fused, "_adam_update", stage)
    with pytest.raises(RuntimeError, match="failed on B"):
        pending.apply_adapter(layer, decay=0.9)
    assert all(flat(opt.state)[k] is v for k, v in before.items())
    opt.optimizer_b.state["step"] = opt.optimizer_b.step + 1
    before = flat(opt.state)
    with pytest.raises(RuntimeError, match="stale"):
        pending.apply_adapter(layer, decay=0.9)
    assert all(flat(opt.state)[k] is v for k, v in before.items())
    assert all(flat(layer.trainable_parameters())[k] is v for k, v in weights.items())
