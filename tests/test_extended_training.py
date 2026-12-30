"""Full-weight derivatives and replay on the extended Anima M3 schedule."""

import os

import mlx.core as mx
import pytest

from mlx_experiments import frozen_gemm, mixed_backward, norm_act
from mlx_experiments.qk_norm_rope import qk_norm_rope


@pytest.fixture
def metal(monkeypatch):
    if os.getenv("MFLUX_ATTENTION_GPU_TEST") != "1":
        pytest.skip("requires a leased Metal device")
    previous = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        if not mixed_backward.m3_tiles_available():
            pytest.skip("requires the measured M3 Ultra build")
        monkeypatch.setattr(frozen_gemm, "ENABLED", True)
        yield
    finally:
        mx.set_default_device(previous)


def _samples(seed):
    keys = iter(mx.random.split(mx.random.key(seed), 12))
    return lambda *shape: mx.random.normal(shape, key=next(keys))


def _paired(op, inputs, grads, *, compile_step=True):
    def run(*args):
        outputs, derivatives = mx.vjp(op, list(args[:len(inputs)]), list(args[len(inputs):]))
        return [*outputs, *derivatives]

    def get(extended):
        routes = {}
        fn = mx.compile(run) if compile_step else run
        out = mixed_backward.gradient_step(fn, *inputs, *grads, m3_tiles=True, m3_extended=extended, routes=routes)
        mx.eval(out)
        return out, routes

    ref, original = get(False)
    got, actual = get(True)
    assert not mixed_backward.active()
    assert [v.dtype for v in got] == [v.dtype for v in ref]
    assert [v.shape for v in got] == [v.shape for v in ref]
    assert "projection_tw" not in original
    return ref, got, actual


def test_extended_training_fails_closed_on_probe_error(monkeypatch):
    def fail():
        raise RuntimeError("bad gradient")

    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: False)
    with pytest.raises(RuntimeError, match="M3 Ultra"):
        mixed_backward.verify_m3_extended()
    monkeypatch.setattr(mixed_backward, "m3_tiles_available", lambda: True)
    monkeypatch.setattr(mixed_backward, "_probe_m3_extended", fail)
    with pytest.raises(RuntimeError, match="full-ft-m3-extended.*bad gradient"):
        mixed_backward.verify_m3_extended()


def test_extended_probe_preserves_rng_and_scope(metal):
    state = list(mx.random.state)
    mixed_backward.verify_m3_extended()
    assert all(mx.array_equal(x, y).item() for x, y in zip(state, mx.random.state, strict=True))
    assert not mixed_backward.use_m3_extended()


@pytest.mark.parametrize("n,m,layout,scale", [
    (1024, 1024, "anima", 1.0), (2688, 589, "none", 1e-6), (2304, 1024, "none", 0.0),
    (3264, 3264, "anima", 1e-5), (4096, 512, "none", 100.0),
    (1024, 1024, "moss", 1.0), (1023, 1023, "anima", 1.0), (1024, 511, "none", 1.0),
])
def test_joint_qk_derivative_preserves_inputs_and_norm_scales(metal, n, m, layout, scale):
    sample = _samples(697)
    q, k = sample(4, n, 2048) * scale, sample(4, m, 2048) * scale
    wq, wk = sample(128), sample(128)
    table = sample(1, n, 128) if layout == "moss" else sample(n, 64, 2, 2)
    gq, gk = sample(4, 16, n, 128) * 1e-6, sample(4, 16, m, 128) * 1e-6

    def op(q, k, wq, wk):
        return qk_norm_rope(q, k, wq, wk, table, heads=16, eps=1e-6, rope_layout=layout)

    ref, got, routes = _paired(op, [q, k, wq, wk], [gq, gk])
    eligible = layout != "moss" and n >= 1024 and m >= 512
    assert routes == ({"qk_joint_" + layout: 1} if eligible else {})
    for i, (a, b) in enumerate(zip(ref, got, strict=True)):
        if i < 4 or not eligible or not scale:
            assert mx.array_equal(a, b).item()
        else:
            assert (mx.sum((a - b) ** 2) <= 4e-8 * mx.sum(a ** 2)).item()


@pytest.mark.parametrize("length", [1023, 1152, 1664])
def test_per_image_rotations_and_gradients_match_separate_rows(metal, length):
    sample = _samples(369)
    x = [sample(4, length, 2048), sample(4, length, 2048), sample(128), sample(128)]
    dy = [sample(4, 16, length, 128), sample(4, 16, length, 128)]
    tables = sample(4, length, 64, 2, 2)
    # Match the trainer's changing positions. Do not capture a lazy RNG graph as a compile-time constant.
    mx.eval(x, dy, tables)

    def run(q, k, wq, wk, gq, gk, positions):
        def joint(a, b, wa, wb):
            return qk_norm_rope(a, b, wa, wb, positions, heads=16, eps=1e-6, rope_layout="anima")

        values, grads = mx.vjp(joint, [q, k, wq, wk], [gq, gk])
        return [*values, *grads]

    for extended in (False, True):
        compiled = mx.compile(run)
        for pos in (tables, tables[::-1]):
            def separate(q, k, wq, wk, matrices=pos):
                pairs = [qk_norm_rope(q[i:i + 1], k[i:i + 1], wq, wk, matrices[i],
                                      heads=16, eps=1e-6, rope_layout="anima") for i in range(4)]
                return tuple(mx.concatenate(group) for group in zip(*pairs, strict=True))

            reference, grads = mx.vjp(separate, x, dy)
            routes = {}
            result = mixed_backward.gradient_step(compiled, *x, *dy, pos, m3_tiles=True,
                                                   m3_extended=extended, routes=routes)
            mx.eval(result)
            if pos is tables:
                assert routes == ({"qk_joint_anima": 1} if extended and length >= 1024 else {})
            for i, (a, b) in enumerate(zip([*reference, *grads], result, strict=True)):
                if i < 4:
                    assert mx.array_equal(a, b).item()
                else:
                    assert (mx.sum((a - b) ** 2) <= 4e-8 * mx.sum(a ** 2)).item()


@pytest.mark.parametrize("length,n,mlp,compiled", [
    (1024, 2048, False, False), (2688, 6144, False, True),
    (2304, 8192, True, True), (3264, 8192, True, False), (1025, 8192, True, True),
])
def test_replay_matches_all_projection_gradients(metal, length, n, mlp, compiled):
    sample = _samples(913)
    x = sample(4, 1, length, 2048)
    shift, scale = sample(4, 1, 1, 2048), sample(4, 1, 1, 2048)
    up = (sample(n, 2048) * 2048**-0.5).astype(mx.bfloat16)
    inputs = [x, shift, scale, up]
    if mlp:
        inputs.append((sample(2048, n) * n**-0.5).astype(mx.bfloat16))
    dy = sample(4, 1, length, 2048 if mlp else n) * 1e-6

    def op(x, shift, scale, up, *down):
        if mlp:
            out = norm_act.replay_mlp(x, shift, scale, 1e-6, up, down[0])
            if out is not None:
                return out
        y = norm_act.checkpointed_prenorm_linear(x, shift, scale, up)
        return norm_act.checkpointed_gelu_linear(y, down[0]) if mlp else y

    ref, got, routes = _paired(op, inputs, [dy], compile_step=compiled)
    if length == 1025:
        assert not {"norm_replay", "block_replay", "projection_tw", "projection_direct_dw"}.intersection(routes)
    elif mlp:
        assert routes["block_replay"] == 1 and routes["projection_direct_dw"] == routes["projection_tw"] == 2
    else:
        assert routes["norm_replay"] == routes["projection_tw"] == 1
    for a, b in zip(ref, got, strict=True):
        assert mx.array_equal(a, b).item()
