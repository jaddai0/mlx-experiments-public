"""Guarded single-track MLX AdamW. The optional Metal suite requires an explicit GPU lease."""

import os
from functools import partial
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments import (
    adamw_donation as donation,
    fused_adamw as regular,
)


@pytest.fixture
def requested(monkeypatch):
    monkeypatch.setenv("MFLUX_ADAMW_DONATE", "1")
    monkeypatch.setattr(regular, "VARIANT", "precise")
    clear = donation._backend.cache_clear
    clear()
    yield
    clear()


def test_opt_in_and_device_checks(requested, monkeypatch):
    monkeypatch.setattr(donation, "_backend", lambda: pytest.fail("unexpected native probe"))
    with mx.stream(mx.cpu):
        assert "Metal" in donation.backend()[1]
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "unqualified GPU"})
    assert "M3 Ultra" in donation.backend()[1]
    monkeypatch.delenv("MFLUX_ADAMW_DONATE")
    assert donation.backend() == (None, None)


@pytest.mark.parametrize("failure", ["version", "missing", "probe"])
def test_unavailable_backend_is_cached(requested, monkeypatch, failure):
    calls = []

    def load(name):
        calls.append(name)
        if failure == "missing":
            raise ModuleNotFoundError("no extension")
        return object()

    def check(_):
        raise RuntimeError("rejected")

    monkeypatch.setattr(donation, "import_module", load)
    monkeypatch.setattr(donation, "version", lambda name: "0.32.4" if failure == "version" else "0.32.5")
    monkeypatch.setattr(donation, "_check", check)
    for _ in range(2):
        module, reason = donation._backend()
        assert module is None and reason
    assert calls == ([] if failure == "version" else ["_mflux_adamw"])


def test_ineligible_steps_leave_all_tensors_on_the_standard_path(requested, monkeypatch):
    monkeypatch.setattr(donation, "backend", lambda: pytest.fail("ineligible recipe reached Metal"))
    with mx.stream(mx.cpu):
        x = mx.ones((17,))
        half = x.astype(mx.float16)
        state = {"w": x}
        scales = (mx.array(0.5),)
        tracks = [(state, 0.25)]
        config = dict(
            names=["w"],
            m={},
            v={},
            betas=(0.9, 0.999),
            decay_to_base=None,
            masters=state,
            model_dtypes={"w": mx.bfloat16},
        )

        def select(g=state, s=scales, t=tracks, **changes):
            return donation.select(SimpleNamespace(**(config | changes)), g, s, t)

        standard = regular.adamw_update
        for s in [(), scales * 2, (0.5,), (half,), (x,), (mx.array(1),)]:
            assert select(s=s) is standard
        for t in [[], tracks * 2, [({}, 0.25)], [(state, float("nan"))], [({"w": half}, 0.25)]]:
            assert select(t=t) is standard
        for bad in [
            dict(betas=(0.4, 0.99)),
            dict(decay_to_base=object()),
            dict(m=state),
            dict(v=state, m={"w": x[1:]}),
            dict(model_dtypes={"w": mx.float16}),
            dict(masters={"w": half}),
            dict(g={"w": half}),
            dict(g={"w": x[1:]}),
        ]:
            assert select(**bad) is standard
        monkeypatch.setattr(regular, "VARIANT", "fast")
        assert select() is standard
        monkeypatch.setattr(regular, "VARIANT", "precise")
        monkeypatch.setattr(donation, "backend", lambda: (None, "no extension"))
        assert select() is standard
        monkeypatch.setattr(donation, "backend", lambda: (object(), None))
        assert select(m=state, v=state).func is donation._apply
        monkeypatch.delenv("MFLUX_ADAMW_DONATE")
        assert select() is standard


@pytest.fixture
def native(requested):
    if os.getenv("MFLUX_GPU_TESTS") != "1":
        pytest.skip("opt-in Metal tests")
    ext = pytest.importorskip("_mflux_adamw")
    module, reason = donation.backend()
    assert module is ext, reason
    return ext


def _bits(a):
    mx.eval(a)
    return np.asarray(a.reshape(-1).view(mx.uint8)).copy()


def _run(operands, fn, *, dtype=mx.bfloat16, weight=0.75):
    p, m, v, e, g = operands
    a, b, c, (d,), copy = fn(
        p,
        g,
        m,
        v,
        lr=1.13e-5,
        step=7,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        grad_scales=(mx.array(0.57),),
        tracks=[(e, weight)],
        model_dtype=dtype,
    )
    return [a, b, c, d, copy]


def _compare(out, expected):
    for got, ref in zip(out, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        np.testing.assert_array_equal(_bits(got), _bits(ref))


def _inputs():
    v = mx.arange(1, 482, dtype=mx.float32).reshape(13, 37) / 483
    inputs = [v - 0.5, v * 0.012, v * 0.055, v + 0.1, v * (-0.37)]
    mx.eval(inputs)
    mx.synchronize()
    return inputs


def test_every_retention_mask_and_read_order(native):
    for mask in range(16):
        inputs = _inputs()
        expected = _run(_inputs(), regular.adamw_update)
        mx.eval(expected)
        mx.synchronize()
        before = native.stats()[2]
        out = _run(inputs, partial(donation._apply, native))
        retained = [x for i, x in enumerate(inputs) if mask & (1 << i)]
        del inputs
        # Evaluating a single sibling must compute them all exactly once.
        mx.eval(out[4])
        mx.synchronize()
        assert native.stats()[2] - before == (4 - mask.bit_count()) * 481 * 4
        _compare(out, expected)
        _compare(retained, [x for i, x in enumerate(_inputs()) if mask & (1 << i)])
        _compare(out[::-1], expected[::-1])


@pytest.mark.parametrize(
    "case", ["lazy", "offset", "transpose", "broadcast", "stride", "gradient", "repeated", "external"]
)
def test_preserves_other_readers_and_backing_storage(native, case):
    def prepare():
        a = _inputs()
        if case == "lazy":
            return a, [x + 0.125 for x in a[:4]]
        if case == "gradient":
            a[4] = a[0]
        if case == "repeated":
            a[3] = a[1] = a[0]
        if case == "external":
            return a, [np.asarray(x) for x in a[:4]]
        if case in ("gradient", "repeated"):
            return a, []
        views = {
            "offset": lambda x: x[1:],
            "transpose": lambda x: x.T,
            "broadcast": lambda x: mx.broadcast_to(x[0], x.shape),
            "stride": lambda x: x[::2, 1::3],
        }
        v = [views[case](x) for x in a]
        mx.eval(v)
        mx.synchronize()
        return v, a

    ref, refs = prepare()
    expected = _run(ref, regular.adamw_update, dtype=mx.float32, weight=0.125)
    mx.eval(expected)
    inputs, reads = prepare()
    out = _run(inputs, partial(donation._apply, native), dtype=mx.float32, weight=0.125)
    del inputs
    mx.eval(out[2])
    _compare(out, expected)
    if case == "external":
        for x, y in zip(reads, refs, strict=True):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
    else:
        _compare(reads, refs)


def test_invalid_operands_fail_before_dispatch(native):
    vals = _inputs() + [mx.array(1.0)]
    before = native.stats()
    for args in [vals[:-1], vals[:5] + [vals[0]], [vals[0].T] + vals[1:], [vals[0].astype(mx.bfloat16)] + vals[1:]]:
        with pytest.raises(ValueError):
            native.update(args, [0.0] * 8, True, True)
    assert native.stats() == before
