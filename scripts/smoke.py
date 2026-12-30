"""Exercise every public entry point family on small arrays. No weights."""
import argparse
import os
from pathlib import Path

from kernels import get_local_kernel
import mlx.core as mx
import mlx.optimizers as optim


def run(load):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("Requires Metal")
    mx.random.seed(31)
    adam = load("mlx-fused-adamw-ema")
    a = optim.AdamW(1e-4, bias_correction=True)
    b = optim.AdamW(1e-4, bias_correction=True)
    p = {"w": mx.random.normal((27, 13))}
    g = {"w": mx.ones_like(p["w"])}
    a.init(p)
    b.init(p)
    got = adam.try_update(a, g, p, p.copy(), decay=0.9, max_norm=1.0)
    assert got is not None
    ref = b.apply_gradients(optim.clip_grad_norm(g, 1.0)[0], p)
    assert mx.array_equal(got.parameters["w"], ref["w"]).item()
    assert mx.allclose(got.ema["w"], .9*p["w"] + .1*ref["w"]).item()
    print("AdamW + EMA OK")
    merge = load("mlx-lora-merge")
    w = mx.zeros((64, 96), mx.bfloat16)
    u, v = mx.ones((96, 17)), mx.ones((17, 64))
    os.environ["MFLUX_LORA_MERGE"] = "1"
    os.environ["MFLUX_LORA_BAKE_MERGE"] = "1"
    y = merge.try_merge(w, u, v, .5, mx.float32, saturate=False)
    z, energy = merge.try_measured_bake(w, u, v, .5)
    assert mx.all(y == 8.5).item() and mx.all(z == 8.5).item()
    assert mx.all(mx.isfinite(energy)).item()
    print("LoRA fold + measured bake OK")
    qk = load("mlx-qk-norm-rope")
    ok, reason = qk.probe()
    assert ok, reason
    print("QK forward + VJP OK")
    moss = load("mlx-moss-image")
    x = mx.random.normal((1, 37, 256)).astype(mx.bfloat16)
    y = moss.situ(x)
    h, gate = mx.split(x.astype(mx.float32), 2, axis=-1)
    ref = (4 * mx.tanh(gate/4)) * mx.sigmoid(gate) * (25 * mx.tanh(h/25))
    assert mx.allclose(y.astype(mx.float32), ref, rtol=.03, atol=.02).item()
    wt = mx.eye(256, dtype=mx.bfloat16)
    assert mx.array_equal(moss.project(x, wt), x).item()
    shift = mx.zeros((1, 1, 256), mx.bfloat16)
    w = mx.ones((256,), mx.bfloat16)
    assert moss.supports_rms(x, w, shift, shift)
    n = moss.rms_modulate(x, w, shift, shift, eps=1e-6)
    assert mx.allclose(n, mx.fast.rms_norm(x, w, 1e-6), atol=.02).item()
    rotary = mx.concatenate([mx.zeros((1,37,64)), mx.ones((1,37,64))], -1).astype(mx.bfloat16)
    pair = moss.inference_qk(x, x, w[:128], w[:128], rotary, heads=2, eps=1e-6, round_products=True)
    assert pair is not None and pair[0].shape == (1,2,37,128)
    assert mx.array_equal(pair[0],pair[1]).item() and mx.isfinite(pair[0]).all().item()
    moss.upsample_conv._probe(mx.float16)
    ok, reason = moss.spatial_group_norm._probe_metal((128, 256), True, mx.float16)
    assert ok, reason
    print("MOSS SITU + projection + RMS + rounded QK + VAE probes OK")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="Root of locally generated Hub packages")
    args = parser.parse_args()
    run(lambda name: get_local_kernel((args.directory/name).resolve(), backend="metal", trust_remote_code=True))
