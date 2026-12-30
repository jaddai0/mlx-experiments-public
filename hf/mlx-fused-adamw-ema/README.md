---
license: other
license_name: mitnc-1.0
license_link: https://github.com/jaddai0/mlx-experiments-public/blob/main/LICENSE
tags:
- kernels
- mlx
- metal
- apple-silicon
---
# Fused gradient clipping, AdamW and EMA

An optimizer updates the model and keeps a smoother copy of it. This code reduces how often those values travel to memory. It helps most when an update spends much of its time moving arrays.

## What the measurements say

On an M3 Ultra, 14 paired warm update replays used real step-four adapter states with controlled gradients. Stock, compiled and fused means were 279.32, 127.55 and 103.75 ms for Anima rank 256. MOSS rank 512 gave 503.44, 314.96 and 296.44 ms. The MOSS margin shrinks from 41.1% against stock to 5.9% against compiled MLX. Clipped and unclipped checks matched parameters, both moments and EMA exactly on these fixtures. An independent Ideogram restart check matched 1,914 of 1,914 tensors.

These are optimizer timings. A forward pass and backward pass can dwarf the saving. The queue totals and timestamp spans in the two old replay logs disagree. Neither gives a reliable whole-job speed comparison. See [paired values and clock fields](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/timings.json).

## Contract

Use initialized MLX AdamW, FP32 weights and a matching flat shadow dictionary. Pass a gradient tree and flat parameter paths. The caller owns the learning rate, finite-gradient checks and EMA schedule. A supported update advances optimizer state and returns new parameters and EMA together. Install both. An unsupported call returns None without advancing the step. Keep a stock fallback. A skipped update must not change the schedule.

A smaller case lost. With one 1024² tensor and optimizer initialization in each call, warm median time rose from 0.851 to 1.141 ms. [Ten alternating pairs on M3 Ultra](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/small-arrays.json).

## Try it

On Apple silicon with Python 3.12, install `mlx==0.32.5` and `kernels==0.19.3`. The Metal shaders compile at first use. Review the source before allowing this repository to execute code.

From the root of the [GitHub checkout](https://github.com/jaddai0/mlx-experiments-public), run the local example. No account, network access or model weights are required after installation.

```python
import mlx.core as mx
from pathlib import Path
from kernels import get_local_kernel

k = get_local_kernel(Path("hf/mlx-fused-adamw-ema").resolve(), backend="metal",
                     trust_remote_code=True)
import mlx.optimizers as optim
p = {"w": mx.ones((64, 64))}
shadow = p.copy()
opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
opt.init(p)
result = k.try_update(opt, {"w": mx.ones_like(p["w"])}, p, shadow,
                      decay=0.99, max_norm=1.0)
if result is None:
    raise RuntimeError("Use the ordinary optimizer on these tensors")
p, shadow = result.parameters, result.ema
mx.eval(p, shadow)
```

Once the corresponding v1 release is available on the Hub, you can replace the local loader with this call. Review the published revision before granting trust.

```python
from kernels import get_kernel
k = get_kernel("jaddai/mlx-fused-adamw-ema", version=1, backend="metal",
               trust_remote_code=["jaddai/mlx-fused-adamw-ema"])
```

[Public source and tests](https://github.com/jaddai0/mlx-experiments-public) · [Build script](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/build_hub.py) · [License](https://github.com/jaddai0/mlx-experiments-public/blob/main/LICENSE)

MITNC-1.0 is a source-available, MIT-derived license. It excludes Anthropic, PBC and the parties defined in Section 2. Keep the notice and exclusion when redistributing. Upstream dependencies retain their own licenses.
