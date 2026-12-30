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
# Dense LoRA merge on Metal

A LoRA stores a weight change as two thin matrices. The kernel multiplies them and adds the result to a frozen weight in the same GPU dispatch. The larger the file read, the less the faster arithmetic matters to startup.

## What the measurements say

On an M3 Ultra the measured-bake path covered 258 trained rank-128 FLUX 3 projections, BF16 bases and FP32 factors. Six passes per method included cold and warm calls. All merged weights matched. Metal reduced merge time 69.32% versus the original and 59.34% versus batching. Charging the same 9.923 s of reading and attachment to each load leaves an estimated **4.73%** saving over batching. The retained-energy ratio differed in the eighth decimal place. The whole session took 3,028.46 s with 3,002.69 s in the queue. [Per-pass data](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/timings.json).

## Contract

For W[out,in], A[in,rank], B[rank,out], the update is W + scale × (AB)ᵀ. A partial reduction tile runs first to match the tested MLX Steel order. The frozen fold stops gradients. It supports FP16 or FP32 output, rows divisible by 64 and columns by 32. Saturation is optional for FP16. The separate measured bake accepts full 32 × 32 tiles and FP32 factors and returns two energy sums with the weight. It has a different rounding contract. Both fast paths require explicit opt-in. Handle None with the matching native path. No quantized-base support.

For a 1024² rank-17 frozen merge, first call rose from 1.159 to 2.827 ms. Warm median fell from 0.373 to 0.313 ms. [Ten alternating pairs on M3 Ultra](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/small-arrays.json).

## Try it

On Apple silicon with Python 3.12, install `mlx==0.32.5` and `kernels==0.19.3`. The Metal shaders compile at first use. Review the source before allowing this repository to execute code.

From the root of the [GitHub checkout](https://github.com/jaddai0/mlx-experiments-public), run the local example. No account, network access or model weights are required after installation.

```python
import mlx.core as mx
from pathlib import Path
from kernels import get_local_kernel

k = get_local_kernel(Path("hf/mlx-lora-merge").resolve(), backend="metal",
                     trust_remote_code=True)
import os
os.environ["MFLUX_LORA_MERGE"] = "1"
os.environ["MFLUX_LORA_BAKE_MERGE"] = "1"
w = mx.zeros((64, 96), mx.bfloat16)
a, b = mx.ones((96, 17)), mx.ones((17, 64))
fold = k.try_merge(w, a, b, 0.5, mx.float32, saturate=False)
bake = k.try_measured_bake(w, a, b, 0.5)
assert fold is not None and bake is not None
weight, energy = bake
mx.eval(fold, weight, energy)
assert mx.all(weight == 8.5).item()
```

Once the corresponding v1 release is available on the Hub, you can replace the local loader with this call. Review the published revision before granting trust.

```python
from kernels import get_kernel
k = get_kernel("jaddai/mlx-lora-merge", version=1, backend="metal",
               trust_remote_code=["jaddai/mlx-lora-merge"])
```

[Public source and tests](https://github.com/jaddai0/mlx-experiments-public) · [Build script](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/build_hub.py) · [License](https://github.com/jaddai0/mlx-experiments-public/blob/main/LICENSE)

MITNC-1.0 is a source-available, MIT-derived license. It excludes Anthropic, PBC and the parties defined in Section 2. Keep the notice and exclusion when redistributing. Upstream dependencies retain their own licenses.
