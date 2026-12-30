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
# Fused query and key normalization and rotation

Attention uses a query to find relevant keys. Their magnitudes and the positions they encode both matter. This kernel normalizes and rotates them while arranging the output for attention. It avoids writing each intermediate result to memory.

## Contract and limits

Input is [batch, length, heads × width]. Output is [batch, heads, length, width]. Use width 128 for the tested Metal path. MOSS uses a [1,L,128] table with sine followed by cosine. Anima uses rotation matrices. The norm-only layout supports different query and key lengths. The rotation table is constant for gradients. An analytic FP32 backward can differ from autodiff through intermediate BF16 casts. A separate inference entry point rounds products for MOSS. The export omits the trainer-only joint gradient optimization.

The local probe compares forward and reverse passes with MLX operations. It does not establish speed or convergence on a full model. Historical MOSS and Anima runs changed several kernels at once. See [the image comparison](https://github.com/jaddai0/mlx-experiments-public/tree/main/research/moss).

At 512 positions and 16 heads, the forward path took 87.058 ms on first use against 1.982 ms for direct MLX operations. Warm medians were 0.362 and 1.126 ms respectively. [Ten alternating pairs on M3 Ultra](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/small-arrays.json).

## Try it

On Apple silicon with Python 3.12, install `mlx==0.32.5` and `kernels==0.19.3`. The Metal shaders compile at first use. Review the source before allowing this repository to execute code.

From the root of the [GitHub checkout](https://github.com/jaddai0/mlx-experiments-public), run the local example. No account, network access or model weights are required after installation.

```python
import mlx.core as mx
from pathlib import Path
from kernels import get_local_kernel

k = get_local_kernel(Path("hf/mlx-qk-norm-rope").resolve(), backend="metal",
                     trust_remote_code=True)
ok, detail = k.probe()
assert ok, detail
x = mx.ones((1, 37, 256), mx.bfloat16)
w = mx.ones((128,), mx.bfloat16)
table = mx.concatenate([mx.zeros((1,37,64)), mx.ones((1,37,64))], axis=-1)
q, key = k.qk_norm_rope(x, x, w, w, table, heads=2, eps=1e-6)
mx.eval(q, key)
assert q.shape == (1, 2, 37, 128)
```

Once the corresponding v1 release is available on the Hub, you can replace the local loader with this call. Review the published revision before granting trust.

```python
from kernels import get_kernel
k = get_kernel("jaddai/mlx-qk-norm-rope", version=1, backend="metal",
               trust_remote_code=["jaddai/mlx-qk-norm-rope"])
```

[Public source and tests](https://github.com/jaddai0/mlx-experiments-public) · [Build script](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/build_hub.py) · [License](https://github.com/jaddai0/mlx-experiments-public/blob/main/LICENSE)

MITNC-1.0 is a source-available, MIT-derived license. It excludes Anthropic, PBC and the parties defined in Section 2. Keep the notice and exclusion when redistributing. Upstream dependencies retain their own licenses.
