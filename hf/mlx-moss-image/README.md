---
license: other
license_name: mitnc-1.0
license_link: https://huggingface.co/kernels/jaddai/mlx-moss-image/blob/main/LICENSE
tags:
- kernels
- mlx
- metal
- apple-silicon
---
# MOSS Image inference kernels for MLX

**Warning. Identical seeds can produce different images.** These are research kernels from the ComfyUI MOSS Image path. The package exposes operations for an existing inference loop. It contains no checkpoint, sampler or ComfyUI installation.

The packed SITU gate reads [hidden, gate] pairs of halves. RMS modulation, query/key normalization and rotation retain selected BF16 rounding points. The dense projection uses the 32 × 64 × 16 tile with a single batch and BF16 weights. The package also includes spatial normalization, upsampling and downsampling modules. Check shapes and device support before replacing any host operation. Keep the native path for exact replay. The guide below reports the combined worker effect.

In isolation, packed SITU cost 44.010 ms on first use against 1.367 ms for direct operations. Warm medians were 0.316 and 0.327 ms respectively. That margin is small. [Ten alternating pairs on M3 Ultra](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/small-arrays.json).

## Try it

On Apple silicon with Python 3.12, install `mlx==0.32.5` and `kernels==0.19.3`. The Metal shaders compile at first use. Review the source before allowing this repository to execute code.

```python
import mlx.core as mx
from kernels import get_kernel
k = get_kernel("jaddai/mlx-moss-image", version=1, backend="metal",
               trust_remote_code=["jaddai/mlx-moss-image"])
x = mx.ones((1, 37, 256), mx.bfloat16)
hidden = k.situ(x)
out = k.project(hidden, mx.eye(128, dtype=mx.bfloat16))
mx.eval(out)
assert out.shape == (1, 37, 128)
```

[Public source and tests](https://github.com/jaddai0/mlx-experiments-public) · [Build script](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/build_hub.py) · [License](https://huggingface.co/kernels/jaddai/mlx-moss-image/blob/main/LICENSE)

MITNC-1.0 is a source-available, MIT-derived license. It excludes Anthropic, PBC and the parties defined in Section 2. Keep the notice and exclusion when redistributing. Upstream dependencies retain their own licenses.

## MOSS Image in ComfyUI

**Warning. The optimized path changes the image, even with the same seed.** Keep the original worker settings for a pixel-exact replay. Save the checkpoint, adapter order, precision, sampler and kernel choices with the seed.

### What you can see

The boat holds its place. Look at the narrow bands of light across the water. A small change in brightness can touch most of a picture while leaving the scene easy to recognize. The four-step portrait tells a different story. Follow the strands of hair against the orange sky, then the tip of the collar.

Each row shows a matched 224 × 224 crop and a grayscale error map. Black means the RGB values agree. For each pixel, the map shows the largest absolute channel difference multiplied by 16, capped at white. The map exaggerates small differences. The two color images preserve the original samples.

| Run | Before | Optimized | Difference ×16 |
| --- | --- | --- | --- |
| Raw · 50 steps | ![Raw water before](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/raw-before.png) | ![Raw water after](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/raw-after.png) | ![Raw error](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/raw-difference.png) |
| EMA · 50 steps | ![EMA water before](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/ema-before.png) | ![EMA water after](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/ema-after.png) | ![EMA error](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/ema-difference.png) |
| EMA · two adapters · 4 steps | ![Hair and collar before](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/stack-before.png) | ![Hair and collar after](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/stack-after.png) | ![Portrait error](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/stack-difference.png) |

Selection favors differences. We searched a 16-pixel grid and picked the crop with the highest mean absolute RGB error in each pair. Upper-left coordinates in pixels are (640,528), (608,432) and (560,352). All numbers below use **full frames**. Pixel counts include any change in any channel.

| Pair | Pixels changed of 1,048,576 | Mean absolute channel error on 0–255 | 99th percentile | Maximum | Active worker seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 732,594 | 0.396 | 2 | 14 | 213.63 → 196.42 |
| Raw repeat | 732,594 | 0.396 | 2 | 14 | 217.26 → 199.08 |
| EMA | 723,139 | 0.388 | 2 | 16 | 213.92 → 193.42 |
| EMA with adapters | 987,404 | 2.201 | 18 | 115 | 26.95 → 24.42 |

Raw uses the current weights. EMA uses a moving average of weights. Compare across each row. The different boats across rows come from different checkpoints. Two fresh Raw comparisons reproduced the same RGB bytes within each setting. There is one EMA pair. No preference test was run.

### What changed inside the model?

The model refines a grid of image tokens, small pieces of a developing picture. Each feed-forward channel can respond more strongly at one piece than at the others. We kept the strongest response and where it occurred. Sometimes two places are nearly tied. A slight arithmetic change can make the other one win. The new winner alone cannot tell us how much the picture will change.

Only the **four-step adapter pair** has matched internal recordings. Across 42 blocks and 8,192 channels per block, each record retains the signed largest absolute SITU response over image tokens, sampling steps and guidance branches. Values were stored in FP16. Locations encode the 64 × 64 token, branch and step. Both captures passed their checksums and matched their RGB hashes.

| Observation | Channels of 344,064 |
| --- | ---: |
| Different stored signed peak | 319,256 |
| Different winning spatial token | 92,056 (26.8%) |
| Different winning guidance branch | 73,057 (21.2%) |
| Different winning step | 26,884 (7.8%) |
| Opposite signs at the winning peaks | 11,377 (3.3%) |

These sets overlap. Block 35, counting from zero, had the most token switches, 2,876 of 8,192. Mean absolute peak changed from 1.603 to 1.611. The mean absolute difference between paired peak magnitudes was 0.0756. A sign change can involve two different locations. A peak map discards the other responses, the runner-up and its margin. It cannot measure how many individual activations changed or identify a neuron responsible for a strand of hair.

**Plausible mechanism.** A dense matrix product can sum terms in a different order. Folding adapters into FP16 weights changes rounding before the next projection. RMS normalization rescales a whole vector. Query and key rotation feeds the attention scores, where a small change can redistribute attention between nearly tied tokens. The SITU gate multiplies a bounded hidden value by a nonlinear function of the gate. Each denoising step consumes the previous result. Later steps can carry those differences forward. The FP16 decoder can add pixel differences after the last step. It cannot explain a change measured upstream of the decoder.

The recordings show a change in which responses dominate. They do not establish a cause. The two adapter runs changed the projection path, folding, fused arithmetic and decoder together. The harbor runs had no adapters and no peak recording. Never transfer the 26.8% figure to them. To isolate the decoder, replay a fixed final latent through both decoders. Then hold the decoder and adapters fixed and switch one projection, normalization, rotation or activation at a time. Capture the first divergent tensor and the top two margins per channel.

### Protocol and limitations

- December 27, 2026. M3 Ultra, MLX 0.32.5, MOSS Image Base C12 BF16, 1024², batch one, seed 147, guidance 2.5. The negative branch skips block 22. No prompt edits within a pair.
- Harbor prompt — “A beautiful sunset over a harbor with a single fishing boat. Warm light catches the wooden hull and ripples on the water. A stone lighthouse stands on the far shore.”
- Four-step diagnostic — same harbor prompt after “Maeve, an adult adventurer carrying a brass telescope, looks out at a beautiful sunset over a harbor with a single fishing boat.” replaces the first sentence. Two adapters at 0.75 and 0.90. Standard bake changed to FP16 folding on 252 projections. One short run cannot establish a typical difference or an upper bound.
- Before used cached conditioning and native decoding. The optimized worker used the rounded BF16 path, optimized projections and fast decoding. Each 50-step optimized render counted 4,150 QK, 8,300 modulation and 4,150 SITU calls. The short run recorded 332, 664 and 332.
- Active seconds include model preparation, first step, sampling, decoding, PNG write and worker cleanup. They exclude process launch and shared-GPU pauses. The main two-image processes took 1,032.00 and 2,699.17 s elapsed, with 603.17 and 2,308.15 s of waiting. Repeat processes took 2,559.36 and 1,457.08 s. The short processes took 31.10 and 35.57 s. Wall time did not consistently improve.
- This is an observation of a specific worker, not a prediction for an individual kernel. The historical worker is represented by [its routing and projection code](https://github.com/jaddai0/mlx-experiments-public/blob/main/research/host/comfy_moss.py). The public VAE kernels include a later grid-indexing repair for large images. The timings predate that repair. Model weights, full frames, adapter files and per-channel traces are not included.

[Full-frame metrics, timing boundaries, crop coordinates, RGB hashes and all 42 block summaries](https://huggingface.co/kernels/jaddai/mlx-moss-image/resolve/main/evidence/measurements.json) · [Check the crops](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/check_evidence.py) · [Compare your own paired captures](https://github.com/jaddai0/mlx-experiments-public/blob/main/scripts/compare_peaks.py)
