# MLX experiments

A working research notebook by Dustin Painter. Can a Mac train and run these models faster? What changes when it does?

On one M3 Ultra, a CPU/GPU split made two matrix operations 9.1% faster. It made the Anima trainer 7.4% slower. I kept the [implementation](src/mlx_experiments/cpu_split.py) and the [failed result](research/README.md#79--faster-arithmetic-slower-training) together. This repository takes the same approach to inference, training, vision and speech.

**Start with the [experiments and failures](research/README.md) or the [MOSS image comparison](research/moss/).** The code ranges from tested kernels to historical prototypes. This is a public selection of project work. It excludes upstream source trees, private history, model weights and raw session files. AI coding assistants contributed implementation, tests and analysis. The work includes mistakes and corrections.

## MOSS Image changes the output

The seed fixes the starting noise. It cannot fix the arithmetic in the next 50 steps. On the Raw harbor image, switching paths changed 732,594 pixels. Most differences were tiny. In a separate four-step test with two adapters, strands of hair changed against the sky.

| Standard | Optimized | Largest channel difference ×16 |
| --- | --- | --- |
| ![Standard portrait crop](research/moss/stack-before.png) | ![Optimized portrait crop](research/moss/stack-after.png) | ![Amplified error map](research/moss/stack-difference.png) |

These are the highest-error 224-pixel windows on a regular grid. The [full comparison](research/moss/) includes Raw and EMA crops, wall time, 42 blocks of activation measurements and alternative explanations. Folding, projections, fused arithmetic and the decoder changed together. No single kernel gets credit for the gain or blame for the differences.

## Four packages for Apple silicon

The [four packages](hf/) work directly from this checkout. Hugging Face is reviewing kernel publishing access. Use the local examples until a release is available there.

| Package | What it does | Main limit |
| --- | --- | --- |
| [AdamW + EMA](hf/mlx-fused-adamw-ema/) | Clips gradients and updates weights, moments and a moving average. | Slower on the small test below. Needs supported initialized state. |
| [LoRA merge](hf/mlx-lora-merge/) | Adds a low-rank correction while the matrix result is still in registers. | Dense tiled weights only. Check both rounding order and read time. |
| [QK normalization and RoPE](hf/mlx-qk-norm-rope/) | Rescales and rotates queries and keys before attention. | The analytic backward differs from differentiating through rounded intermediates. |
| [MOSS Image](hf/mlx-moss-image/) | Exposes SITU, modulation, rotary, projection and VAE operations used by the image worker. | Output changes. A host still supplies the model and sampling loop. |

### A small test that cuts both ways

Warm median milliseconds for ten alternating pairs on December 30, 2026. Each row compares the same arrays. First call includes shader preparation when required. The first arm is the direct MLX expression. The second is the candidate. [All samples](research/small-arrays.json) · [Script](scripts/benchmark.py)

| Operation | First call, ms | Warm median, ms |
| --- | ---: | ---: |
| AdamW, one 1024² tensor, including optimizer initialization | 3.847 → 9.944 | 0.851 → 1.141 |
| Frozen FP32 merge, rank 17 | 1.159 → 2.827 | 0.373 → 0.313 |
| QK forward, 512 positions, 16 heads | 1.982 → 87.058 | 1.126 → 0.362 |
| Packed SITU | 1.367 → 44.010 | 0.327 → 0.316 |

All four first-output comparisons had zero maximum absolute error on these inputs. This includes the AdamW weights, moving average and both moments. It says little about an entire denoising trajectory. The first call lost in every row. SITU's warm margin is small. The script took 0.288 s in-process including 0.067 s setup, excluding interpreter launch and device admission. No end-to-end speed follows from this test.

For a different scale, replaying the stored Anima optimizer state with controlled gradients averaged 279.32 ms stock, 127.55 compiled and 103.75 fused. The same three MOSS times were 503.44, 314.96 and 296.44 ms. Each comparison used 14 warm pairs. Those logs disagree on elapsed time and waiting. Only the timed calls are comparable. In the FLUX 3 bake test the 59.34% reduction in merge time over batching fell to an estimated 4.73% once the common read and attachment cost was charged to each load. [Replay measurements](research/timings.json)

## Try the code

Use Python 3.12 on an Apple silicon Mac. The tested version is MLX 0.32.5. Several kernels read Steel headers from that wheel at runtime. A different wheel can change dispatch, arithmetic or header layout. No checkpoint download is needed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/check_evidence.py
python scripts/build_hub.py build/kernels
python scripts/smoke.py hf
python -m pytest --metal -q tests/test_adamw_ema.py tests/test_lora_merge.py tests/test_spatial_group_norm.py tests/test_downsample_conv.py
python scripts/benchmark.py
```

Use an idle GPU for the last three commands. The build script requires a fresh destination. It creates self-contained JIT packages with digests and a function index. It does not upload them. The smoke test loads the checked-in [packages](hf/) locally. Inspect the files before running them. Record the full Git commit for exact reproduction.

The December 30 CPU-default run passed 254 checks and skipped 168. The separate focused Metal run passed 158. The two selections overlap. Optional training paths, other Apple chips, current third-party host integrations and full model training are outside that verification.

## What lives here

- [MLX implementations](src/mlx_experiments/) include tiled matrix products, several backward passes, precision experiments and patch sampling. Some routines assume the original caller validated dimensions. Start with the four bounded examples.
- [Optional C++ experiments](native/) cover buffer reuse and a CPU row split. They are separate from the Python install. They were not rebuilt for this snapshot.
- [Host code](research/host/) shows where the kernels ran. [Earlier prototypes](research/prototypes/) preserve alternatives for expert routing, vision and batching. They have separate dependencies.
- [The register](research/studies.json) covers 24 diagnostic records, including 35 rejected checks and two pending checks. The [lab notes](research/) explain them in plain language and in technical terms. Read the [failure reports](research/failures.md) and [21 training summaries](research/diagnostics/) for additional cases, including a vision benchmark that lost its picture and ten faster variants that failed numerical checks. This is a bounded record. It cannot recover every unlogged failure.
- [How to contribute](CONTRIBUTING.md) describes one main branch, short-lived changes and evidence for a new experiment.

## License and provenance

The [MIT + NO CLAUDE License, MITNC-1.0](LICENSE) applies to this project's original work and the same terms accompany each Hub package. It excludes Anthropic, PBC and the parties in Section 2. This is source-available software. See [notices](NOTICE.md) for the template, dependency rights and the publication boundary.
