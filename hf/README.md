# Four MLX kernels for Apple silicon

The packages below load locally with Hugging Face's `kernels` library. Kernel publishing access on the Hub is under review. Each directory includes a working example, Python and Metal source, a function index, file digests and a copy of the [MITNC-1.0 terms](../LICENSE).

| Package | What to check first |
| --- | --- |
| [Fused AdamW and EMA](mlx-fused-adamw-ema/) | Does optimizer state advance exactly once even on fallback? |
| [LoRA merge](mlx-lora-merge/) | Do both the tile shape and the rounding order fit your weights? |
| [QK normalization and RoPE](mlx-qk-norm-rope/) | Does the table store sine and cosine in the expected order? |
| [MOSS Image](mlx-moss-image/) | **This path changes images.** Compare the [matched crops and measurements](../research/moss/) before enabling it. |

## Load from a clone

Start in the repository root with Python 3.12, MLX 0.32.5 and kernels 0.19.3. [Install and test](../README.md#try-the-code) in an isolated environment. Read the code first. The loader executes Python from the selected directory and MLX compiles the Metal shaders on demand.

```sh
python scripts/smoke.py hf
```

Each package page has its own small example. None requires a model download. The local loader grants trust only for that call. The optional Hub snippets require a separately published version.

## Reproduce the packages

The authoritative implementations live in [src](../src/mlx_experiments/). Edit those files and the individual package cards. Generate a fresh directory and compare it with this checkout. The test checks every exported file including the licenses and crops. It needs no GPU.

```sh
python scripts/build_hub.py build/comparison
python -m pytest -q tests/test_hub_export.py
```

Review the differences before replacing the generated files. The test also rebuilds in its own temporary directory. The loader metadata lists hashes for integrity. Anyone who can change the source can also change those hashes. Review the repository and pin a trusted commit.
