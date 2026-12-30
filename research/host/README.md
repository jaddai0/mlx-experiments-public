# Host code

These are implementation excerpts from the local MFLUX and ComfyUI forks. They depend on model classes, utility functions and worker state outside this distribution. They document placement and fallbacks. Copying them into an arbitrary ComfyUI installation can break inference.

- [Worker decisions](comfy_moss.py) record the C12 launch checks. The worker tests weights, shapes, MLX and the installed Steel headers before substitution. Use a fresh conditioning cache per request. Later local routing also enabled C14 and C16. The measured comparison here is C12 only.
- [Adapter folding](inference_fold.py) prepares a private inference copy. Changing an adapter, its strength, precision or stack order invalidates the copy.
- [Decoder](flux_inference.py), [attention projection](attention_projection.py) and [module view](module_view.py) show how the VAE reads weights without globally changing precision. Convolutions and linear weights can run in half precision while norms retain their affine parameters. Keep the model's tiling and fallback policy.
- [Regional training](regions/) records region and field handling. Selecting fewer positions saves memory. The model still needs the original positions and enough supervised signal. The patch selector itself is available in [the installable package](../../src/mlx_experiments/training/).

The worker source reflects the December 27 experiment. The main kernel tree includes a December 29 fix for very large VAE dispatches. A flattened grid can exceed the MLX per-axis limit of 2³¹. The updated dispatch separates row and column. A large-image grid correction is separate from the 1024² comparison.
