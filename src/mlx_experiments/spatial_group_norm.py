"""GroupNorm for large NHWC image activations, with contiguous groups of channels as in PyTorch.

For frozen VAEs and reverse-mode differentiation. Forward-mode and vmap of the
Metal primitive are unsupported. Configure a private model before compiling it.
"""

from functools import lru_cache, partial

import mlx.core as mx
from mlx import nn

# One simdgroup spans every channel in a pixel. Eight collaborate on a spatial strip.
# Local estimates use offsets from the first value to stabilize low-contrast strips.
_MOMENTS = """
    const uint lane = thread_position_in_threadgroup.x & 31;
    const uint sub = thread_position_in_threadgroup.x >> 5;
    const size_t tile = threadgroup_position_in_grid.x;
    const size_t start = ((tile * 64 + sub) * 32 + lane) * W;
    float s = 0.0f, ss = 0.0f;
    float a = float(x[start]);
    for(int i = 0; i < 8; ++i) {
        for (int k=0;k<W;++k) {
            float u = float(x[start + i * 8 * 32 * W + k]) - a;
            s += u;
            ss += u * u;
        }
    }
    float delta = s / float(8 * W);
    float mean = a + delta;
    float var = max(0.0f, ss / float(8 * W) - delta*delta);
    threadgroup float means[256];
    threadgroup float vars[256];
    means[sub*32 + lane] = mean;
    vars[sub*32 + lane] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub == 0) {
        float base = means[lane], shift = 0.0f;
        for (int i=0;i<8;++i) shift += means[i*32+lane] - base;
        shift *= 0.125f;
        float moment = 0.0f;
        for (int i=0;i<8;++i) {
            float diff = (means[i*32+lane] - base) - shift;
            moment += vars[i*32+lane]+diff*diff;
        }
        mu[tile*32+lane] = base + shift;
        variance[tile*32+lane] = moment * 0.125f;
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="vae_spatial_moments",
        input_names=["x"],
        output_names=["mu", "variance"],
        source=_MOMENTS,
        ensure_row_contiguous=True,
    )


@mx.custom_function
def _strip_stats(x: mx.array) -> tuple[mx.array, mx.array]:
    batch, pixels, channels = x.shape
    shape = (batch, pixels // 64, 32)
    mean, variance = _kernel()(
        inputs=[x],
        template=[("W", channels // 32)],
        grid=(batch * shape[1] * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    return mean, variance


def _strip_stats_vjp(primals, cotangents, outputs):
    x = primals[0] if isinstance(primals, (list, tuple)) else primals
    mean, _ = outputs
    dmean, dvar = cotangents
    grouped = x.reshape(x.shape[0], -1, 64, 32, x.shape[-1] // 32)
    centered = grouped - mean[:, :, None, :, None]
    dx = dmean[:, :, None, :, None] + 2 * centered * dvar[:, :, None, :, None]
    return (dx / (64 * grouped.shape[-1])).reshape(x.shape).astype(x.dtype)


_strip_stats.vjp(_strip_stats_vjp)


def _normalize(x: mx.array, eps: float) -> mx.array:
    batch, channels = x.shape[0], x.shape[-1]
    flat = x.reshape(batch, -1, channels)
    means, variances = _strip_stats(flat)
    # Avoid summing a large constant offset once for each strip in a nearly flat image.
    origin = mx.stop_gradient(means[:, :1])
    local = means - origin
    shift = mx.mean(local, axis=1, keepdims=True)
    # Total variance includes the variance *between* strips. Never normalize each tile independently.
    variance = mx.mean(variances + mx.square(local - shift), axis=1, keepdims=True)
    grouped = flat.reshape(batch, -1, 32, channels // 32)
    result = (grouped - origin[..., None] - shift[..., None]) * mx.rsqrt(variance + eps)[..., None]
    return result.reshape(x.shape)


_WIDTHS = (96, 128, 192, 256, 384, 512, 1024)


@lru_cache(maxsize=1)
def _activation_kernel():
    # Keep the two mean terms separate. Folding (x - mean) into x*a + b
    # loses the bias on nearly constant inputs with a large DC offset.
    return mx.fast.metal_kernel(
        name="vae_spatial_affine_silu",
        input_names=["x", "origin", "shift", "inv", "weight", "bias"],
        output_names=["out"],
        ensure_row_contiguous=True,
        source="""
            // One axis per dimension: MLX refuses a grid axis of 2^31 or more.
            uint c = thread_position_in_grid.x % C;
            uint col = thread_position_in_grid.x / C;
            uint row = thread_position_in_grid.y;
            uint batch = thread_position_in_grid.z;
            uint g = batch * 32 + c / (C / 32);
            size_t index = ((size_t(batch) * x_shape[1] + row) * x_shape[2] + col) * C + c;
            float z = (float(x[index]) - origin[g] - shift[g]) * inv[g];
            T v = T(z * float(weight[c]) + float(bias[c]));
            auto p = 1 / (1 + metal::precise::exp(metal::abs(v)));
            T s = T((v < 0) ? p : 1 - p);
            T value = T(v * s);
            if constexpr (REFLECT) {
                // A reflected edge repeats the second or penultimate pixel.
                // Write the corners here too, without a second activation pass.
                uint h = x_shape[1], w = x_shape[2];
                size_t base = size_t(batch) * (h + 2);
                size_t dst = (base + row + 1) * (w + 2);
                out[(dst + col + 1) * C + c] = value;
                if (col == 1) out[dst * C + c] = value;
                if (col == w - 2) out[(dst + w + 1) * C + c] = value;
                // A fused input has at least four rows, so at most one
                // extra row is written by this thread.
                if (row == 1 || row == h - 2) {
                    dst = (base + (row == 1 ? 0 : h + 1)) * (w + 2);
                    out[(dst + col + 1) * C + c] = value;
                    if (col == 1) out[dst * C + c] = value;
                    if (col == w - 2) out[(dst + w + 1) * C + c] = value;
                }
            } else {
                out[index] = value;
            }
        """,
    )


@partial(mx.compile, shapeless=True)
def _reduce_stats(means, variances, eps, origin):
    local = means - origin
    shift = mx.mean(local, axis=1, keepdims=True)
    var = mx.mean(variances + mx.square(local - shift), axis=1, keepdims=True)
    return shift, mx.rsqrt(var + eps)


def _reflect_one(x):
    padded = mx.concatenate((x[:, 1:2], x, x[:, -2:-1]), axis=1)
    return mx.concatenate((padded[:, :, 1:2], padded, padded[:, :, -2:-1]), axis=2)


def _activate(x, origin, shift, inv, weight, bias, *, reflect):
    batch, height, width, channels = x.shape
    shape = (batch, height + 2, width + 2, channels) if reflect else x.shape
    return _activation_kernel()(
        inputs=[x, origin, shift, inv, weight, bias],
        template=[("T", x.dtype), ("C", channels), ("REFLECT", reflect)],
        grid=(width * channels, height, batch),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )[0]


def _apply_silu_vjp(primals, cotangents, outputs, *, reflect):
    # Reconstruct only on the backward pass. Let MLX handle the reductions
    # for broadcast scale and bias, and the SiLU derivative in the model dtype.
    def expression(x, origin, shift, inv, weight, bias):
        batch, _, _, channels = x.shape
        grouped = x.astype(mx.float32).reshape(batch, -1, 32, channels // 32)
        normalized = (grouped - origin[..., None] - shift[..., None]) * inv[..., None]
        y = nn.silu((normalized.reshape(x.shape) * weight + bias).astype(x.dtype))
        return _reflect_one(y) if reflect else y

    return tuple(mx.vjp(expression, list(primals), [cotangents])[1])


_apply_silu = mx.custom_function(partial(_activate, reflect=False))
_apply_silu.vjp(partial(_apply_silu_vjp, reflect=False))
_apply_reflected_silu = mx.custom_function(partial(_activate, reflect=True))
_apply_reflected_silu.vjp(partial(_apply_silu_vjp, reflect=True))


def norm_silu(norm: nn.GroupNorm, x: mx.array, dtype: mx.Dtype, *, reflect: bool = False) -> mx.array:
    """Optionally mirror one pixel on all sides after the activation (NHWC)."""
    if reflect and (x.ndim != 4 or min(x.shape[1:3]) < 2):
        raise ValueError("Reflection requires at least two pixels along each spatial axis")
    if not (
        isinstance(norm, SpatialGroupNorm)
        and norm.fuse_silu
        and x.dtype == dtype
        and str(dtype) == getattr(norm, "_activation_dtype_name", str(mx.bfloat16))
        and dtype in (mx.float16, mx.bfloat16, mx.float32)
        and norm.pytorch_compatible
        and "weight" in norm
        and norm.weight.shape == norm.bias.shape == (norm.dims,)
        and norm.weight.dtype in (mx.float32, mx.bfloat16, mx.float16)
        and norm.bias.dtype in (mx.float32, mx.bfloat16, mx.float16)
        and norm.supports_layout(x)
        and (not reflect or x.shape[1] >= 4)
    ):
        y = nn.silu(norm(x.astype(mx.float32)).astype(dtype))
        return _reflect_one(y) if reflect else y
    norm._silu_traces = norm.silu_traces + 1
    norm._metal_traces = norm.metal_traces + 1
    means, variances = _strip_stats(x.reshape(x.shape[0], -1, x.shape[-1]))
    origin = mx.stop_gradient(means[:, :1])
    shift, inv = _reduce_stats(means, variances, mx.array(norm.eps, mx.float32), origin)
    activate = _apply_reflected_silu if reflect else _apply_silu
    return activate(x, origin, shift, inv, norm.weight, norm.bias)


class SpatialGroupNorm(nn.GroupNorm):
    # Count graph traces rather than invocations. Compiled repeats do not execute Python.
    @property
    def metal_traces(self) -> int:
        return getattr(self, "_metal_traces", 0)

    @property
    def native_traces(self) -> int:
        return getattr(self, "_native_traces", 0)

    @property
    def silu_traces(self) -> int:
        return getattr(self, "_silu_traces", 0)

    @property
    def fuse_silu(self) -> bool:
        return getattr(self, "_fuse_silu", False)

    def supports_layout(self, x: mx.array) -> bool:
        return (
            x.ndim == 4
            and self.num_groups == 32
            and self.dims in _WIDTHS
            and x.shape[-1] == self.dims
            and 0 < x.size < 2**32
            and (x.shape[1] * x.shape[2]) % 64 == 0
            and mx.default_device() == mx.gpu
        )

    def _pytorch_compatible_group_norm(self, x: mx.array) -> mx.array:
        if x.dtype != mx.float32 or not self.supports_layout(x):
            self._native_traces = self.native_traces + 1
            return super()._pytorch_compatible_group_norm(x)
        self._metal_traces = self.metal_traces + 1
        return _normalize(x, self.eps)


@lru_cache(maxsize=16)
def _verify_dispatch(widths: tuple[int, ...], fuse_silu: bool, activation_dtype: mx.Dtype = mx.bfloat16) -> None:
    for channels in widths:
        layer = SpatialGroupNorm(32, channels, affine=False, pytorch_compatible=True)
        x = mx.random.normal((2, 8, 16, channels), key=mx.random.key(channels))
        target = nn.GroupNorm(32, channels, affine=False, pytorch_compatible=True)(x)
        error = mx.max(mx.abs(layer(x) - target)).item()
        constant = mx.max(mx.abs(layer(mx.full(x.shape, 10.1)))).item()
        if layer.metal_traces != 2 or not error <= 1e-4 or constant != 0:
            raise ValueError(f"spatial GroupNorm probe failed for {channels} channels ({error=}, {constant=})")
        if fuse_silu:
            fused = SpatialGroupNorm(32, channels, pytorch_compatible=True)
            fused._fuse_silu = True
            fused._activation_dtype_name = str(activation_dtype)
            z = x.astype(activation_dtype)
            actual = norm_silu(fused, z, z.dtype)
            expected = nn.silu(fused(z.astype(mx.float32)).astype(z.dtype))
            if not fused.silu_traces or not mx.allclose(actual, expected, rtol=0.02, atol=0.01).item():
                raise ValueError(f"spatial SiLU probe failed for {channels} channels")


def _probe_metal(
    widths: tuple[int, ...], fuse_silu: bool, activation_dtype: mx.Dtype = mx.bfloat16
) -> tuple[bool, str | None]:
    try:
        _verify_dispatch(widths, fuse_silu, activation_dtype)  # cache success only, so transient failures are retryable
    except (RuntimeError, ValueError, OSError) as exc:
        return False, str(exc)
    return True, None


def configure(
    model: nn.Module, enabled: bool, *, fuse_silu: bool = False, activation_dtype: mx.Dtype = mx.bfloat16
) -> tuple[int, str | None]:
    """Configure a private model before compilation. Rebuild compiled callers after changing modes."""
    layers = [
        layer
        for _, layer in model.named_modules()
        if type(layer) in (nn.GroupNorm, SpatialGroupNorm)
        and layer.pytorch_compatible
        and layer.num_groups == 32
        and layer.dims in _WIDTHS
    ]
    reason = None
    if enabled:
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            enabled, reason = False, "Metal GPU required"
        elif not layers:
            enabled, reason = False, "no compatible GroupNorm layers"
        else:
            widths = tuple(sorted({layer.dims for layer in layers}))
            if activation_dtype not in (mx.float16, mx.bfloat16, mx.float32):
                enabled, reason = False, "unsupported activation dtype"
            else:
                enabled, reason = _probe_metal(widths, fuse_silu, activation_dtype)
    for layer in layers:
        # Change just this instance's reduction. Preserve its parameters, affine logic and frozen state.
        layer.__class__ = SpatialGroupNorm if enabled else nn.GroupNorm
        if enabled:
            layer._metal_traces = layer._native_traces = layer._silu_traces = 0
            layer._fuse_silu = fuse_silu
            # MLX dtype objects cannot be deep-copied with an inference model.
            layer._activation_dtype_name = str(activation_dtype)
    return len(layers) if enabled else 0, reason
