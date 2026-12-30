"""Run nearest 2x followed by a padded 3x3 convolution on the low-resolution grid.

Pack taps from the live weight so adapter changes, parameter replacement and
reverse-mode derivatives keep working. No trainable or exported state is added.
"""

from functools import lru_cache

import mlx.core as mx
from mlx import nn


def pack(weight: mx.array) -> mx.array:
    # At even coordinates the three taps see [previous, here, here].
    # At odd coordinates they see [here, here, next]. Combine duplicate
    # inputs over each axis in FP32 before casting back to the VAE dtype.
    w = weight.astype(mx.float32)
    taps = (((0, 1), (1, 3)), ((0, 2), (2, 3)))
    phases = []
    for rows in taps:
        for cols in taps:
            cells = [mx.sum(w[:, a:b, c:d], axis=(1, 2)) for a, b in rows for c, d in cols]
            phases.append(mx.stack(cells, axis=1).reshape(w.shape[0], 2, 2, w.shape[-1]))
    return mx.concatenate(phases, axis=0).astype(weight.dtype)


def _interleave(y, bias):
    batch, hp, wp, channels = y.shape
    h, w, c = hp - 1, wp - 1, channels // 4
    phases = y.reshape(batch, hp, wp, 4, c)
    cells = [phases[:, i : h + i, j : w + j, 2 * i + j, :] for i in range(2) for j in range(2)]
    grid = mx.stack(cells, axis=3).reshape(batch, h, w, 2, 2, c)
    return grid.transpose(0, 1, 3, 2, 4, 5).reshape(batch, h * 2, w * 2, c) + bias


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="nearest_phase_shuffle",
        input_names=["x", "bias"],
        output_names=["y"],
        ensure_row_contiguous=True,
        source="""
            // One axis per dimension: MLX refuses a grid axis of 2^31 or more.
            uint c = thread_position_in_grid.x % C;
            uint col = thread_position_in_grid.x / C;
            uint row = thread_position_in_grid.y;
            uint w = x_shape[2] - 1;
            uint h = x_shape[1] - 1;
            uint dy = row & 1, dx = col & 1;
            // Each batch has one extra convolution row from symmetric padding.
            size_t src_row = row / 2 + dy + row / (2 * h);
            size_t p = (src_row * (w + 1) + col / 2 + dx) * 4 + dy * 2 + dx;
            y[(size_t(row) * 2 * w + col) * C + c] = T(x[p * C + c] + bias[c]);
        """,
    )


@mx.custom_function
def _shuffle(y, bias):
    batch, hp, wp, channels = y.shape
    h, w, c = 2 * (hp - 1), 2 * (wp - 1), channels // 4
    return _kernel()(
        inputs=[y, bias],
        template=[("C", c), ("T", y.dtype)],
        grid=(w * c, batch * h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, h, w, c)],
        output_dtypes=[y.dtype],
    )[0]


def _shuffle_vjp(primals, cotangents, outputs):
    return tuple(mx.vjp(_interleave, list(primals), [cotangents])[1])


_shuffle.vjp(_shuffle_vjp)


def _supported(conv):
    return (
        type(conv) is nn.Conv2d
        and conv.weight.ndim == 4
        and conv.weight.shape[1:3] == (3, 3)
        and conv.stride == conv.padding == (1, 1)
        and conv.dilation in (1, (1, 1))
        and conv.groups == 1
        and "bias" in conv
        and conv.bias.shape == (conv.weight.shape[0],)
        and conv.weight.dtype == conv.bias.dtype
        and conv.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
    )


def try_upsample(conv: nn.Conv2d, x: mx.array) -> mx.array | None:
    if not getattr(conv, "_phase_enabled", False):
        return None
    if (
        x.ndim != 4
        or not x.size
        or not _supported(conv)
        or x.dtype != conv.weight.dtype
        or x.shape[-1] != conv.weight.shape[-1]
        or x.shape[0] * x.shape[1] * x.shape[2] * conv.weight.shape[0] * 4 >= 2**32
        or mx.default_device() != mx.gpu
    ):
        return None
    conv._phase_traces = getattr(conv, "_phase_traces", 0) + 1
    return convolve(x, conv.weight, conv.bias)


def convolve(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Metal NHWC primitive for a dense, unit-stride padded 3x3 projection."""
    if (
        x.ndim != 4
        or not x.size
        or weight.ndim != 4
        or weight.shape[1:] != (3, 3, x.shape[-1])
        or not weight.shape[0]
        or bias.shape != (weight.shape[0],)
        or x.dtype != weight.dtype
        or bias.dtype != x.dtype
        or x.dtype not in (mx.float16, mx.bfloat16, mx.float32)
        or x.size // x.shape[-1] * weight.shape[0] * 4 >= 2**32
    ):
        raise ValueError("Invalid nearest 2x convolution inputs")
    return _shuffle(mx.conv2d(x, pack(weight), padding=1), bias)


@lru_cache(maxsize=3)
def _probe(dtype=mx.bfloat16):
    # Small integer-valued inputs keep the arithmetic exact, including the border.
    x = (mx.arange(2 * 5 * 3 * 8) % 5 - 2).astype(dtype).reshape(2, 5, 3, 8)
    w = (mx.arange(4 * 3 * 3 * 8) % 3 - 1).astype(dtype).reshape(4, 3, 3, 8)
    b = mx.arange(4).astype(dtype)
    expected = mx.conv2d(mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2), w, padding=1) + b
    actual = _shuffle(mx.conv2d(x, pack(w), padding=1), b)
    if not mx.array_equal(actual, expected).item():
        raise ValueError("nearest 2x convolution probe failed")


def configure(model: nn.Module, enabled: bool) -> tuple[int, str | None]:
    """Opt a private VAE into this path before compiling or tracing."""
    convolutions = [
        getattr(layer, name)
        for _, layer in model.named_modules()
        if (name := getattr(layer, "_nearest_conv_name", None))
    ]
    reason = None
    if enabled:
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            enabled, reason = False, "Metal GPU required"
        elif not any(_supported(layer) for layer in convolutions):
            enabled, reason = False, "no compatible nearest 2x convolutions"
        else:
            try:
                for dtype in {layer.weight.dtype for layer in convolutions if _supported(layer)}:
                    _probe(dtype)
            except (RuntimeError, ValueError, OSError) as exc:
                enabled, reason = False, str(exc)
    count = 0
    for conv in convolutions:
        conv._phase_enabled = enabled and _supported(conv)
        conv._phase_traces = 0
        count += int(conv._phase_enabled)
    return count, reason
