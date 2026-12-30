"""Single-pass stride-two convolution with an extra zero row and column."""

import mlx.core as mx
import mlx.nn as nn


def downsample(x: mx.array, conv: nn.Conv2d, *, cast_weights: bool = False) -> mx.array:
    """NHWC. Fold right and bottom padding into the convolution's high bounds."""
    if type(conv) is not nn.Conv2d:
        # Preserve the caller's custom forward, e.g. a convolution with a live adapter.
        if cast_weights:
            raise ValueError("Cannot cast a custom downsampler")
        return conv(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))))
    low = conv.padding
    high = (low[0] + 1, low[1] + 1)
    weight = conv.weight.astype(x.dtype) if cast_weights else conv.weight
    y = mx.conv_general(
        x, weight, stride=conv.stride, padding=(low, high), kernel_dilation=conv.dilation, groups=conv.groups
    )
    if "bias" in conv:
        y = y + (conv.bias.astype(x.dtype) if cast_weights else conv.bias)
    return y
