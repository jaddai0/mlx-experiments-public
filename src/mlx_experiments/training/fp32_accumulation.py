"""FP32 reductions over a fixed trainable tensor layout.

Keep low-precision micro gradients at their original dtype until the operation
that reads them. Callers must materialize the running sum after every micro.
"""

from __future__ import annotations

import mlx.core as mx


class CompiledAccumulation:
    """Own the compiled functions for one trainer and its fixed set of weights.

    Widths and resolutions vary in the training step. Here the input layout is
    the parameter layout, with an additional FP32 variant on active clipping.
    """

    def __init__(self):
        @mx.compile
        def gradient_norm(leaves):
            # Match the kit's two-stage norm, including the intermediate square root.
            norms = mx.stack([mx.sqrt(mx.sum(mx.square(g.astype(mx.float32)))) for g in leaves])
            return mx.sqrt(mx.sum(mx.square(norms)))

        @mx.compile
        def add(previous, micro):
            return {name: value + micro[name].astype(mx.float32) for name, value in previous.items()}

        @mx.compile
        def add_and_scale(previous, micro, scale):
            return {name: (value + micro[name].astype(mx.float32)) * scale for name, value in previous.items()}

        self.gradient_norm = gradient_norm
        self.add = add
        self.add_and_scale = add_and_scale
