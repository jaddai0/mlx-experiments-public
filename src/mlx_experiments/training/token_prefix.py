"""Share compiled graphs across caption lengths after text encoding."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn


def prefix_width(length: int, multiple: int | None) -> int:
    if multiple is None:
        return length
    if type(multiple) is not int or not 2 <= multiple <= 128:
        raise ValueError("prefix_bucket must be an integer between 2 and 128")
    return (length + multiple - 1) // multiple * multiple


def pad_prefix(text: mx.array, width: int) -> tuple[mx.array, mx.array]:
    """Supply a live count even for an exact fit so the signature stays fixed."""
    length = text.shape[1]
    if not 0 < length <= width:
        raise ValueError("a prefix must be nonempty and fit without truncation")
    if length < width:
        text = mx.pad(text, [(0, 0), (0, width - length), (0, 0)])
    return text, mx.array([length], dtype=mx.int32)


def encode_masked_causal(
    encoder: nn.Module,
    input_ids: list[list[int]],
    attention_mask: list[list[int]],
    *,
    minimum: int = 1,
    multiple: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Compute through the last live token, then restore the masked conditioning layout."""
    mask = mx.array(attention_mask, dtype=mx.int32)
    width = kept = mask.shape[1]
    if multiple is not None and width > minimum:
        # An internal hole or left padding must never hide a later token. An all-masked
        # row has no well-defined causal prefix, so keep the caller's full forward.
        ends = [next((i for i in range(len(row), 0, -1) if row[i - 1]), 0) for row in attention_mask]
        if all(ends):
            kept = min(width, prefix_width(max(minimum, max(ends)), multiple))
    ids = input_ids if kept == width else [row[:kept] for row in input_ids]
    active = mask if kept == width else mask[:, :kept]
    states, _ = encoder(mx.array(ids, dtype=mx.int32), attention_mask=active)
    states = states * active[:, :, None].astype(states.dtype)
    if kept < width:
        states = mx.pad(states, [(0, 0), (0, width - kept), (0, 0)])
    return states, mask
