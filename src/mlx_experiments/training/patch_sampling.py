"""Training-only patch subsampling for rectangular diffusion grids.

Indices can be shared or drawn per image from stable sampler keys. A packed
grid only describes storage. All position values come from the original grid.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import mlx.core as mx
import numpy as np


def paired_band(
    grid: tuple[int, int],
    *,
    seed: int,
    run_seed: int,
    segment: int,
    drop_eighths: int = 2,
) -> np.ndarray | None:
    """Return raster indices, or None for the ordinary full grid.

    A segment is one shuffled pass. For a given shape, paired passes place
    their omissions in opposite halves of a common circular ordering. A row
    visited in both on the same grid sees every patch even if its batch changes.
    Four adjacent patches stay together for the spatial backward kernels.
    No global RNG state or past batch order is needed to resume.
    """
    h, w = grid
    if any(type(v) is not int for v in (h, w, seed, run_seed, segment, drop_eighths)):
        raise ValueError("patch sizes, seeds, segment and drop count must be integers")
    if min(h, w) <= 0 or segment < 0 or not 1 <= drop_eighths <= 4:
        raise ValueError("expected a positive patch grid, nonnegative segment and 1 to 4 dropped eighths")
    n = h * w
    if n <= 1024 or n > 4096 or n % 64:
        return None
    # Round to the nearest 64, retaining at least 1024 patches and half the grid.
    removed = min(n - 1024, 64 * (n // 128), 64 * ((n * drop_eighths + 256) // 512))
    if not removed:
        return None

    if h % 2 == w % 2 == 0:
        a, b = 2, 2
    elif w % 4 == 0:
        a, b = 1, 4
    else:
        a, b = 4, 1
    groups = n // 4
    count = removed // 4
    half = groups // 2
    # Distinct local streams keep the phase fixed through reshuffles. The stream
    # identifiers and sampling order are part of the replay contract.
    phase = np.random.Generator(np.random.PCG64([302, run_seed % (1 << 64), h, w, segment // 2]))
    local = np.random.Generator(np.random.PCG64([284, seed % (1 << 64), h, w]))
    start = int(phase.integers(groups)) + half * (segment % 2) + int(local.integers(1 + half - count))
    order = np.arange(groups).reshape(h // a, w // b)
    if w > h:
        order = order.T
    keep = np.ones(groups, dtype=bool)
    keep[order.reshape(-1)[(start + np.arange(count)) % groups]] = False
    blocks = np.arange(n, dtype=np.int32).reshape(h // a, a, w // b, b).transpose(0, 2, 1, 3)
    selected = blocks.reshape(groups, 4)[keep]
    return selected.reshape(-1, 2, 2).transpose(1, 0, 2).reshape(-1)


def paired_image_bands(
    grid: tuple[int, int],
    *,
    image_ids: Sequence[str],
    seed: int,
    run_seed: int,
    segment: int,
    drop_eighths: int,
) -> np.ndarray | None:
    """Vary band position across images without changing the token budget or paired coverage.

    Use stable image IDs, independent of batch order, caption rotation and dataset location.
    Only the common phase depends on this ID. A microbatch can still jitter inside its half.
    """
    if isinstance(image_ids, str) or not image_ids or any(not isinstance(key, str) or not key for key in image_ids):
        raise ValueError("expected a nonempty sequence of stable image IDs")
    if type(run_seed) is not int:
        raise ValueError("run seed must be an integer")
    rows = []
    for key in image_ids:
        digest = hashlib.sha256(("paired-band-image-v1/" + key).encode()).digest()
        phase_seed = run_seed ^ int.from_bytes(digest[:8], "little")
        ids = paired_band(grid, seed=seed, run_seed=phase_seed, segment=segment, drop_eighths=drop_eighths)
        if ids is None:
            return None  # Eligibility depends only on grid and rate.
        rows.append(ids)
    return np.stack(rows)


def packed_grid(indices: mx.array) -> tuple[int, int]:
    """Two rows keep each group in a single 2 by 2 cell."""
    if indices.ndim not in (1, 2) or indices.dtype != mx.int32 or indices.size == 0 or indices.shape[-1] % 4:
        raise ValueError("expected a nonempty int32 vector or matrix of four-patch groups")
    return 2, indices.shape[-1] // 2


def _gather_rows(x: mx.array, indices: mx.array) -> mx.array:
    """Index the second axis with a different row per example, keeping one gather in the graph."""
    b, n = x.shape[:2]
    if indices.shape[0] != b:
        raise ValueError("patch index rows must match the batch size")
    offsets = mx.arange(b, dtype=mx.int32)[:, None] * n
    return mx.take(x.reshape(b * n, *x.shape[2:]), indices + offsets, axis=0)


def gather_image(x: mx.array, rope: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
    """Gather single-frame features [B,1,H,W,C] and rotary values [H*W,...]."""
    b, frames, h, w, c = x.shape
    if frames != 1 or rope.shape[0] != h * w:
        raise ValueError("patch sampling needs a single frame and one rotary entry per patch")
    grid = packed_grid(indices)
    flat = x.reshape(b, h * w, c)
    z = _gather_rows(flat, indices) if indices.ndim == 2 else mx.take(flat, indices, axis=1)
    return z.reshape(b, 1, *grid, c), mx.take(rope, indices, axis=0)


def gather_target(x: mx.array, indices: mx.array) -> mx.array:
    """Apply the same permutation to a channel-first loss target with 2 by 2 latent patches."""
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("patch targets require even latent dimensions")
    ph, pw = packed_grid(indices)
    if indices.ndim == 2:
        tiles = x.reshape(b, c, h // 2, 2, w // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(b, h * w // 4, c, 2, 2)
        selected = _gather_rows(tiles, indices)
        return selected.reshape(b, ph, pw, c, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape(b, c, 2 * ph, 2 * pw)
    tiles = x.reshape(b, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(b, c, h * w // 4, 2, 2)
    selected = mx.take(tiles, indices, axis=2)
    return selected.reshape(b, c, ph, pw, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(b, c, 2 * ph, 2 * pw)
