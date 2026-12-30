from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PatchDraw:
    indices: np.ndarray
    correction: np.ndarray


@dataclass(frozen=True)
class PatchBudget:
    """Opt-in per-presentation selection on an already packed spatial grid."""

    count: int
    seed: int
    contiguous: bool = False

    def select(
        self, grid: tuple[int, int], *, weight: np.ndarray | None = None, masks: np.ndarray | None = None,
    ) -> PatchDraw | None:
        h, w = grid
        if type(self.seed) is not int or self.seed < 0 or type(self.contiguous) is not bool:
            raise ValueError("expected a nonnegative integer seed and boolean contiguous setting")
        if type(self.count) is not int or not 0 < self.count <= h * w:
            raise ValueError("patch count must fit the image grid")
        if self.count == h * w or h * w % 4:
            # A ragged last group could otherwise drop an edge token permanently.
            return None
        if weight is None:
            if masks is not None:
                raise ValueError("preference masks require spatial weights")
            score = np.ones(grid, np.float32)
        else:
            if weight.ndim != 3 or weight.shape[0] == 0 or weight.shape[1:] != grid:
                raise ValueError("expected one weight map per packed sub-position")
            if not np.isfinite(weight).all() or np.any(weight < 0):
                raise ValueError("invalid packed weights")
            score = weight.mean(axis=0, dtype=np.float64)
        protected = None
        if masks is not None:
            if masks.ndim != 4 or masks.shape[1:] != weight.shape:
                raise ValueError("packed masks and weights must share the same sub-positions")
            protected = np.any(masks != 0, axis=(0, 1))
        return StratifiedPatches.draw(
            score, count=self.count, seed=self.seed, contiguous=self.contiguous, protected=protected, support=score > 0,
        )


class StratifiedPatches:
    # Each tile contains four neighboring DiT tokens in the order expected by spatial backward.
    @staticmethod
    def tiles(grid: tuple[int, int]) -> np.ndarray:
        h, w = grid
        if min(h, w) < 1 or h * w % 4:
            raise ValueError("patch grid must contain complete groups of four")
        a, b = (2, 2) if not (h % 2 or w % 2) else ((1, 4) if w % 4 == 0 else (4, 1))
        patches = np.arange(h * w, dtype=np.int32).reshape(h // a, a, w // b, b)
        return patches.transpose(0, 2, 1, 3).reshape(-1, 4)

    @staticmethod
    def draw(
        score: np.ndarray, *, count: int, seed: int,
        protected: np.ndarray | None = None, support: np.ndarray | None = None,
        contiguous: bool = False,
    ) -> PatchDraw | None:
        """Choose four-token tiles with known inclusion probabilities within each stratum.

        In contiguous mode a uniformly placed circular interval replaces independent
        draws. Nearby tiles tend to stay together. Marginal probabilities are unchanged,
        but gradients need not agree because attention depends on the retained context.
        """
        if type(contiguous) is not bool:
            raise ValueError("contiguous must be a boolean")
        if score.ndim != 2 or not np.isfinite(score).all() or np.any(score < 0):
            raise ValueError("expected finite nonnegative patch scores")
        n = score.size
        if type(count) is not int or not 0 < count <= n or count % 4:
            raise ValueError("patch count must be a positive multiple of four within the grid")
        tiles = StratifiedPatches.tiles(score.shape)
        for mask in (protected, support):
            if mask is not None and (mask.shape != score.shape or mask.dtype != np.bool_):
                raise ValueError("expected one boolean per patch")
        if count == n:
            return None
        rng = np.random.Generator(np.random.PCG64(seed))
        fixed = np.zeros(len(tiles), bool) if protected is None else protected.ravel()[tiles].any(axis=1)
        active = np.ones(len(tiles), bool) if support is None else support.ravel()[tiles].any(axis=1)
        # Keep every token touching a preference. A nonlinear log-ratio cannot be recovered
        # by multiplying a sampled ratio by inverse inclusion probabilities.
        spare = count // 4 - int(fixed.sum())
        candidates = np.flatnonzero(active & ~fixed)
        if spare < 0 or (not spare and len(candidates)):
            return None

        def choose(group: np.ndarray, size: int) -> np.ndarray:
            if not contiguous:
                return rng.choice(group, size, replace=False)
            # Follow the shorter axis first so a run spans the shorter side of the canvas.
            # Each start has equal probability, even with holes for exclusions and preferences.
            h, w = score.shape
            first = tiles[group, 0]
            if w > h:
                first = (first % w) * h + first // w
            ordered = group[np.argsort(first, kind="stable")]
            offset = rng.integers(len(group))
            return ordered[(offset + np.arange(size)) % len(group)]

        inverse = np.zeros(len(tiles), np.float32)
        inverse[fixed] = 1
        if len(candidates) <= spare:
            inverse[candidates] = 1
            if len(candidates) < spare:
                context = choose(np.flatnonzero(~(active | fixed)), spare - len(candidates))
                inverse[context] = 1
        else:
            importance = score.ravel()[tiles[candidates]].mean(axis=1, dtype=np.float64)
            if np.ptp(importance) == 0 or spare == 1:
                inverse[choose(candidates, spare)] = len(candidates) / spare
            else:
                # Equal marginal probabilities within each stratum. At least one
                # exploratory tile even when the cheaper score completely misses a subject.
                order = np.argsort(-importance, kind="stable")
                high = min(len(candidates) - 1, max(1, (len(candidates) + 2) // 3))
                upper = min(high, spare - 1)
                take = min(upper, max(spare - len(candidates) + high, (spare + 1) // 2))
                for group, k in ((order[:high], take), (order[high:], spare - take)):
                    inverse[choose(candidates[group], k)] = len(group) / k
        kept = tiles[inverse > 0].reshape(-1, 2, 2).transpose(1, 0, 2).reshape(-1)
        # The packed loss takes a mean over K instead of N. Retain the original
        # canvas denominator and the upstream coverage boost, including zero weights.
        correction = np.empty(n, np.float32)
        correction[tiles] = inverse[:, None] * (count / n)
        return PatchDraw(kept, correction.reshape(score.shape))

    @staticmethod
    def regional(
        weight: np.ndarray, masks: np.ndarray | None, *, count: int, seed: int, contiguous: bool = False,
    ) -> PatchDraw | None:
        if weight.ndim != 2 or any(i % 2 for i in weight.shape):
            raise ValueError("expected an even latent map")
        h, w = weight.shape
        if not np.isfinite(weight).all() or np.any(weight < 0):
            raise ValueError("invalid regional weights")
        score = weight.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3), dtype=np.float64)
        protected = None
        if masks is not None:
            if masks.ndim != 3 or masks.shape[1:] != weight.shape:
                raise ValueError("preference masks must match the latent grid")
            protected = np.any(masks != 0, axis=0).reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
        return StratifiedPatches.draw(
            score, count=count, seed=seed, protected=protected, support=score > 0, contiguous=contiguous,
        )
