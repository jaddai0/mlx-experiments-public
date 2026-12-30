"""The selected grid is a packing layout. Position and target always follow the original grid."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_experiments.training import patch_sampling as ps


@pytest.mark.parametrize("grid", [(36, 64), (64, 51), (49, 64), (64, 64), (26, 64)])
@pytest.mark.parametrize("drop", [1, 2, 3, 4])
def test_two_visits_cover_every_patch_even_after_reshuffling(grid, drop):
    h, w = grid
    n = h * w
    run = np.random.default_rng(17)
    for pair in range(3):
        guaranteed = np.zeros(n, dtype=bool)
        for visit in range(2):
            common = np.ones(n, dtype=bool)
            for seed in run.integers(2**64, size=4, dtype=np.uint64):
                kwargs = dict(seed=int(seed), run_seed=23, segment=2 * pair + visit, drop_eighths=drop)
                ids = ps.paired_band(grid, **kwargs)
                np.testing.assert_array_equal(ids, ps.paired_band(grid, **kwargs))
                assert ids.dtype == np.int32 and ids.ndim == 1 and ids.size % 64 == 0
                assert max(1024, n // 2) <= ids.size < n and len(np.unique(ids)) == ids.size
                groups = ids.reshape(2, -1, 2).transpose(1, 0, 2).reshape(-1, 4)
                offsets = (
                    (0, 1, w, w + 1) if h % 2 == w % 2 == 0 else (0, 1, 2, 3) if w % 4 == 0 else (0, w, 2 * w, 3 * w)
                )
                assert np.all(groups - groups[:, :1] == offsets)
                chosen = np.zeros(n, dtype=bool)
                chosen[ids] = True
                common &= chosen
            guaranteed |= common
        assert guaranteed.all()


def test_ineligible_grids_bypass_sampling_and_errors_fail_loudly():
    for grid in [(32, 32), (12, 8), (50, 39), (128, 64)]:
        assert ps.paired_band(grid, seed=0, run_seed=42, segment=0) is None
    for values in (dict(drop_eighths=5), dict(drop_eighths=True), dict(segment=-1), dict(seed=0.3)):
        with pytest.raises(ValueError):
            ps.paired_band((36, 64), **{**dict(seed=0, run_seed=42, segment=0), **values})


@pytest.mark.parametrize("grid", [(36, 64), (64, 51), (49, 64)])
def test_packed_features_rotary_and_target_have_matching_gradients(grid):
    h, w = grid
    seq = np.arange(h * w, dtype=np.float32).reshape(h, w)
    target = np.repeat(np.repeat(seq, 2, axis=0), 2, axis=1)[None, None]
    x = mx.array(np.broadcast_to(seq[None, None, :, :, None], (2, 1, h, w, 3)).copy())
    rope = mx.array(seq.reshape(-1, 1, 1, 1))
    for seed in (0, 1003):
        idx = ps.paired_band(grid, seed=seed, run_seed=15, segment=0)
        ids = mx.array(idx)
        features, rotary = ps.gather_image(x, rope, ids)
        result = ps.gather_target(mx.array(target), ids)
        assert result.shape == (1, 1, 4, len(idx))
        assert features.shape == (2, 1, 2, len(idx) // 2, 3)
        np.testing.assert_array_equal(np.array(result)[0, 0, ::2, ::2].reshape(-1), idx)
        np.testing.assert_array_equal(np.array(rotary).reshape(-1), idx)
        np.testing.assert_array_equal(np.array(features)[1, 0, :, :, 1].reshape(-1), idx)
        grad = mx.grad(lambda z: mx.sum(ps.gather_image(z, rope, ids)[0]))(x)
        expected = np.zeros(h * w)
        expected[idx] = 1
        np.testing.assert_array_equal(np.array(grad)[0, 0, :, :, 2].reshape(-1), expected)


@pytest.mark.parametrize("grid", [(36, 64), (64, 51), (49, 64)])
@pytest.mark.parametrize("drop", [1, 2, 3, 4])
def test_per_image_budget_coverage_and_alignment(grid, drop):
    h, w = grid
    names = ["alpha", "beta", "delta"]
    kw = dict(grid=grid, drop_eighths=drop, run_seed=7)
    expected = ps.paired_band(**kw, seed=17, segment=0)
    ids = ps.paired_image_bands(**kw, image_ids=names, seed=17, segment=0)
    replay = ps.paired_image_bands(**kw, image_ids=names[::-1], seed=17, segment=0)
    other = ps.paired_image_bands(**kw, image_ids=names[::-1], seed=99, segment=1)
    np.testing.assert_array_equal(ids, replay[::-1])
    assert ids.shape == (3, len(expected)) and len(np.unique(ids, axis=0)) > 1
    x = mx.arange(3 * h * w, dtype=mx.float32).reshape(3, 1, h, w, 1)
    y = mx.arange(3 * 2 * 4 * h * w, dtype=mx.float32).reshape(3, 2, h * 2, w * 2)
    table = mx.arange(h * w, dtype=mx.float32).reshape(h * w, 1, 1, 1)
    features, rope = ps.gather_image(x, table, mx.array(ids))
    targets = ps.gather_target(y, mx.array(ids))
    for i, row in enumerate(ids):
        np.testing.assert_array_equal(np.union1d(row, other[2 - i]), np.arange(h * w))
        one, pos = ps.gather_image(x[i:i + 1], table, mx.array(row))
        np.testing.assert_array_equal(np.asarray(features[i]), np.asarray(one[0]))
        np.testing.assert_array_equal(np.asarray(rope[i]), np.asarray(pos))
        target = ps.gather_target(y[i:i + 1], mx.array(row))
        np.testing.assert_array_equal(np.asarray(targets[i]), np.asarray(target[0]))
    grad = mx.grad(lambda z: mx.sum(ps.gather_image(z, table, mx.array(ids))[0]))(x)
    expected_grad = np.zeros((3, h * w))
    expected_grad[np.arange(3)[:, None], ids] = 1
    np.testing.assert_array_equal(np.asarray(grad).reshape(3, -1), expected_grad)


def test_per_image_mask_validation_and_bypass():
    opts = dict(seed=0, run_seed=7, segment=0, drop_eighths=2)
    assert ps.paired_image_bands((32, 32), image_ids=["a"], **opts) is None
    for names in ([], ["a", ""], "ab", [42]):
        with pytest.raises(ValueError, match="IDs"):
            ps.paired_image_bands((36, 64), image_ids=names, **opts)
    indices = mx.zeros((2, 4), dtype=mx.int32)
    with pytest.raises(ValueError, match="batch"):
        ps.gather_image(mx.zeros((1, 1, 2, 2, 1)), mx.zeros((4, 1)), indices)
    with pytest.raises(ValueError, match="batch"):
        ps.gather_target(mx.zeros((1, 1, 4, 4)), indices)
