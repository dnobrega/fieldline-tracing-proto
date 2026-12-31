"""Spatial schedules must preserve the public seed and trajectory order."""

import json

import numpy as np
import pytest

from fieldline_tracing_proto import trace_field_lines
from fieldline_tracing_proto._storage import _seed_order


def test_morton_interleaves_xyz_and_preserves_duplicate_order():
    grid = np.array([-1.0, 1.0])
    ids = np.array([4, 7, 2, 1, 0, 3, 5, 6, 3])
    seeds = grid[(ids[:, None] >> np.arange(3)) & 1]
    order = _seed_order(seeds, (grid,) * 3, "morton", 0)
    np.testing.assert_array_equal(order, np.argsort(ids, kind="stable"))


def test_tiled_permutation_keeps_partial_tile_and_local_order():
    grid = np.array([0.0, 1.0])
    seeds = np.random.default_rng(42).random((69, 3))
    morton = _seed_order(seeds, (grid,) * 3, "morton", 0)
    tiled = _seed_order(seeds, (grid,) * 3, "tiled", 9)
    np.testing.assert_array_equal(np.sort(tiled), np.arange(len(seeds)))
    np.testing.assert_array_equal(tiled, _seed_order(seeds, (grid,) * 3, "tiled", 9))
    assert not np.array_equal(tiled, morton)
    positions = np.argsort(tiled)[morton]
    for start in range(0, len(seeds), 16):
        np.testing.assert_array_equal(np.diff(positions[start : start + 16]), 1)


@pytest.mark.parametrize("method", ["rk2", "rk45"])
@pytest.mark.parametrize("storage", ["single_pass", "two_pass"])
def test_spatial_schedule_matches_original_with_retries(method, storage):
    grid = np.linspace(-1, 1, 9)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    seeds = np.random.default_rng(12).uniform(-0.9, 0.9, (103, 3))
    seeds[5] = seeds[0]

    def run(order):
        return trace_field_lines(
            -y,
            x,
            z * 0 + 1,
            grid,
            grid,
            grid,
            seeds,
            0.05,
            200,
            method=method,
            periodic_x=False,
            periodic_y=False,
            block_size=51,
            buffer_points=1,
            storage=storage,
            seed_order=order,
        )

    ref = run("input")
    for mode in ("balanced", "morton", "tiled"):
        result = run(mode)
        settings = json.loads(result.settings_json)
        assert settings["seed_order"] == mode
        if storage == "single_pass":
            assert settings["overflow_retraced"] > 0
        for key, values in vars(ref).items():
            if isinstance(values, np.ndarray):
                actual = getattr(result, key)
                assert actual.dtype == values.dtype
                assert actual.shape == values.shape
                assert actual.tobytes() == values.tobytes()
