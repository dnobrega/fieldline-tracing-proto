"""Footpoint derivatives and closed returns at coarse output strides."""

import numpy as np
import pytest

from fieldline_tracing_proto import trace_field_lines


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("storage", ["single_pass", "two_pass"])
def test_terminal_shear_crossing(direction, storage):
    # dy/dz = 0.4 |x|. Across x=0 the embedded difference of a single
    # terminal step can vanish even though the footpoint is inaccurate.
    g = np.arange(-3.0, 4.0)
    z = np.arange(2.0)
    a = np.ones((7, 7, 2))
    t = np.linspace(0.82, 0.85, 3001)
    x = -direction * 0.48 * t
    seeds = np.column_stack((x, 0 * x, 0.2 + 0 * x))
    r = trace_field_lines(
        direction * 0.6 * a,
        0.4 * np.abs(g[:, None, None]) * a,
        a,
        g,
        g,
        z,
        seeds,
        1.0,
        1000,
        method="rk45",
        periodic_x=False,
        periodic_y=False,
        periodic_z=False,
        storage=storage,
    )
    expected = 0.0768 * (t**2 + (1 - t) ** 2)
    y = r.endpoints_plus[:, 1]
    np.testing.assert_array_equal(r.exit_code_plus, 2)
    np.testing.assert_array_equal(r.endpoints_plus[:, 2], 1.0)
    np.testing.assert_allclose(y, expected, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(
        np.diff(y) / np.diff(x), np.diff(expected) / np.diff(x), atol=1.0e-8, rtol=0.0
    )
    np.testing.assert_array_equal(r.nfev_plus, 19)


@pytest.mark.parametrize("storage", ["single_pass", "two_pass"])
@pytest.mark.parametrize("origin", [0.0, 1.0e8])
def test_closed_return_with_constant_axis(storage, origin):
    g = np.arange(-2.0, 3.0)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    r = trace_field_lines(
        -y,
        x,
        z * 0,
        g,
        g,
        g + origin,
        [[0.6, 0.8, origin]],
        0.1,
        1000,
        method="rk45",
        periodic_x=False,
        periodic_y=False,
        max_length=2 * np.pi,
        save_stride=10000,
        dtype=np.float32,
        rtol=1.0e-10,
        atol=1.0e-12,
        storage=storage,
    )
    np.testing.assert_array_equal(r.line_count, 3)
    np.testing.assert_allclose(r.sfl, [0.0, 2 * np.pi, 4 * np.pi])
    np.testing.assert_array_equal(r.seed_index, 1)
