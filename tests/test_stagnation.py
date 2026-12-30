"""RK45 stagnation on the spine of a potential, divergence-free null."""

import numpy as np
import pytest

from fieldline_tracing_proto import exit_code_meaning, trace_field_lines
from fieldline_tracing_proto._kernels import _cycle_count


def spine(sign=1, **options):
    g = np.arange(-10, 11) * 0.05
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return trace_field_lines(
        sign * x,
        sign * y,
        -2 * sign * z,
        g,
        g,
        g,
        [
            [0.0, 0.0, -0.337],
            [0.0, 0.0, 0.337],
            [1.0e-6, 0.0, -0.337],
            [1.0e-4, 0.0, -0.337],
        ],
        0.025,
        20000,
        method="rk45",
        periodic_x=False,
        periodic_y=False,
        periodic_z=False,
        **options,
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cap", [None, np.inf])
def test_spine_and_nearby_lines(sign, dtype, cap):
    side = "plus" if sign == 1 else "minus"
    ref = spine(sign, dtype=dtype, max_step=cap, storage="single_pass", save_stride=1)
    sparse = spine(
        sign, dtype=dtype, max_step=cap, storage="two_pass", save_stride=20000
    )
    for key in ["exit_code", "nsteps", "nfev", "length", "endpoints", "nrejected"]:
        attr = key + "_" + side
        np.testing.assert_array_equal(getattr(ref, attr), getattr(sparse, attr))
    np.testing.assert_array_equal(
        getattr(ref, "exit_code_" + side), sign * np.array([14, 14, 6, 6])
    )
    np.testing.assert_array_equal(getattr(ref, "exit_faces_" + side), [0, 0, 6, 6])
    assert np.all(getattr(ref, "nsteps_" + side)[:2] < 100)
    assert np.all(abs(getattr(ref, "length_" + side)[:2] - 0.337) < 0.00025)
    assert np.max(abs(getattr(ref, "endpoints_" + side)[:2])) < 1.0e-6
    assert "stagnation" in exit_code_meaning(sign * 14)
    for i in [0, 1]:
        *_, arc = sparse.get_line(i)
        assert len(arc) == 3
        assert arc[-1] == pytest.approx(sparse.length_plus[i] + sparse.length_minus[i])


def test_length_and_initial_weak_field_take_precedence():
    assert spine(max_length=0.3).exit_code_plus[0] == 11
    assert spine(bmin=1.0).exit_code_plus[0] == 8


def test_cycle_requires_small_chords_and_repeated_returns():
    a = (0.0, 0.0, 0.0)
    b = (1.0e-5, 0.0, 0.0)
    assert _cycle_count(a, b, a, 4, 1.0) == 5
    assert _cycle_count(a, b, a, 4, 0.001) == 0
    assert _cycle_count(a, b, (2.0e-6, 0.0, 0.0), 4, 1.0) == 1
    assert _cycle_count(a, b, b, 4, 1.0) == 0


@pytest.mark.parametrize("pitch", [0.0, 0.1])
def test_subcell_circle_and_helix_do_not_stagnate(pitch):
    g = np.arange(-2.0, 3.0)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    radius = 1.0e-4
    r = trace_field_lines(
        -y,
        x,
        z * 0 + radius * pitch,
        g,
        g,
        g,
        [[radius, 0.0, 0.0]],
        radius * 0.1,
        20000,
        method="rk45",
        periodic_x=False,
        periodic_y=False,
        rtol=1.0e-11,
        atol=1.0e-13,
        max_length=8 * np.pi * radius * np.hypot(1.0, pitch),
    )
    assert (r.exit_code_minus[0], r.exit_code_plus[0]) == (-11, 11)


@pytest.mark.parametrize("cap", [None, np.inf])
def test_translated_spine_with_periodic_axes_and_stretched_grid(cap):
    g = 16.0 + np.arange(-16, 16) * 0.0625
    z = np.r_[np.arange(-1.0, 4.0, 0.05), np.arange(4.0, 12.0, 0.125)]
    x, y, h = np.meshgrid(g, g, z, indexing="ij")
    height = 7.98663668
    fields = [
        np.asfortranarray(a, dtype="f4")
        for a in (x - 16.0, y - 16.0, -2 * (h - height))
    ]
    r = trace_field_lines(
        *fields,
        g,
        g,
        z,
        [[16.0, 16.0, 1.0]],
        0.025,
        20000,
        method="rk45",
        periodic_x=True,
        periodic_y=True,
        periodic_z=False,
        period=(2.0, 2.0, 0.0),
        save_stride=20000,
        dtype=np.float64,
        max_step=cap,
    )
    assert r.exit_code_plus[0] == 14
    assert r.nsteps_plus[0] < 250
    assert abs(r.endpoints_plus[0, 2] - height) < 1.0e-6
    assert abs(r.length_plus[0] - (height - 1.0)) < 0.00025
