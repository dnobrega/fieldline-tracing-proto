"""Terminal RK45 steps in the normal coordinate, and their fallbacks."""

import numpy as np
import pytest

from fieldline_tracing_proto import trace_field_lines


def solve(fields, grids, seeds, *, periodic=(False,) * 3, max_steps=1000, **kw):
    return trace_field_lines(
        *fields,
        *grids,
        seeds,
        1.0,
        max_steps,
        method="rk45",
        periodic_x=periodic[0],
        periodic_y=periodic[1],
        periodic_z=periodic[2],
        dtype=np.float64,
        **kw,
    )


def uniform(direction, grids):
    shape = tuple(len(g) for g in grids)
    return [np.full(shape, float(v)) for v in direction]


def curved(slope, axis=0):
    """u is parallel to (1, slope*(q-1/2)) with q the normal coordinate."""
    grids = [np.arange(-2.0, 3.0)] * 3
    grids[axis] = np.arange(2.0)
    q = np.meshgrid(*grids, indexing="ij")[axis]
    fields = [np.zeros_like(q)] * 3
    fields[axis] = np.ones_like(q)
    fields[(axis + 1) % 3] = slope * (q - 0.5)
    seed = np.zeros(3)
    seed[axis] = 0.5
    half = slope / 2
    arc = (half * np.hypot(1, half) + np.arcsinh(half)) / (2 * slope)
    return fields, grids, [seed], arc


@pytest.mark.parametrize("axis", range(3))
def test_isolated_curved_exit(axis):
    fields, grids, seeds, arc = curved(0.2, axis)
    r = solve(fields, grids, seeds)
    transverse = (axis + 1) % 3
    for side, face in [("minus", 0.0), ("plus", 1.0)]:
        p = getattr(r, "endpoints_" + side)[0]
        assert p[axis] == face
        assert p[transverse] == pytest.approx(0.025, abs=1e-14)
        assert getattr(r, "length_" + side)[0] == pytest.approx(arc, abs=1e-9)
        assert getattr(r, "nfev_" + side)[0] == 7
        assert getattr(r, "nrejected_" + side)[0] == 0


@pytest.mark.parametrize("normal, shortcut", [(0.05, True), (0.005, False)])
def test_shallow_exit_uses_arc_solver(normal, shortcut):
    grids = [np.arange(-4.0, 5.0)] * 2 + [np.arange(5.0)]
    height = 0.4 * normal
    r = solve(uniform((1, 0, -normal), grids), grids, [[0.0, 0.0, height]])
    assert r.exit_code_plus[0] == 1
    np.testing.assert_allclose(r.endpoints_plus[0], (0.4, 0, 0), atol=1e-12)
    assert r.endpoints_plus[0, 2] == 0.0
    assert r.length_plus[0] == pytest.approx(0.4 * np.hypot(1, normal), abs=1e-12)
    assert (r.nrejected_plus[0] == 0) == shortcut


@pytest.mark.parametrize("periodic", [False, True])
def test_competing_face_blocks_shortcut_only_when_open(periodic):
    # The z face is reached first; the x face lies within one trial length.
    grids = [np.arange(5.0)] * 3
    r = solve(
        uniform((1, 0, 1), grids),
        grids,
        [[3.6, 2.0, 3.7]],
        periodic=(periodic, False, False),
        period=(4.0, None, None) if periodic else None,
        periodic_convention="endpoint_included",
    )
    assert r.exit_code_plus[0] == 2
    np.testing.assert_allclose(r.endpoints_plus[0], (3.9, 2, 4), atol=1e-12)
    assert r.length_plus[0] == pytest.approx(0.3 * np.sqrt(2), abs=1e-12)
    assert (r.nrejected_plus[0] == 0) == periodic


def test_shortcut_crosses_transverse_periodic_seam():
    grids = [np.arange(4.0), np.arange(5.0), np.arange(5.0)]
    x = np.arange(4.0)[:, None, None]
    fields = uniform((0.5, 0, 1), grids)
    fields[1] = fields[1] + 0.1 * np.sin(np.pi * x / 2)
    kw = {"periodic": (True, False, False), "period": (4.0, None, None)}
    seeds = [[3.8, 2.0, 3.3]]
    r = solve(fields, grids, seeds, **kw)
    ref = solve(fields, grids, seeds, rtol=1e-12, max_step_cells=0.01, **kw)
    assert r.exit_code_plus[0] == 2
    assert r.nrejected_plus[0] == 0
    # The line has crossed the seam at x=4 and stored samples are wrapped.
    assert r.get_line(0)[0][-1] == pytest.approx(0.15, abs=1e-12)
    np.testing.assert_allclose(
        r.endpoints_plus[0] % (4.0, 10.0, 10.0),
        ref.endpoints_plus[0] % (4.0, 10.0, 10.0),
        atol=1e-6,
    )
    assert r.length_plus[0] == pytest.approx(ref.length_plus[0], abs=1e-6)


def test_max_length_between_tangent_prediction_and_exit():
    fields, grids, seeds, arc = curved(0.2)
    limit = 0.5 * (0.5 + arc)
    assert 0.5 < limit < arc
    r = solve(fields, grids, seeds, max_length=limit)
    assert (r.exit_code_minus[0], r.exit_code_plus[0]) == (-11, 11)
    assert r.length_plus[0] == limit
    assert 0.999 < r.endpoints_plus[0, 0] < 1.0
    # A limit just beyond the exit does not hide it.
    r = solve(fields, grids, seeds, max_length=arc + 1e-6)
    assert (r.exit_code_minus[0], r.exit_code_plus[0]) == (-5, 6)


def test_failed_error_check_retries_from_same_point():
    fields, grids, seeds, arc = curved(4.0)
    r = solve(fields, grids, seeds, rtol=1e-10, max_step=2.0)
    assert (r.exit_code_minus[0], r.exit_code_plus[0]) == (-5, 6)
    assert r.nrejected_plus[0] > 0
    np.testing.assert_allclose(r.endpoints_plus[0], (1, 0.5, 0), atol=1e-8)
    assert r.length_plus[0] == pytest.approx(arc, abs=1e-8)


@pytest.mark.parametrize("attempts", range(1, 8))
@pytest.mark.parametrize("slope", [0.2, 4.0])
def test_proposals_respect_attempt_budget(attempts, slope):
    fields, grids, seeds, _ = curved(slope)
    r = solve(fields, grids, seeds, rtol=1e-10, max_step=2.0, max_attempts=attempts)
    for side, face in [("minus", 5), ("plus", 6)]:
        code = abs(getattr(r, "exit_code_" + side)[0])
        used = getattr(r, "nsteps_" + side)[0] + getattr(r, "nrejected_" + side)[0]
        assert code in (face, 13)
        assert used <= attempts
        if code == 13:
            assert used == attempts


def test_last_attempt_is_reserved_for_arc_solver():
    grids = [np.arange(5.0)] * 3
    fields = uniform((0, 0, 1), grids)
    seeds = [[2.0, 2.0, 3.5]]
    # The arc solver needs a second attempt after an outside stage.
    assert solve(fields, grids, seeds, max_attempts=1).exit_code_plus[0] == 13
    r = solve(fields, grids, seeds, max_attempts=2)
    assert r.exit_code_plus[0] == 2
    assert r.nfev_plus[0] == 7
