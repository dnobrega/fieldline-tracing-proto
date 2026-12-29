"""Regressions for open-face sampling, missing data and buffer lifetimes."""

import json
import weakref

import numpy as np
import pytest

from fieldline_tracing_proto import (
    compute_line_diagnostics,
    sample_scalar_on_lines,
    trace_field_lines,
)


def straight(n=1, **kwargs):
    g = np.linspace(-1, 1, 9)
    a = np.ones((9, 9, 9))
    return (
        trace_field_lines(
            a,
            a * 0,
            a * 0,
            g,
            g,
            g,
            np.zeros((n, 3)),
            0.1,
            1000,
            periodic_x=False,
            periodic_y=False,
            **kwargs,
        ),
        g,
        a,
    )


@pytest.mark.parametrize("method", ["rk2", "rk45"])
@pytest.mark.parametrize("side", [-1, 1])
def test_open_face_interior(method, side):
    g = np.linspace(-1, 1, 9)
    z = g * 1.1
    a = np.ones((9, 9, 9), np.float32)
    r = trace_field_lines(
        a,
        a * 0,
        a * 0,
        g,
        g,
        z,
        [[0, 0, side * 1.1]],
        0.1,
        100,
        periodic_x=False,
        periodic_y=False,
        method=method,
    )
    before = r.zfl.copy()
    samples = sample_scalar_on_lines(r, a, g, g, z)
    np.testing.assert_array_equal(samples.codes_all, 0)
    assert compute_line_diagnostics(r, samples).integral[0] == pytest.approx(2)
    np.testing.assert_array_equal(r.zfl, before)
    code = 2 if side > 0 else 1
    assert (
        sample_scalar_on_lines(r, a, g, g, z, exact_anchors=False).codes_all[1] == code
    )
    cropped = z.copy()
    cropped[::8] *= 1 - 1e-10
    assert sample_scalar_on_lines(r, a, g, g, cropped).codes_all[1] == code
    r.zfl[1] = side * 1.2
    assert sample_scalar_on_lines(r, a, g, g, z).codes_all[1] == code


def test_missing_intervals_and_real_zero():
    r, g, a = straight()
    s = sample_scalar_on_lines(r, a * 0, g, g, g)
    d = compute_line_diagnostics(r, s)
    assert d.integral[0] == d.integral_abs[0] == 0
    s.values_all[:] = np.nan
    for isolated in [False, True]:
        if isolated:
            s.values_all[1] = 3
        d = compute_line_diagnostics(r, s)
        assert all(np.isnan(v[0]) for v in vars(d).values())


@pytest.mark.parametrize("sign", [-1, 1])
def test_overflow_after_sampling(sign):
    r, g, a = straight()
    s = sample_scalar_on_lines(
        r, a * sign * 1e45, g, g, g, dtype=np.float32, bad_value=-99
    )
    np.testing.assert_array_equal(s.codes_all, 9)
    np.testing.assert_array_equal(s.values_all, -99)
    s = sample_scalar_on_lines(r, a * sign * 1e45, g, g, g, dtype=np.float64)
    np.testing.assert_array_equal(s.codes_all, 0)


@pytest.mark.parametrize("storage", ["auto", "single_pass"])
def test_branch_buffer_lifetime(monkeypatch, storage):
    refs, live = [], []
    alloc = np.empty

    def track(*args, **kwargs):
        a = alloc(*args, **kwargs)
        if a.shape == (8, 513):
            refs.append(weakref.ref(a))
            live.append(sum(ref().nbytes for ref in refs if ref() is not None))
        return a

    monkeypatch.setattr(np, "empty", track)
    r, _, _ = straight(
        24, method="rk45", block_size=8, memory_limit_mb=0.13, storage=storage
    )
    assert max(live) == json.loads(r.settings_json)["peak_branch_buffer_bytes"]
    assert max(live) <= 0.13 * 1024**2


def test_adaptive_capacity_respects_budget_and_explicit_choice():
    def solve(**kw):
        r, _, _ = straight(128, method="rk45", block_size=128, **kw)
        return r, json.loads(r.settings_json)

    r, meta = solve()
    assert meta["buffer_capacity_peak"] == 640
    limited, meta = solve(memory_limit_mb=2.1)
    assert meta["buffer_capacity_peak"] == 256
    explicit, meta = solve(buffer_points=32)
    assert meta["buffer_capacity_peak"] == 32
    for name, value in vars(r).items():
        if isinstance(value, np.ndarray):
            for other in (limited, explicit):
                np.testing.assert_array_equal(value, getattr(other, name))
