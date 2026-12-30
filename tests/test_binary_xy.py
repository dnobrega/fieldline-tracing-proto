"""Periodic binary XY interpolation must preserve the general stencil."""

import json

import numpy as np
import pytest

from fieldline_tracing_proto import trace_field_lines
from fieldline_tracing_proto._kernels import _binary_cell, _open_z_cell
from fieldline_tracing_proto.grid import _axis_cell, _uniform_axis_cell, lookup_table


def test_binary_seams():
    g = np.arange(13) * 0.0625
    period = len(g) * g[1]
    for v in np.arange(-35, 36) * g[1]:
        for q in (v, np.nextafter(v, -np.inf), np.nextafter(v, np.inf)):
            i, j, t = _binary_cell(q, 16.0, period, len(g))
            k, u = _uniform_axis_cell(g, q, True, 16.0, period)
            assert (i, j, t) == (k, (k + 1) % len(g), u)


def test_open_z_extreme_stretch():
    z = np.r_[-5.0, 0.0, np.geomspace(1.0e-10, 1.0, 35), 100.0]
    table = lookup_table(z, False, 16)
    for q in np.r_[z, np.nextafter(z[1:], -np.inf), np.nextafter(z[:-1], np.inf)]:
        assert _open_z_cell(z, q, table) == _axis_cell(
            z, q, False, False, 0.0, 0.0, table
        )


@pytest.mark.parametrize("method", ["rk2", "rk45"])
@pytest.mark.parametrize("order", ["C", "F", "strided"])
def test_exact_trace_against_general(monkeypatch, method, order):
    from fieldline_tracing_proto import tracing

    x = np.arange(8) * 0.125
    y = np.arange(12) * 0.0625
    z = np.array([-1.0, -0.6, -0.4, -0.01, 0.0, 0.1, 0.7, 1.0])
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

    def store(a):
        if order == "strided":
            return np.repeat(a, 2, axis=1)[:, ::2, :]
        return a.astype("f4", order=order)

    b = [store(a) for a in (1.0 + yy, 0.6 + xx, 0.9 + 0.2 * zz)]

    def run():
        return trace_field_lines(
            *b,
            x,
            y,
            z,
            [[0.0, 0.0, 0.02], [0.99, 0.74, -0.08]],
            0.02,
            2000,
            method=method,
            periodic_x=True,
            periodic_y=True,
            periodic_z=False,
            period=(1.0, 0.75, 0.0),
            dtype=np.float64,
        )

    fast = run()
    assert json.loads(fast.settings_json)["interpolation_path"] == "binary_xy"
    # Uniform lookup and binary lookup must agree at the same nodes.
    monkeypatch.setattr(tracing, "_use_binary_xy", lambda *args: False)
    ref = run()
    assert json.loads(ref.settings_json)["interpolation_path"] == "general"
    for k, v in vars(ref).items():
        if isinstance(v, np.ndarray):
            assert getattr(fast, k).tobytes() == v.tobytes()


def test_dispatch_excludes_rounded_or_incompatible_axes():
    from fieldline_tracing_proto.tracing import _use_binary_xy

    x = np.arange(8) * 0.125
    z = np.array([0.0, 0.1, 0.3, 1.0])

    def check(a=x, flags=(True, True, False), period=1.0):
        return _use_binary_xy(
            flags, (True, True, False), (a, x, z), (8.0, 8.0, 1.0), (period, 1.0, 0.0)
        )

    assert check()
    rounded = x.copy()
    rounded[3] = np.nextafter(rounded[3], 1.0)
    assert not check(rounded)
    assert not check(x + 1.0)
    assert not check(period=x[-1])
    assert not check(flags=(False, True, False))


def test_stage_hint_across_nodes_reversals_and_periodic_seams():
    from fieldline_tracing_proto._kernels import _rhs_hint

    x = np.arange(8) * 0.125
    z = np.array([-1.0, -0.5, 0.0, 0.001, 0.002, 0.8, 1.0])
    b = np.random.default_rng(42).normal(size=(3, len(x), len(x), len(z))).astype("f4")
    empty = lookup_table(x, True)
    args = (
        *b,
        x,
        x,
        z,
        (True, True, False),
        tuple(np.array([1, 1, 0], dtype="u1")),
        (8.0, 8.0, 0.0),
        (1.0, 1.0, 0.0),
        1e-12,
        empty,
        empty,
        lookup_table(z, False, 16),
    )
    hint = 0
    for q in np.r_[z, z[::-1], np.nextafter(z[1:], -np.inf), 0.0015, 0.0016, -0.9, 0.9]:
        expected, _ = _open_z_cell(z, q, args[-1])
        out = _rhs_hint(*args, -0.01, 1.0, q, hint)
        assert out[3] == 0
        assert out[-1] == expected
        assert out == _rhs_hint(*args, -0.01, 1.0, q, expected)
        hint = out[-1]
