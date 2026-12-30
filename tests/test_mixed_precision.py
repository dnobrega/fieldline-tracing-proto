"""Float64 output from float32 samples without widening whole volumes."""

import json

import numpy as np
import pytest

from fieldline_tracing_proto import trace_field_lines


def solve(fields, grids, seeds, method, **kw):
    return trace_field_lines(
        *fields,
        *grids,
        seeds,
        1.0,
        1000,
        method=method,
        periodic_x=False,
        periodic_y=False,
        periodic_z=False,
        dtype=np.float64,
        **kw,
    )


@pytest.mark.parametrize("order", ["C", "F", "strided"])
@pytest.mark.parametrize("storage", ["single_pass", "two_pass"])
@pytest.mark.parametrize("method", ["rk2", "rk45"])
def test_widen_only_loaded_samples(order, storage, method):
    g = np.linspace(-1.0, 1.0, 9)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")

    def store(a):
        if order == "strided":
            return np.repeat(a.astype("f4"), 2, axis=1)[:, ::2, :]
        return a.astype("f4", order=order)

    b = [store(a) for a in (1 + y * 0.1, 0.25 * z, 2 * (x - 0.1732))]
    seeds = [[0.1732, 0.0, -1.0], [0.2, 0.3, 0.4], [-0.95, 0.0, 0.95]]
    r = solve(b, (g,) * 3, seeds, method, storage=storage)
    ref = solve([a.astype("f8") for a in b], (g,) * 3, seeds, method, storage=storage)
    assert json.loads(r.settings_json)["field_dtype"] == "float32"
    assert r.xfl.dtype == np.float64
    for key, value in vars(ref).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(r, key), value)
