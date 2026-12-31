"""Independent checks for field and Jacobian sampling."""

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from fieldline_tracing_proto import FieldGradientInterpolator


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["cell", "nodal", "nodal_local", "nodal_local_cached"])
def test_multiaffine(order, dtype, mode):
    g = (
        np.array([-2.0, -0.25, 1.0, 2.0]),
        np.array([0.0, 1.0, 3.0]),
        np.array([-1.0, 2.0]),
    )
    x, y, z = np.meshgrid(*g, indexing="ij")
    fields = [
        np.array(f, order=order, dtype=dtype)
        for f in (x * y * z + 3 * x, x * z - y, z + 2 * x * y)
    ]
    fields[0].flags.writeable = False
    model = FieldGradientInterpolator(*fields, *g, gradient=mode)
    points = np.array([[[-2, 0, -1], [2, 3, 2]], [[0.25, 2, 0.75], [0, 1, 1]]])
    b, j = model(points)
    assert (
        b.dtype == j.dtype == np.float64
        and b.shape == points.shape
        and j.shape == points.shape + (3,)
    )
    for p, v, d in zip(points.reshape(-1, 3), b.reshape(-1, 3), j.reshape(-1, 3, 3)):
        x, y, z = p
        np.testing.assert_allclose(
            v, [x * y * z + 3 * x, x * z - y, z + 2 * x * y], atol=1e-13
        )
        np.testing.assert_allclose(
            d, [[y * z + 3, x * z, x * y], [z, -1, x], [2 * y, 2 * x, 1]], atol=1e-13
        )
    assert fields[1].flags.writeable
    assert model(np.empty((0, 3)))[1].shape == (0, 3, 3)


def test_quadratic_stretched_and_one_sided():
    g = np.array([0.0, 0.1, 0.4, 1.0])
    fields = tuple(x * x for x in np.meshgrid(g, g, g, indexing="ij"))
    cell = FieldGradientInterpolator(*fields, g, g, g)
    nodal = FieldGradientInterpolator(*fields, g, g, g, gradient="nodal")
    p = np.array([[0, 0.1, 0.4], [0.2, 0.7, 1.0]])
    np.testing.assert_array_equal(cell(p)[0], nodal(p)[0])
    np.testing.assert_allclose(
        cell(p)[1], [np.diag([0.1, 0.5, 1.4]), np.diag([0.5, 1.4, 1.4])], atol=1e-14
    )
    np.testing.assert_allclose(nodal(p)[1], [np.diag(2 * q) for q in p], atol=1e-14)


@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize(
    "method", ["cell", "nodal", "nodal_local", "nodal_local_cached"]
)
def test_seam(repeat, method):
    x = np.array([0.0, 1.0, 3.0, 4.0]) if repeat else np.array([0.0, 1.0, 3.0])
    g = np.arange(3.0)
    f = np.broadcast_to(
        np.array([0.0, 2.0, -4.0, 0.0])[: len(x), None, None], (len(x), 3, 3)
    )
    model = FieldGradientInterpolator(
        f, f, f, x, g, g, periodic_x=True, period=(4, 0, 0), gradient=method
    )
    b, j = model([[-0.5, 1, 1], [3.5, 1, 1], [7.5, 1, 1]])
    np.testing.assert_allclose(b, -2.0)
    # At x=3 the slope is (2*4-3)/3, at x=0 it is (2+4)/2.
    np.testing.assert_allclose(j[:, :, 0], 4 if method == "cell" else (5 / 3 + 3) / 2)
    np.testing.assert_allclose(j[:, :, 1:], 0, atol=1e-14)


def test_against_independent_interpolator():
    rng = np.random.default_rng(42)
    grids = [np.sort(rng.uniform(size=n)) for n in (11, 9, 7)]
    fields = rng.normal(size=(3, 11, 9, 7))
    q = np.column_stack(
        [0.6 * g[1:-1][0] + 0.4 * g[-1] + rng.uniform(-0.01, 0.01, 100) for g in grids]
    )
    f = FieldGradientInterpolator(*fields, *grids)
    b, j = f(q)
    for i, values in enumerate(fields):
        ref = RegularGridInterpolator(grids, values)
        np.testing.assert_allclose(b[:, i], ref(q))
        for axis, d in enumerate(np.eye(3) * 1e-6):
            np.testing.assert_allclose(
                j[:, i, axis], (ref(q + d) - ref(q - d)) / 2e-6, atol=2e-8
            )


def test_invalid():
    g = np.arange(2.0)
    f = np.ones((2, 2, 2))
    args = (f, f, f, g, g, g)
    model = FieldGradientInterpolator(*args)
    assert all(np.isnan(a).all() for a in model([-1.0, 0.5, 0.5]))
    for p in ([0.0, np.inf, 0.0], [1, 2], 0):
        with pytest.raises(ValueError):
            model(p)
    with pytest.raises(ValueError):
        FieldGradientInterpolator(*args, gradient="spline")
    with pytest.raises(ValueError):
        FieldGradientInterpolator(*args, gradient="nodal", periodic_x=True)


def test_cache_crosses_cells_and_chunks_without_copies():
    g = np.array([0.0, 0.2, 0.7, 1.0, 2.0])
    rng = np.random.default_rng(42)
    fields = rng.normal(size=(3, 5, 5, 5))
    p = np.repeat(rng.uniform([-2, 0, 0], [4, 2, 2], (500, 3)), 80, axis=0)
    p[::80, 1] = -1
    opts = {"periodic_x": True, "period": (2.5, 0, 0)}
    local = FieldGradientInterpolator(*fields, g, g, g, gradient="nodal_local", **opts)
    cached = FieldGradientInterpolator(
        *fields, g, g, g, gradient="nodal_local_cached", **opts
    )
    global_ref = FieldGradientInterpolator(*fields, g, g, g, gradient="nodal", **opts)
    b, j = cached(p)
    assert cached.last_hits > 0 and cached.nodes is None
    v, d = local(p)
    np.testing.assert_array_equal(v, b)
    np.testing.assert_array_equal(d, j)
    np.testing.assert_allclose(j, global_ref(p)[1], rtol=1e-13, atol=1e-13)
    for a, f in zip(fields, cached.fields):
        assert np.shares_memory(a, f)
    assert sum(a.nbytes for c in cached.coeff for a in c) == 32 * 3 * len(g)
    np.testing.assert_allclose(cached(p[::-1])[1], j[::-1], atol=1e-13)


def test_local_mixed_views_and_precision():
    g = np.arange(4.0)
    a = np.arange(128, dtype=np.float32).reshape(4, 4, 8)[:, :, ::2]
    fields = (a, np.asfortranarray(a), np.ascontiguousarray(a, dtype=float))
    f = FieldGradientInterpolator(*fields, g, g, g, gradient="nodal_local_cached")
    assert all(np.shares_memory(v, b) for v, b in zip(f.fields, fields))
    b, j = f(np.full((512, 3), 1.25))
    np.testing.assert_allclose(b, 52.5)
    np.testing.assert_allclose(j, np.broadcast_to([32.0, 8.0, 2.0], j.shape))
