import numpy as np
import pytest

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.tangents import transport_tangents


@pytest.mark.parametrize("method", ["rk2", "rk45"])
@pytest.mark.parametrize("gradient", ["cell", "nodal_local_cached"])
def test_hyperbolic_axis(gradient, method):
    g = np.linspace(-2, 2, 17)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    f = FieldGradientInterpolator(x, -y, np.ones_like(z), g, g, g, gradient=gradient)
    r = transport_tangents(
        f, [0, 0, 0], ds=0.005, length=1.0, method=method, tangent_tol=1.0e-10
    )
    np.testing.assert_array_equal(r.status, 0)
    np.testing.assert_allclose(r.position, [[0, 0, -1], [0, 0, 1]], atol=1.0e-14)
    for i, s in enumerate([-1.0, 1.0]):
        np.testing.assert_allclose(
            r.tangents[i],
            [[np.exp(s), 0, 0], [0, np.exp(-s), 0]],
            rtol=5.0e-6 if method == "rk2" else 1.0e-9,
            atol=1.0e-14,
        )


def test_periodic_rotation_and_null():
    g = np.arange(-2, 3, dtype=float)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    f = FieldGradientInterpolator(-y, x, z * 0 + 1, g, g, g, periodic_z=True)
    r = transport_tangents(f, [[[0, 0, 0]]], length=np.pi, ds=0.25, tangent_tol=1.0e-10)
    assert r.tangents.shape == (1, 1, 2, 2, 3)
    np.testing.assert_allclose(
        r.tangents[0, 0], np.stack([-np.eye(3)[:2]] * 2), atol=2.0e-10
    )
    np.testing.assert_allclose(r.position[0, 0, :, 2], [-np.pi, np.pi])
    assert np.all(r.rejected > 0)
    null = FieldGradientInterpolator(-y, x, z, g, g, g)
    fail = transport_tangents(null, [0, 0, 0], length=1, ds=0.1)
    np.testing.assert_array_equal(fail.status, 8)
    np.testing.assert_array_equal(fail.length, 0)


def test_incomplete_segments():
    g = np.arange(3.0)
    f = np.ones((3,) * 3)
    field = FieldGradientInterpolator(f, 0 * f, 0 * f, g, g, g)
    r = transport_tangents(field, [0, 1, 1], length=3.0, ds=0.1, max_steps=1)
    np.testing.assert_array_equal(r.status, [5, 7])
    np.testing.assert_allclose(r.length, [0, 0.1])
    with pytest.raises(ValueError):
        transport_tangents(field, [0, 1, 1], length=1.0, ds=0)
