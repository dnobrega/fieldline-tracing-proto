import numpy as np
import pytest

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.squashing import squashing_factors


@pytest.mark.parametrize("method", ["rk2", "rk45"])
def test_hyperbolic_conservation(method):
    g = np.linspace(-1, 1, 9)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    field = FieldGradientInterpolator(
        x, -y, np.ones_like(z), g, g, g, gradient="nodal_local_cached"
    )
    p = np.zeros((2, 2, 3))
    p[..., 2] = [[-1, -0.4], [0.3, 1]]
    a = squashing_factors(
        field, p, ds=0.001, max_step=0.02, max_length=4, method=method, block_size=3
    )
    for v in [a.q, a.q_perp]:
        np.testing.assert_allclose(
            v, 2 * np.cosh(4), rtol=1e-6 if method == "rk2" else 1e-9
        )
    assert a.flux_error.max() < 1e-9


def test_oblique_faces():
    g = np.linspace(-1, 1, 9)
    o = np.ones((9, 9, 9))
    field = FieldGradientInterpolator(2 * o, 0 * o, o, g, g, g)
    # From z-min to x-max, uniform field stretches the x coordinate by 1/2.
    a = squashing_factors(field, [0, 0, -0.8], ds=0.1, max_length=4)
    np.testing.assert_array_equal(a.status, [1, 6])
    np.testing.assert_allclose(a.q, 2.5)
    np.testing.assert_allclose(a.q_perp, 2.0)
    a = squashing_factors(field, [0, 0, -0.5], ds=0.1, max_length=4)
    assert np.isnan(a.q)
    np.testing.assert_allclose(a.q_perp, 2.0)
    a = squashing_factors(field, [0, 0, 0], ds=0.1, max_length=0.1)
    assert np.isnan(a.q) and np.isnan(a.q_perp)


def test_shear_periodic_seam():
    g = np.linspace(-1, 1, 9)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    field = FieldGradientInterpolator(
        y, 0 * x, 1 + 0 * z, g, g, g, periodic_x=True, period=(2.25, 0.0, 0.0)
    )
    # x_out=x_in+2*y. In a transverse frame the shear is 2/|B|.
    a = squashing_factors(field, [0.95, 0.5, 0], ds=0.1, max_length=4)
    np.testing.assert_allclose(a.q, 6.0)
    np.testing.assert_allclose(a.q_perp, 2 + 4 / 1.25)
    b = squashing_factors(field, [0.95, 0.5, 0], ds=0.1, max_length=4, grazing_tol=0.9)
    assert np.isnan(b.q)
    np.testing.assert_allclose(b.q_perp, a.q_perp)
