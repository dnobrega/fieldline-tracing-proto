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


@pytest.mark.parametrize("method", ["rk2", "rk45"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_exact_faces_and_transverse_shear(method, axis):
    g = np.linspace(-1.0, 1.0, 9)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    b = [0 * x, 0 * y, 0 * z]
    b[axis] = x * 0 + 1
    transverse = (axis + 1) % 3
    b[transverse] = (x, y, z)[transverse] * 0.4
    f = FieldGradientInterpolator(*b, g, g, g, gradient="nodal_local_cached")
    r = transport_tangents(
        f, [0.0, 0.0, 0.0], ds=0.013, max_length=3.0, method=method, tangent_tol=1e-10
    )
    np.testing.assert_array_equal(r.status, [5 - 2 * axis, 6 - 2 * axis])
    np.testing.assert_array_equal(r.position[:, axis], [-1.0, 1.0])
    np.testing.assert_allclose(r.length, 1.0, atol=2e-14)
    np.testing.assert_allclose(
        np.linalg.norm(r.tangents[:, :, transverse], axis=1),
        np.exp([-0.4, 0.4]),
        rtol=3e-6 if method == "rk2" else 1e-9,
    )


@pytest.mark.parametrize("method", ["rk2", "rk45"])
def test_periodic_multiwrap_oblique_and_limits(method):
    g = np.arange(4.0)
    a = np.ones((4,) * 3)
    f = FieldGradientInterpolator(5 * a, 0 * a, a, g, g, g, periodic_x=True)
    r = transport_tangents(f, [1, 1, 1], ds=0.37, max_length=20.0, method=method)
    np.testing.assert_array_equal(r.status, [1, 2])
    np.testing.assert_allclose(r.position, [[-4, 1, 0], [11, 1, 3]], atol=1.0e-13)
    np.testing.assert_allclose(r.length, np.sqrt(26) * np.array([1.0, 2.0]))
    r = transport_tangents(f, [1, 1, 1], ds=0.37, max_length=0.3, method=method)
    np.testing.assert_array_equal(r.status, 11)
    with pytest.raises(ValueError):
        transport_tangents(f, [1, 1, -1], ds=0.1, max_length=2.0)


@pytest.mark.parametrize("method", ["rk2", "rk45"])
def test_initial_tangent_curvature(method):
    g = np.linspace(-1, 1, 11)
    x, y, _z = np.meshgrid(g, g, g, indexing="ij")
    for sign in (-1, 1):
        f = FieldGradientInterpolator(1 + 0 * x, 0 * y, sign * x, g, g, g)
        r = transport_tangents(
            f, [0.0, 0.0, -1.0], ds=0.03, max_step=0.05, max_length=3.0, method=method
        )
        if sign < 0:
            np.testing.assert_array_equal(r.status, 1)
            np.testing.assert_array_equal(r.length, 0.0)
        else:
            np.testing.assert_array_equal(r.status, [5, 6])
            np.testing.assert_allclose(r.position[:, 2], -0.5, atol=0.001)


def test_corner_and_short_arc():
    g = np.arange(3.0)
    a = np.ones((3,) * 3)
    f = FieldGradientInterpolator(a, a, a, g, g, g)
    r = transport_tangents(f, [1.0, 1.0, 1.0], ds=0.3, max_length=5.0)
    np.testing.assert_array_equal(r.status, [5, 6])
    np.testing.assert_allclose(r.position, [[0] * 3, [2] * 3], atol=1.0e-14)
    assert np.all(r.length > 0.0)


def test_stagnation_is_not_a_face():
    g = np.linspace(-1.0, 1.0, 17)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    field = FieldGradientInterpolator(-x, -y, -z, g, g, g)
    r = transport_tangents(
        field, [0.32, 0.21, 0.17], max_length=4.0, ds=0.05, max_step=0.1
    )
    assert r.status[0] in (5, 6)
    assert r.status[1] in (8, 12, 14)
    assert np.linalg.norm(r.position[1]) < 1.0e-5


@pytest.mark.parametrize("method", ["rk2", "rk45"])
def test_oblique_footpoint_with_known_shear(method):
    g = np.linspace(-1.0, 1.0, 9)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    field = FieldGradientInterpolator(0.35 * y, 0 * x, 1 + 0 * z, g, g, g)
    q = np.array([0.15, 0.45, 0.17])
    r = transport_tangents(field, q, ds=0.13, max_length=4.0, method=method)
    np.testing.assert_array_equal(r.status, [1, 2])
    # Variation of a boundary footpoint is the projection along the ray.
    v = np.array([0.35 * q[1], 0, 1.0])
    for n, zf in enumerate([-1.0, 1.0]):
        np.testing.assert_allclose(r.position[n], q + v * (zf - q[2]), atol=2e-14)
        w = r.tangents[n]
        projected = w - w[:, 2, None] * v
        # The first seed vector is e_y because the y component is zero.
        np.testing.assert_allclose(
            projected[0], [0.35 * (zf - q[2]), 1.0, 0.0], atol=2e-14
        )
