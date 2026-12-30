"""Check the unit-field denominator against the original scalar Numba path."""

import numpy as np
from numba import njit

from fieldline_tracing_proto._kernels import _field_norm


@njit
def norms(points):
    actual = np.empty(len(points))
    reference = np.empty(len(points))
    for i in range(len(points)):
        x, y, z = points[i]
        actual[i] = _field_norm(x, y, z)
        reference[i] = np.hypot(np.hypot(x, y), z)
    return actual, reference


def test_norm_rounding_and_scale():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8192, 3))
    b = np.ldexp(a, rng.integers(-450, 450, (len(a), 1)))
    c = a.copy()
    c[:, 1] = np.nextafter(c[:, 0], np.inf)
    c[:, 2] = 0
    d = np.ldexp(a, rng.integers(-900, 900, a.shape))
    actual, reference = norms(np.vstack((a, b, c, d)))
    assert actual.tobytes() == reference.tobytes()


def test_norm_extremes_and_nonfinite_components():
    tiny = np.nextafter(0.0, 1.0)
    huge = np.finfo(float).max
    numbers = [0.0, -0.0, tiny, 1e-300, 1e-140, 1.0, 1e140, 1e300, huge, np.inf, np.nan]
    triples = np.array(np.meshgrid(numbers, numbers, numbers)).reshape(3, -1).T
    actual, reference = norms(triples)
    np.testing.assert_array_equal(actual, reference)
