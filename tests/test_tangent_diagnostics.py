import numpy as np
import pytest

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.squashing import squashing_factors
from fieldline_tracing_proto.tangents import RK45Diagnostics, transport_tangents


def test_rejection_sources():
    g = np.linspace(-2, 2, 17)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    field = FieldGradientInterpolator(
        x, -y, np.ones_like(z), g, g, g, gradient="nodal_local_cached"
    )
    p = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.4], [0.4, 0.2, 0.1]])
    opts = {"ds": 1.1, "max_length": 5.0}
    for pt, tt, key in [
        (1e-10, 1e3, "position_only"),
        (1e3, 1e-10, "tangents_only"),
        (1e-10, 1e-10, "both"),
    ]:
        d = RK45Diagnostics()
        kw = dict(opts, position_tol=pt, tangent_tol=tt)
        r = transport_tangents(field, p, **kw)
        a = transport_tangents(field, p, diagnostics=d, **kw)
        for k, v in vars(r).items():
            np.testing.assert_array_equal(v, getattr(a, k))
        assert d.rejected == r.rejected.sum()
        assert d.nfev == r.nfev.sum()
        assert d.accepted == r.steps.sum()
        assert getattr(d, key) > 0
        if key != "both":
            assert d.both == 0
        b = RK45Diagnostics()
        squashing_factors(field, p, block_size=2, diagnostics=b, **kw)
        assert b == d
    with pytest.raises(ValueError, match="RK45Diagnostics"):
        transport_tangents(field, p, method="rk2", diagnostics=d, **opts)
