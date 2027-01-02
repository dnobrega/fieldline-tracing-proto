"""Reproduce the two CBP rejection censuses without storing paths."""

import hashlib
import os

import numpy as np
from bifrost_proto import BifrostData

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.tangents import RK45Diagnostics, transport_tangents


def main():
    d = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.array(g, float) for g in (d.get_x(), d.get_y(), d.get_z()))
    h = min(d.get_dx1d().min(), d.get_dy1d().min(), d.get_dz1d().min())
    p = np.array(np.meshgrid(G[0], G[1], [1.0], indexing="ij")).reshape(3, -1).T.copy()
    kw = {
        "ds": h / 4,
        "max_step": h,
        "position_tol": h * 1e-7,
        "tangent_tol": 1e-6,
        "max_length": 2 * max(map(np.ptp, G)),
        "max_steps": 150000,
    }
    for snap in (0, 1210):
        field = FieldGradientInterpolator(
            *(d.get_var(k, snap, center=True) for k in ("b_x", "b_y", "b_z")),
            *G,
            gradient="nodal_local_cached",
            periodic_x=True,
            periodic_y=True,
            period=(32.0, 32.0, 0.0),
        )
        digest = hashlib.sha256()
        kw["diagnostics"] = RK45Diagnostics()
        for i in range(0, len(p), 16384):
            r = transport_tangents(field, p[i : i + 16384], **kw)
            for v in vars(r).values():
                digest.update(v.tobytes())
        print(snap, len(p), digest.hexdigest())
        print(kw["diagnostics"])
        del field


if __name__ == "__main__":
    main()
