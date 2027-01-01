"""Refine all evolved CBP seeds and audit endpoint outliers."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from bifrost_proto import BifrostData

from fieldline_tracing_proto import FieldGradientInterpolator, trace_field_lines
from fieldline_tracing_proto.tangents import transport_tangents


def main():
    out = Path(os.environ["OUT"])
    dd = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.array(v, dtype=float) for v in (dd.get_x(), dd.get_y(), dd.get_z()))
    h = min(np.diff(g).min() for g in G)
    B = tuple(dd.get_var(key, 2500, center=True) for key in ("b_x", "b_y", "b_z"))
    r = np.load(out / "cbp2500-rk45-1.npz")
    q = r["seeds"]
    opts = {
        "periodic_x": True,
        "periodic_y": True,
        "periodic_z": False,
        "period": (32.0, 32.0, 0.0),
    }
    L = 2 * max(map(np.ptp, G))

    def ref(p, tol, cap):
        a = trace_field_lines(
            *B,
            *G,
            p,
            method="rk45",
            step_controller="damped",
            max_step=h * cap,
            ds=h / 4,
            rtol=tol,
            atol=h * tol * 0.01,
            max_steps=150000,
            save_stride=150000,
            max_length=L,
            wrap_output=False,
            dtype=np.float64,
            **opts,
        )
        return np.column_stack((a.exit_faces_minus, a.exit_faces_plus)), np.stack(
            [a.endpoints_minus, a.endpoints_plus], axis=1
        )

    faces, ends = ref(q, 1.0e-9, 0.5)

    def dist(a, b):
        d = a - b
        d[..., :2] -= 32 * np.rint(d[..., :2] / 32)
        return np.linalg.norm(d, axis=-1) * 1.0e6

    f = FieldGradientInterpolator(*B, *G, gradient="nodal_local_cached", **opts)
    ids = np.flatnonzero(((dist(r["position"], ends) > 10000) & (faces != 0)).any(1))
    faces2, ends2 = ref(q[ids], 1.0e-11, 0.125)
    print(
        json.dumps(
            {
                "outlier_seeds": ids.tolist(),
                "reference_drift_m": float(np.max(dist(ends[ids], ends2))),
                "same": bool(np.array_equal(faces[ids], faces2)),
            }
        ),
        flush=True,
    )
    for cap, pos, tan in [
        (1.0, 1.0e-7, 1.0e-6),
        (0.5, 1.0e-8, 1.0e-7),
        (0.25, 1.0e-9, 1.0e-8),
    ]:
        t = perf_counter()
        a = transport_tangents(
            f,
            q,
            ds=h / 4,
            max_step=h * cap,
            position_tol=h * pos,
            tangent_tol=tan,
            max_steps=150000,
            max_length=L,
        )
        dt = perf_counter() - t
        ok = (faces == a.status) & (faces > 0)
        d = dist(a.position, ends)
        print(
            json.dumps(
                {
                    "cap": cap,
                    "pos": pos,
                    "tan": tan,
                    "seconds": dt,
                    "matched": int(ok.sum()),
                    "distance_m": np.percentile(d[ok], [50, 99, 100]).tolist(),
                    "worst": int(np.argmax(np.where(ok, d, 0)) // 2),
                    "vs_tighter_max_m": float(np.max(dist(a.position[ids], ends2))),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
