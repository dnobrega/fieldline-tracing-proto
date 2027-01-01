"""Refinement study at the same near-null seeds and CBP endpoints."""

import json
import os
from pathlib import Path

import numpy as np

from fieldline_tracing_proto import FieldGradientInterpolator, trace_field_lines
from fieldline_tracing_proto.tangents import transport_tangents
from validation.olshevsky.field import create_grid, olshevsky2020_field
from validation.olshevsky.reference import make_seeds


def near(out):
    ref = np.load(out / "continuous.npy")[32:]
    q = make_seeds(456, 4, 0.04)[1]
    for size in (128, 256, 512):
        g = (create_grid(size),) * 3
        h = g[0][1] - g[0][0]
        field = FieldGradientInterpolator(
            *olshevsky2020_field(*g, dtype=np.float32),
            *g,
            gradient="nodal_local_cached",
        )
        for cap, tol in [(2.0, 1.0e-5), (0.25, 1.0e-7)]:
            r = transport_tangents(
                field,
                q,
                method="rk45",
                ds=h * 0.25 if cap < 1 else h * 0.5,
                max_length=4 * np.pi,
                max_step=h * cap,
                position_tol=h * tol * 0.1,
                tangent_tol=tol,
                max_steps=150000,
            )
            ok = (r.status == ref[:, :, 0]) & (r.status < 7)
            e = np.linalg.norm(
                r.tangents[ok].reshape(-1, 6) - ref[ok, 4:], axis=1
            ) / np.linalg.norm(ref[ok, 4:], axis=1)
            print(
                json.dumps(
                    {
                        "size": size,
                        "cap": cap,
                        "matched": int(ok.sum()),
                        "mismatch": int((r.status != ref[:, :, 0]).sum()),
                        "relative": np.percentile(e, [50, 99, 100]).tolist(),
                    }
                ),
                flush=True,
            )


def cbp(out):
    from bifrost_proto import BifrostData

    dd = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.array(v, dtype=float) for v in (dd.get_x(), dd.get_y(), dd.get_z()))
    h = min(np.diff(g).min() for g in G)
    for snap in (0, 2500):
        B = tuple(dd.get_var(key, snap, center=True) for key in ("b_x", "b_y", "b_z"))
        r = np.load(out / f"cbp{snap}-rk45-1.npz")
        opts = {
            "periodic_x": True,
            "periodic_y": True,
            "periodic_z": False,
            "period": (32.0, 32.0, 0.0),
        }
        a = trace_field_lines(
            *B,
            *G,
            r["seeds"],
            method="rk45",
            step_controller="damped",
            max_step=h / 2,
            ds=h / 4,
            rtol=1.0e-9,
            atol=h * 1.0e-11,
            max_steps=100000,
            save_stride=100000,
            max_length=2 * max(map(np.ptp, G)),
            wrap_output=False,
            dtype=np.float64,
            **opts,
        )
        faces = np.column_stack((a.exit_faces_minus, a.exit_faces_plus))
        ends = np.stack([a.endpoints_minus, a.endpoints_plus], axis=1)
        for method in ("rk2", "rk45"):
            for i in [0, 1]:
                r = np.load(out / f"cbp{snap}-{method}-{i}.npz")
                ok = (faces == r["status"]) & (faces > 0)
                d = r["position"][ok] - ends[ok]
                d[:, :2] -= 32 * np.rint(d[:, :2] / 32)
                print(
                    json.dumps(
                        {
                            "snap": snap,
                            "method": method,
                            "cached": bool(i),
                            "matched": int(ok.sum()),
                            "ref_incomplete": int((faces == 0).sum()),
                            "other_face": int(
                                ((faces > 0) & (r["status"] < 7) & ~ok).sum()
                            ),
                            "metres": np.percentile(
                                np.linalg.norm(d, axis=1) * 1.0e6, [50, 99, 100]
                            ).tolist(),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    out = Path(os.environ["OUT"])
    near(out)
    if "CBP" in os.environ:
        cbp(out)
