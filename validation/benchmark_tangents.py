"""Fixed-arc tangent integration on the 14-null model and CBP snapshots."""

import json
import os
from time import perf_counter

import numpy as np

from fieldline_tracing_proto import FieldGradientInterpolator as F
from fieldline_tracing_proto.tangents import transport_tangents as run
from validation.olshevsky.field import create_grid, olshevsky2020_field
from validation.olshevsky.reference import make_seeds


def bench(tag, B, G, p, L, opts):
    fields = [F(*B, *G, gradient=m, **opts) for m in ["cell", "nodal_local_cached"]]
    h = min(np.diff(g).min() for g in G)
    cap = 2 * h
    for method in ["rk2", "rk45"]:
        kw = {
            "method": method,
            "ds": h * 0.5,
            "length": L,
            "max_step": cap,
            "position_tol": 1.0e-6 * h,
            "tangent_tol": 1.0e-5,
        }
        for f in fields:
            run(f, p[:16], **kw)
        timings = [[], []]
        results = [None, None]
        for j in range(8):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                start = perf_counter()
                results[i] = run(fields[i], p, **kw)
                timings[i].append(perf_counter() - start)
        for i, r in enumerate(results):
            ok = r.status == 0
            assert np.all(ok)
            print(
                json.dumps(
                    {
                        "tag": tag,
                        "method": method,
                        "cached": bool(i),
                        "times": timings[i],
                        "seconds": float(np.median(timings[i])),
                        "seeds": len(p),
                        "length": L,
                        "steps": r.steps.mean(),
                        "reject": r.rejected.mean(),
                        "nfev": r.nfev.mean(),
                        "maxsteps": int(r.steps.max()),
                    }
                ),
                flush=True,
            )
        for i, f in enumerate(fields):
            ref = run(f, p[:128], method="rk2", length=L, ds=h / 256)
            check = run(f, p[:128], method="rk2", length=L, ds=h / 128)
            assert np.all(ref.status == 0) and np.all(check.status == 0)
            drift = np.linalg.norm(
                ref.tangents - check.tangents, axis=(-1, -2)
            ) / np.linalg.norm(ref.tangents, axis=(-1, -2))
            r = results[i]
            err = np.linalg.norm(
                r.tangents[:128] - ref.tangents, axis=(-1, -2)
            ) / np.linalg.norm(ref.tangents, axis=(-1, -2))
            print(
                json.dumps(
                    {
                        "tag": tag,
                        "method": method,
                        "cached": bool(i),
                        "relative_median": np.median(err),
                        "reference_shift_median": np.median(drift),
                        "reference_shift_p99": np.percentile(drift, 99),
                        "relative_p99": np.percentile(err, 99),
                    }
                ),
                flush=True,
            )
        plain = F(*B, *G, gradient="nodal_local", **opts)
        ref = run(plain, p[:128], **kw)
        for k, v in vars(ref).items():
            np.testing.assert_array_equal(v, getattr(results[1], k)[:128])


def main():
    g = (create_grid(512),) * 3
    seeds = make_seeds(8192, 128, 0.04)[0]
    bench("nulls", olshevsky2020_field(*g, dtype=np.float32), g, seeds, 0.08, {})
    if "CBP" not in os.environ:
        return
    from bifrost_proto import BifrostData

    dd = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.array(v, dtype=float) for v in (dd.get_x(), dd.get_y(), dd.get_z()))
    p = np.random.default_rng(101).uniform(0, 32, (8192, 3))
    p[:, 2] = 1.0
    for snap in (0, 2500):
        bench(
            f"cbp{snap}",
            tuple(dd.get_var(key, snap, center=True) for key in ("b_x", "b_y", "b_z")),
            G,
            p,
            2.0,
            {"periodic_x": True, "periodic_y": True, "period": (32.0, 32.0, 0.0)},
        )


if __name__ == "__main__":
    main()
