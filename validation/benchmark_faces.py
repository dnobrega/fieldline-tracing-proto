"""Full boundary transport, both directions, on native XYZ grids."""

import json
import os
from time import perf_counter

import numpy as np

from fieldline_tracing_proto import FieldGradientInterpolator as F
from fieldline_tracing_proto.tangents import transport_tangents as run
from validation.olshevsky.field import create_grid, olshevsky2020_field
from validation.olshevsky.reference import make_seeds


def log(**kw):
    print(json.dumps(kw), flush=True)


def bench(tag, B, G, p, L, opts):
    fields = [F(*B, *G, gradient=m, **opts) for m in ["cell", "nodal_local_cached"]]
    h = min(np.diff(g).min() for g in G)
    for method in ["rk2", "rk45"]:
        kw = {
            "method": method,
            "ds": h * 0.5,
            "max_length": L,
            "max_step": 2 * h,
            "position_tol": 1.0e-6 * h,
            "tangent_tol": 1.0e-5,
        }
        for f in fields:
            run(f, p[:4], **kw)
        timings = [[], []]
        results = [None, None]
        for j in range(4):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                start = perf_counter()
                results[i] = run(fields[i], p, **kw)
                timings[i].append(perf_counter() - start)
        for i, r in enumerate(results):
            ok = (r.status >= 1) & (r.status <= 6)
            for code in range(1, 7):
                axis = (6 - code) // 2
                assert np.all(
                    r.position[r.status == code, axis] == G[axis][0 if code % 2 else -1]
                )
            assert np.isfinite(r.tangents[ok]).all()
            log(
                tag=tag,
                method=method,
                cached=bool(i),
                times=timings[i],
                seconds=float(np.median(timings[i])),
                seeds=len(p),
                length=L,
                steps=r.steps.mean(),
                reject=r.rejected.mean(),
                nfev=r.nfev.mean(),
                exits=np.bincount(r.status.ravel()).tolist(),
                complete=int(ok.sum()),
            )
            np.savez(
                os.path.join(os.environ["OUT"], f"{tag}-{method}-{i}.npz"),
                **vars(r),
                seeds=p,
            )
    for i, f in enumerate(fields):
        ref = run(
            f,
            p[:64],
            method="rk45",
            ds=h / 4,
            max_step=h / 4,
            position_tol=h * 1.0e-8,
            tangent_tol=1.0e-7,
            max_length=L,
            max_steps=150000,
        )
        np.savez(os.path.join(os.environ["OUT"], f"{tag}-ref-{i}.npz"), **vars(ref))
        for method in ("rk2", "rk45"):
            with np.load(
                os.path.join(os.environ["OUT"], f"{tag}-{method}-{i}.npz")
            ) as z:
                status = z["status"][:64]
                ok = (status == ref.status) & (status <= 6) & (status > 0)
                e = np.linalg.norm(
                    z["tangents"][:64][ok] - ref.tangents[ok], axis=(-1, -2)
                ) / np.linalg.norm(ref.tangents[ok], axis=(-1, -2))
                d = np.linalg.norm(z["position"][:64][ok] - ref.position[ok], axis=-1)
                log(
                    tag=tag,
                    method=method,
                    cached=bool(i),
                    same_face=int(ok.sum()),
                    mismatch=int((status != ref.status).sum()),
                    ref_status=np.bincount(ref.status.ravel()).tolist(),
                    distance=np.percentile(d, [50, 99]).tolist(),
                    tangent=np.percentile(e, [50, 99]).tolist(),
                )


def main():
    g = (create_grid(512),) * 3
    seeds, near, _ = make_seeds(456, 4, 0.04)
    bench(
        "nulls",
        olshevsky2020_field(*g, dtype=np.float32),
        g,
        np.vstack([seeds[:32], near, seeds[32:]]),
        4 * np.pi,
        {},
    )
    if "CBP" not in os.environ:
        return
    from bifrost_proto import BifrostData

    dd = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.array(v, dtype=float) for v in (dd.get_x(), dd.get_y(), dd.get_z()))
    p = np.random.default_rng(101).uniform(0, 32, (1024, 3))
    p[:, 2] = 1.0
    for snap in (0, 2500):
        bench(
            f"cbp{snap}",
            tuple(dd.get_var(key, snap, center=True) for key in ("b_x", "b_y", "b_z")),
            G,
            p,
            2 * max(map(np.ptp, G)),
            {"periodic_x": True, "periodic_y": True, "period": (32.0, 32.0, 0.0)},
        )


if __name__ == "__main__":
    main()
