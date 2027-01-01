"""Independent continuous-field DOP853 check on the 14-null model."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from fieldline_tracing_proto import FieldGradientInterpolator
from validation.check_tangent_reference import rhs
from validation.olshevsky.field import DOMAIN, create_grid, olshevsky2020_field


def boundary(axis, which):
    def event(t, state):
        return state[axis] - DOMAIN[which]

    event.terminal = True
    event.direction = 2 * which - 1
    return event


def main():
    out = Path(os.environ["OUT"])
    p = np.load(out / "nulls-rk45-1.npz")["seeds"][:88]
    g = (create_grid(512),) * 3
    b, _ = FieldGradientInterpolator(*olshevsky2020_field(*g, dtype=np.float32), *g)(p)
    events = [boundary(a, s) for a in (2, 1, 0) for s in (0, 1)]
    refs = []
    for q, v in zip(p, b):
        u = v / np.linalg.norm(v)
        a = np.eye(3)[np.argmin(abs(u))]
        t = a - u * (a @ u)
        t /= np.linalg.norm(t)
        state = np.concatenate((q, t, np.cross(u, t)))
        for sign in (-1.0, 1.0):
            sol = solve_ivp(
                rhs,
                (0.0, sign * 4 * np.pi),
                state,
                method="DOP853",
                rtol=1.0e-10,
                atol=1.0e-12,
                max_step=0.04,
                events=events,
            )
            assert sol.success
            code = next((k + 1 for k, e in enumerate(sol.t_events) if len(e)), 11)
            refs.append((code, *sol.y[:, -1]))
    ref = np.array(refs).reshape(len(p), 2, 10)
    np.save(out / "continuous.npy", ref)
    for label, idx in [("general", slice(0, 32)), ("near", slice(32, 88))]:
        a = ref[idx]
        for method in ("rk2", "rk45"):
            for i in [0, 1]:
                r = np.load(out / f"nulls-{method}-{i}.npz")
                ok = (a[:, :, 0] == r["status"][idx]) & (a[:, :, 0] < 7)
                dist = np.linalg.norm(r["position"][idx][ok] - a[ok, 1:4], axis=1)
                e = np.linalg.norm(
                    r["tangents"][idx][ok].reshape(-1, 6) - a[ok, 4:], axis=1
                ) / np.linalg.norm(a[ok, 4:], axis=1)
                print(
                    json.dumps(
                        {
                            "group": label,
                            "method": method,
                            "cached": bool(i),
                            "total": int(ok.size),
                            "same_face": int(ok.sum()),
                            "mismatch": int(np.sum(a[:, :, 0] != r["status"][idx])),
                            "position": np.percentile(dist, [50, 99]).tolist(),
                            "tangent": np.percentile(e, [50, 99]).tolist(),
                        }
                    )
                )


if __name__ == "__main__":
    main()
