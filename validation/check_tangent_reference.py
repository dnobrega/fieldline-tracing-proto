"""Cross-check a fixed physical arc against the continuous 14-null model."""

import json

import numpy as np
from scipy.integrate import solve_ivp

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.tangents import transport_tangents
from validation.benchmark_gradients import exact
from validation.olshevsky.field import create_grid, olshevsky2020_field
from validation.olshevsky.reference import make_seeds


def rhs(_, state):
    b, j = exact(state[None, :3].copy())
    mag = np.linalg.norm(b)
    u = b[0] / mag
    t = state[3:].reshape(2, 3) @ j[0].T
    return np.concatenate((u, ((t - np.outer(t @ u, u)) / mag).ravel()))


def main():
    g = (create_grid(512),) * 3
    B = olshevsky2020_field(*g, dtype=np.float32)
    general, near, _ = make_seeds(64, 4, 0.04)
    for label, q, L in [("general", general, 0.08), ("near", near, 0.015)]:
        f = FieldGradientInterpolator(*B, *g)
        b, _ = f(q)
        refs = []
        for point, vec in zip(q, b):
            u = vec / np.linalg.norm(vec)
            a = np.eye(3)[np.argmin(abs(u))]
            t = a - u * (a @ u)
            t /= np.linalg.norm(t)
            state = np.concatenate((point, t, np.cross(u, t)))
            for sign in (-1, 1):
                sol = solve_ivp(
                    rhs,
                    (0.0, sign * L),
                    state,
                    method="DOP853",
                    rtol=1.0e-11,
                    atol=1.0e-13,
                )
                assert sol.success
                refs.append(sol.y[3:, -1])
        ref = np.asarray(refs)
        for gradient in ("cell", "nodal_local_cached"):
            field = FieldGradientInterpolator(*B, *g, gradient=gradient)
            h = g[0][1] - g[0][0]
            for method in ("rk2", "rk45"):
                r = transport_tangents(
                    field,
                    q,
                    method=method,
                    length=L,
                    ds=h * 0.5,
                    max_step=2 * h,
                    position_tol=h * 1.0e-6,
                    tangent_tol=1.0e-5,
                )
                assert np.all(r.status == 0)
                e = np.linalg.norm(
                    r.tangents.reshape(-1, 6) - ref, axis=1
                ) / np.linalg.norm(ref, axis=1)
                print(
                    json.dumps(
                        {
                            "group": label,
                            "gradient": gradient,
                            "method": method,
                            "median": np.median(e),
                            "p99": np.percentile(e, 99),
                        }
                    )
                )


if __name__ == "__main__":
    main()
