"""Reproduce the CBP initial-condition squashing maps."""

import os
from pathlib import Path

import numpy as np
from bifrost_proto import BifrostData

from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.squashing import project_squashing, squashing_factors
from fieldline_tracing_proto.tangents import transport_tangents

out = Path(os.environ["OUT"])


def planes():
    x = np.arange(512) / 16
    for name, y in [("xy", x), ("xz", np.linspace(0, 16, 257))]:
        a, b = np.meshgrid(x, y)
        yield (
            name,
            np.stack(
                (a, b, np.ones_like(a))
                if name == "xy"
                else (a, np.full_like(a, 16), b),
                axis=-1,
            ),
        )


def describe(v):
    return np.nanpercentile(v, [50, 95, 99, 100])


def maps(field, opts):
    for name, p in planes():
        r = squashing_factors(field, p, **opts)
        np.savez_compressed(out / f"{name}.npz", **vars(r), seeds=p)
        print(
            name,
            np.unique(r.status.reshape(-1, 2), axis=0, return_counts=True),
            describe(r.flux_error),
        )
        for a in [r.q, r.q_perp]:
            print(
                np.isfinite(a).sum(),
                describe(a),
                p[np.unravel_index(np.nanargmax(a), a.shape)],
            )


def conservation(field, opts, h):
    p = np.random.default_rng(42).uniform(0, 32, (2048, 3))
    p[:, 2] = 1.0
    for factor in [1.0, 0.25]:
        kw = dict(
            opts,
            max_step=h * factor,
            position_tol=h * 1e-7 * factor**2,
            tangent_tol=1e-6 * factor**2,
        )
        r = transport_tangents(field, p, **kw)
        a = project_squashing(field, r)
        if factor == 1:
            baseline = a
        else:
            print(
                "refinement",
                describe(abs(baseline.q / a.q - 1)),
                describe(abs(baseline.q_perp / a.q_perp - 1)),
            )
        k = kw.copy()
        del k["max_length"]
        mid = transport_tangents(field, p, length=2.0, **k)
        b = squashing_factors(field, mid.position, **kw)
        ok = (mid.status == 0) & (a.status[:, None, :] == b.status).all(axis=-1)
        print("arc", factor, ok.sum(), (mid.status == 0).sum())
        for u, v in [(a.q, b.q), (a.q_perp, b.q_perp)]:
            err = abs(v / u[:, None] - 1)[ok]
            print(np.isfinite(err).sum(), describe(err))


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(
        2, 2, figsize=(10, 8), height_ratios=[2, 1], layout="constrained"
    )
    for row, name in enumerate(["xy", "xz"]):
        with np.load(out / f"{name}.npz") as r:
            x, y = r["seeds"][..., 0], r["seeds"][..., row + 1]
            for col, key in enumerate(["q", "q_perp"]):
                a = ax[row, col]
                im = a.pcolormesh(
                    x,
                    y,
                    r[key],
                    cmap="inferno",
                    norm=LogNorm(2, 1e5),
                    shading="nearest",
                    rasterized=True,
                )
                a.set_aspect("equal")
                a.set_ylabel(["y (Mm)", "z (Mm)"][row])
                a.set_xticks(np.arange(0, 33, 4))
                a.set_yticks(np.arange(0, 33 - 16 * row, 4))
                a.set_facecolor("#47c8dc")
                if not row:
                    a.set_title([r"$Q$", r"$Q_\perp$"][col] + "   ·   z = 1 Mm")
                else:
                    a.set_title("y = 16 Mm")
                    a.set_xlabel("x (Mm)")
                    a.plot(16, 7.98663668, "o", ms=7, mec="cyan", mfc="none")
    fig.colorbar(im, ax=ax, extend="max", shrink=0.8, label="Squashing factor")
    fig.suptitle(
        "CBP   /   Snapshot 0      •      Cyan marks undefined values and the null",
        fontsize=13,
    )
    fig.savefig(out / "maps.png", dpi=220)
    fig.savefig(out / "preview.png", dpi=90)
    plt.close(fig)


def stress(field, opts, h):
    with np.load(out / "xz.npz") as data:
        mask = data["flux_error"] > 0.01
        p = data["seeds"][mask]
        a = squashing_factors(
            field,
            p,
            **dict(opts, max_step=h / 4, position_tol=h * 1e-9, tangent_tol=1e-8),
        )
        print(
            "XZ flux above 1%",
            len(p),
            describe(a.flux_error),
            describe(abs(data["q"][mask] / a.q - 1)),
            np.sum(np.any(a.status != data["status"][mask], axis=-1)),
        )


def main():
    out.mkdir(exist_ok=True, parents=True)
    dd = BifrostData(fdir=os.environ["CBP"])
    G = tuple(np.asarray(g, float) for g in (dd.get_x(), dd.get_y(), dd.get_z()))
    print([(len(g), g[0], g[-1]) for g in G], flush=True)
    B = tuple(dd.get_var(k, 0, center=True) for k in ("b_x", "b_y", "b_z"))
    for gradient in ("nodal_local_cached", "cell"):
        print(gradient)
        field = FieldGradientInterpolator(
            *B,
            *G,
            gradient=gradient,
            periodic_x=True,
            periodic_y=True,
            period=(32.0, 32.0, 0.0),
        )
        h = min(np.diff(g).min() for g in G)
        opts = {
            "ds": h / 4,
            "max_step": h,
            "position_tol": h * 1e-7,
            "tangent_tol": 1e-6,
            "max_length": 2 * max(map(np.ptp, G)),
            "max_steps": 150000,
        }

        if gradient == "nodal_local_cached":
            maps(field, opts)
            plot()
            stress(field, opts, h)
        conservation(field, opts, h)


if __name__ == "__main__":
    main()
