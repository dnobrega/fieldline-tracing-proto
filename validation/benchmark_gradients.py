"""Run from the checkout with PYTHONPATH=src:. and a warmed Numba environment."""

import argparse
import json
from time import perf_counter

import numpy as np
from numba import get_num_threads, njit, threading_layer

from fieldline_tracing_proto import FieldGradientInterpolator, trace_field_lines
from validation.olshevsky.field import create_grid, olshevsky2020_field
from validation.olshevsky.reference import field_at, make_seeds


def log(**kw):
    print(json.dumps(kw), flush=True)


def relative(a, b):
    return float(np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()))


def normalized(b, j):
    mag = np.linalg.norm(b, axis=1)[:, None, None]
    u = b[:, :, None] / mag
    return (j - u * (u * j).sum(1, keepdims=True)) / mag


def errors(tag, where, fs, p, b, j):
    for name, f in fs.items():
        v, g = f(p)
        log(
            tag=tag,
            where=where,
            method=name,
            n=len(p),
            B=relative(v, b),
            J=relative(g, j),
            unit=relative(normalized(v, g), normalized(b, j)),
            p99=float(
                np.percentile(
                    np.linalg.norm(g - j, axis=(1, 2)) / np.linalg.norm(j, axis=(1, 2)),
                    99,
                )
            ),
        )


def build(tag, B, G, opts):
    fs = {}
    for m in ["cell", "nodal", "nodal_local", "nodal_local_cached"]:
        t = perf_counter()
        f = FieldGradientInterpolator(*B, *G, gradient=m, **opts)
        dt = perf_counter() - t
        fs[m] = f
        log(
            tag=tag,
            method=m,
            setup=dt,
            extra=sum(g.nbytes for g in f.nodes or ())
            + sum(a.nbytes for coeff in f.coeff or () for a in coeff)
            + 576 * get_num_threads() * int(f.cached),
        )
    return fs


def speed(tag, where, fs, p):
    a, j = fs["cell"](p)
    b, k = fs["nodal"](p)
    assert np.array_equal(a, b) and np.isfinite(j).all() and np.isfinite(k).all()
    v, local = fs["nodal_local"](p)
    w, cached = fs["nodal_local_cached"](p)
    assert np.array_equal(a, v) and np.array_equal(v, w)
    assert np.array_equal(local, cached)
    agreement = relative(local, k)
    del a, b, j, k, v, w, local, cached
    data = {m: [] for m in fs}
    for r in range(8):
        for m in list(fs)[:: 1 - 2 * (r % 2)]:
            t = perf_counter()
            out = fs[m](p)
            data[m].append(perf_counter() - t)
            del out
    log(
        tag=tag,
        where=where,
        n=len(p),
        seconds=data,
        ratio=float(np.median(data["nodal"]) / np.median(data["cell"])),
        local_vs_nodal=agreement,
        threads=get_num_threads(),
        layer=threading_layer(),
    )


@njit(cache=True)
def exact(p):
    b = np.empty_like(p)
    j = np.empty((len(p), 3, 3))
    for k in range(len(p)):
        b[k] = field_at(p[k])
        for i in range(3):
            v = p[k].astype(np.complex128)
            v[i] += 1j * 1e-25
            j[k, :, i] = field_at(v).imag / 1e-25
    return b, j


def abc(n):
    # Arnold-Beltrami-Childress field on a periodic cube.
    g = np.arange(n) * (2 * np.pi / n)
    x, y, z = np.meshgrid(g, g, g, indexing="ij", sparse=True)
    B = tuple(
        np.array(np.broadcast_to(a, (n,) * 3), dtype=np.float32, order="F")
        for a in (np.sin(z) + np.cos(y), np.sin(x) + np.cos(z), np.sin(y) + np.cos(x))
    )
    tag = f"abc{n}"
    fs = build(
        tag,
        B,
        (g,) * 3,
        {
            "periodic_x": True,
            "periodic_y": True,
            "periodic_z": True,
            "period": (2 * np.pi,) * 3,
        },
    )
    p = np.random.default_rng(42).uniform(0, 2 * np.pi, (65536, 3))
    x, y, z = p.T
    b = np.column_stack(
        [np.sin(z) + np.cos(y), np.sin(x) + np.cos(z), np.sin(y) + np.cos(x)]
    )
    j = np.zeros((len(p), 3, 3))
    j[:, 0, 1], j[:, 0, 2] = -np.sin(y), np.cos(z)
    j[:, 1, 0], j[:, 1, 2] = np.cos(x), -np.sin(z)
    j[:, 2, 0], j[:, 2, 1] = -np.sin(x), np.cos(y)
    errors(tag, "general", fs, p, b, j)
    speed(tag, "random", fs, random_points((g,) * 3))


def analytic(n):
    tag = f"nulls{n}"
    p, q, _ = make_seeds(65536, 256, 0.04)
    G = (create_grid(n),) * 3
    B = olshevsky2020_field(*G, dtype=np.float32)
    fs = build(tag, B, G, {})
    for label, v in [("general", p), ("near", q)]:
        errors(tag, label, fs, v, *exact(v))
    speed(tag, "random", fs, random_points(G))


def random_points(G):
    return np.random.default_rng(42).uniform(
        [g[0] for g in G], [g[-1] for g in G], (2**20, 3)
    )


def cbp(folder, snap):
    from bifrost_proto import BifrostData

    dd = BifrostData(fdir=folder)
    G = tuple(np.array(g, dtype=float) for g in (dd.get_x(), dd.get_y(), dd.get_z()))
    B = tuple(dd.get_var(key, snap, center=True) for key in ("b_x", "b_y", "b_z"))
    tag = f"cbp{snap}"
    opts = {"periodic_x": True, "periodic_y": True, "period": (32.0, 32.0, 0.0)}
    log(tag=tag, shape=B[0].shape, dtype=str(B[0].dtype), strides=B[0].strides)
    fs = build(tag, B, G, opts)
    speed(tag, "random", fs, random_points(G))
    p = random_points(G)[:65536]
    # Keep both probes inside the same cell.
    for i, g in enumerate(G):
        k = g.searchsorted(p[:, i])
        p[:, i] = 0.3 * g[k - 1] + 0.7 * g[k]
    b = fs["cell"](p)[0]
    j = np.stack(
        [
            (fs["cell"](p + d)[0] - fs["cell"](p - d)[0]) / 0.002
            for d in np.eye(3) * 0.001
        ],
        axis=-1,
    )
    errors(tag, "same_cell", fs, p, b, j)
    h = min(np.diff(g).min() for g in G)
    seeds = np.random.default_rng(101).uniform(0, 32, (8192, 3))
    seeds[:, 2] = 1.0
    result = trace_field_lines(
        *B,
        *G,
        seeds,
        ds=0.5 * h,
        max_length=2 * max(map(np.ptp, G)),
        max_steps=20000,
        save_stride=1,
        method="rk45",
        step_controller="damped",
        max_step=np.inf,
        rtol=1e-6,
        atol=1e-9 * h,
        dtype=np.float64,
        **opts,
    )
    path = np.column_stack([a[: 2**20] for a in (result.xfl, result.yfl, result.zfl)])
    speed(tag, "paths", fs, path)
    del fs
    for stride in [2, 3, 4]:
        coarse = tuple(g[::stride] for g in G)
        C = tuple(np.asfortranarray(v[::stride, ::stride, ::stride]) for v in B)
        models = build(tag + f"-{stride}", C, coarse, opts)
        rng = np.random.default_rng(45)
        ids = rng.integers(
            1, np.array([len(g) for g in coarse])[:, None] - 2, (3, 65536)
        ) * stride + rng.integers(1, stride, (3, 65536))
        p = np.column_stack([g[i] for g, i in zip(G, ids)])
        b = np.column_stack([v[tuple(ids)] for v in B])
        j = np.empty((len(p), 3, 3))
        for axis, g in enumerate(G):
            d = np.eye(3, dtype=int)[:, axis, None]
            l = g[ids[axis]] - g[ids[axis] - 1]
            r = g[ids[axis] + 1] - g[ids[axis]]
            for i, v in enumerate(B):
                c = b[:, i].astype(float)
                j[:, i, axis] = (
                    (v[tuple(ids + d)] - c) * l / r + (c - v[tuple(ids - d)]) * r / l
                ) / (l + r)
        errors(tag, f"withheld{stride}", models, p, b, j)
        del models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cbp")
    args = parser.parse_args()
    for m in ["cell", "nodal", "nodal_local", "nodal_local_cached"]:
        g = np.arange(8.0)
        a = np.ones((8,) * 3, dtype=np.float32, order="F")
        FieldGradientInterpolator(a, a, a, g, g, g, gradient=m)([[1.0, 2.0, 3.0]])
    if args.cbp:
        for snap in [0, 2500]:
            cbp(args.cbp, snap)
    else:
        for size in [64, 128, 256, 512]:
            analytic(size)
            abc(size)
