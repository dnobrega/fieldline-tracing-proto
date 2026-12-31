"""Joint field and spatial Jacobian evaluation on XYZ grids."""

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from .grid import (
    _apply_indices,
    _axis_cell,
    _inv_spacing,
    _weights,
    is_uniform_grid,
    lookup_table,
    prepare_periods,
    validate_cartesian_grid,
)


def _coefficients(g, period):
    """Three-node derivative as a weighted sum of two differences."""
    n = len(g)
    i = np.arange(n)
    if period:
        m = n - int(period == g[-1] - g[0])
        if m < 3:
            raise ValueError("Periodic nodal gradients need three distinct nodes.")
        i %= m
        a, b = (i - 1) % m, (i + 1) % m
        l = g[i] - g[a] + period * (i == 0)
        r = g[b] - g[i] + period * (i == m - 1)
        return a, b, -r / (l * (l + r)), l / (r * (l + r))
    if n == 2:
        return i[::-1], i, 1 / (g[::-1] - g), np.zeros(n)
    a, b = i - 1, i + 1
    a[0], b[0], a[-1], b[-1] = 1, 2, n - 3, n - 2
    da, db = g[a] - g, g[b] - g
    return a, b, db / (da * (db - da)), da / (db * (da - db))


@njit(cache=True, parallel=True)
def _differentiate(f, coeff, out, fastest):
    # Differentiate along the first or last axis to keep unit stride inside.
    a, b, u, v = coeff
    if fastest:
        for i in prange(f.shape[0]):
            for j in range(f.shape[1]):
                for k in range(f.shape[2]):
                    c = np.float64(f[i, j, k])
                    out[i, j, k] = u[k] * (f[i, j, a[k]] - c) + v[k] * (
                        f[i, j, b[k]] - c
                    )
        return
    for i in prange(f.shape[0]):
        for j in range(f.shape[1]):
            for k in range(f.shape[2]):
                c = np.float64(f[i, j, k])
                out[i, j, k] = u[i] * (f[a[i], j, k] - c) + v[i] * (f[b[i], j, k] - c)


def _nodes(fields, grids, periods):
    result = []
    coeff = [_coefficients(g, p) for g, p in zip(grids, periods)]
    for f in fields:
        for i in range(3):
            out = np.empty_like(f)
            axes = [i] + sorted(
                (j for j in range(3) if j != i), key=lambda j: -abs(f.strides[j])
            )
            fastest = abs(f.strides[i]) == f.itemsize
            if fastest:
                axes = axes[1:] + [i]
            _differentiate(f.transpose(axes), coeff[i], out.transpose(axes), fastest)
            result.append(out)
    return tuple(result)


@njit(cache=True, forceinline=True)
def _cell(g, q, p, uniform, inv, table):
    i, t = _axis_cell(g, q, p > 0, uniform, inv, p, table)
    if i < 0:
        return -1, -1, 0.0, 0.0
    j = i + 1 if i + 1 < len(g) else 0
    h = g[j] - g[i] if j else g[0] + p - g[i]
    return i, j, t, h


@njit(cache=True, forceinline=True)
def _bilinear(a, b, c, d, t, u):
    return (1 - u) * ((1 - t) * a + t * b) + u * ((1 - t) * c + t * d)


@njit(cache=True, forceinline=True)
def _row(f, ix, iy, iz, jx, jy, jz, x, y, z, hx, hy, hz):
    a, b = np.float64(f[ix, iy, iz]), np.float64(f[jx, iy, iz])
    c, d = np.float64(f[ix, jy, iz]), np.float64(f[jx, jy, iz])
    e, r = np.float64(f[ix, iy, jz]), np.float64(f[jx, iy, jz])
    s, t = np.float64(f[ix, jy, jz]), np.float64(f[jx, jy, jz])
    return (
        _bilinear(b - a, d - c, r - e, t - s, y, z) / hx,
        _bilinear(c - a, d - b, s - e, t - r, x, z) / hy,
        _bilinear(e - a, r - b, s - c, t - d, x, y) / hz,
    )


@njit(cache=True, forceinline=True)
def _slopes(f, i, j, y, z, c):
    """Two endpoint derivatives on a parallel edge, in physical units."""
    a, b, u, v = c
    lo = np.float64(f[i, y, z])
    hi = np.float64(f[j, y, z])
    return (
        u[i] * (f[a[i], y, z] - lo) + v[i] * (f[b[i], y, z] - lo),
        u[j] * (f[a[j], y, z] - hi) + v[j] * (f[b[j], y, z] - hi),
    )


@njit(cache=True, forceinline=True)
def _edges(f, i, j, y, Y, z, Z, c):
    a, b = _slopes(f, i, j, y, z, c)
    d, e = _slopes(f, i, j, Y, z, c)
    h, r = _slopes(f, i, j, y, Z, c)
    m, n = _slopes(f, i, j, Y, Z, c)
    return a, b, d, e, h, r, m, n


@njit(cache=True, forceinline=True)
def _blend(d, x, y, z):
    return _bilinear(
        d[0] * (1 - x) + d[1] * x,
        d[2] * (1 - x) + d[3] * x,
        d[4] * (1 - x) + d[5] * x,
        d[6] * (1 - x) + d[7] * x,
        y,
        z,
    )


@njit(cache=True, forceinline=True)
def _axis(f, i, j, y, Y, z, Z, c, tx, ty, tz, cache, row):
    d = _edges(f, i, j, y, Y, z, Z, c)
    if cache.size:
        for k in range(8):
            cache[k, row] = d[k]
    return _blend(d, tx, ty, tz)


@njit(cache=True, forceinline=True)
def _reuse(cache, x, y, z, k, jac):
    for i in range(3):
        jac[k, i, 0] = _blend(cache[:, 3 * i], x, y, z)
        jac[k, i, 1] = _blend(cache[:, 3 * i + 1], y, x, z)
        jac[k, i, 2] = _blend(cache[:, 3 * i + 2], z, x, y)


@njit(cache=True, forceinline=True)
def _component(f, fy, fz, i, cell, w, nodes, cx, cy, cz, cache, k, values, jac):
    ix, jx, iy, jy, iz, jz, x, y, z, hx, hy, hz = cell
    values[k, i] = _apply_indices(f, ix, iy, iz, jx, jy, jz, w)
    if cx is not None:
        jac[k, i, 0] = _axis(f, ix, jx, iy, jy, iz, jz, cx, x, y, z, cache, 3 * i)
        jac[k, i, 1] = _axis(fy, iy, jy, ix, jx, iz, jz, cy, y, x, z, cache, 3 * i + 1)
        jac[k, i, 2] = _axis(fz, iz, jz, ix, jx, iy, jy, cz, z, x, y, cache, 3 * i + 2)
    elif nodes is None:
        jac[k, i, 0], jac[k, i, 1], jac[k, i, 2] = _row(
            f, ix, iy, iz, jx, jy, jz, x, y, z, hx, hy, hz
        )
    else:
        for j in range(3):
            jac[k, i, j] = _apply_indices(nodes[3 * i + j], ix, iy, iz, jx, jy, jz, w)


@njit(cache=True, parallel=True)
def _sample(
    bx,
    by,
    bz,
    yx,
    yy,
    yz,
    zx,
    zy,
    zz,
    grids,
    periods,
    uniform,
    inv,
    tables,
    nodes,
    cx,
    cy,
    cz,
    caches,
    points,
    values,
    jac,
):
    # Private last-cell state per contiguous chunk. No sharing across calls.
    hits = 0
    # Amortize dispatch for long streams and split short batches across workers.
    chunk = min(2048, max(1, (len(points) + len(caches) - 1) // len(caches)))
    for block in prange((len(points) + chunk - 1) // chunk):
        cache = caches[get_thread_id()]
        last = (-1, -1, -1)
        for k in range(block * chunk, min(len(points), (block + 1) * chunk)):
            ix, jx, x, hx = _cell(
                grids[0], points[k, 0], periods[0], uniform[0], inv[0], tables[0]
            )
            iy, jy, y, hy = _cell(
                grids[1], points[k, 1], periods[1], uniform[1], inv[1], tables[1]
            )
            iz, jz, z, hz = _cell(
                grids[2], points[k, 2], periods[2], uniform[2], inv[2], tables[2]
            )
            if ix < 0 or iy < 0 or iz < 0:
                values[k, :] = np.nan
                jac[k, :, :] = np.nan
                continue
            w = _weights(x, y, z)

            hit = last == (ix, iy, iz)
            if cache.size:
                hits += int(hit)
            last = (ix, iy, iz)
            if hit and cache.size:
                values[k, 0] = _apply_indices(bx, ix, iy, iz, jx, jy, jz, w)
                values[k, 1] = _apply_indices(by, ix, iy, iz, jx, jy, jz, w)
                values[k, 2] = _apply_indices(bz, ix, iy, iz, jx, jy, jz, w)
                _reuse(cache, x, y, z, k, jac)
                continue
            cell = ix, jx, iy, jy, iz, jz, x, y, z, hx, hy, hz
            _component(bx, yx, zx, 0, cell, w, nodes, cx, cy, cz, cache, k, values, jac)
            _component(by, yy, zy, 1, cell, w, nodes, cx, cy, cz, cache, k, values, jac)
            _component(bz, yz, zz, 2, cell, w, nodes, cx, cy, cz, cache, k, values, jac)
    return hits


class FieldGradientInterpolator:
    """Prepare a reusable trilinear B and dB_i/dx_j evaluator.

    'cell' differentiates the interpolant. 'nodal_local' evaluates nodal
    differences on demand. 'nodal_local_cached' reuses the most recent
    cell. 'nodal' stores nine derivative volumes. Keep inputs unchanged.
    """

    def __init__(
        self,
        bx,
        by,
        bz,
        x,
        y,
        z,
        *,
        gradient="cell",
        periodic_x=False,
        periodic_y=False,
        periodic_z=False,
        period=None,
        periodic_convention="endpoint_excluded",
    ):
        if gradient not in ("cell", "nodal", "nodal_local", "nodal_local_cached"):
            raise ValueError("Unknown gradient method.")
        fields = tuple(np.asarray(f) for f in (bx, by, bz))
        if any(
            f.ndim != 3
            or f.shape != fields[0].shape
            or f.dtype not in (np.float32, np.float64)
            for f in fields
        ):
            raise ValueError("Expected three float32/64 arrays of equal XYZ shape.")
        self.fields = tuple(f.view() for f in fields)
        for f in self.fields:
            f.flags.writeable = False
        # Move the differentiated dimension first without copying data.
        self.y_first = tuple(f.transpose(1, 0, 2) for f in self.fields)
        self.z_first = tuple(f.transpose(2, 0, 1) for f in self.fields)
        self.last_hits = 0
        raw = tuple(np.asarray(g) for g in (x, y, z))
        grids = tuple(np.ascontiguousarray(g, dtype=np.float64) for g in raw)
        validate_cartesian_grid(fields[0].shape, *grids)
        self.grids = grids
        flags = (periodic_x, periodic_y, periodic_z)
        self.periods = prepare_periods(raw, flags, period, periodic_convention)
        self.uniform = tuple(is_uniform_grid(g) for g in raw)
        self.inv = tuple(_inv_spacing(g) for g in grids)
        self.tables = tuple(lookup_table(g, u) for g, u in zip(grids, self.uniform))
        self.cached = gradient == "nodal_local_cached"
        self.coeff = (
            tuple(_coefficients(g, p) for g, p in zip(grids, self.periods))
            if gradient.startswith("nodal_local")
            else None
        )
        if (
            gradient == "nodal"
            and len(
                {(f.dtype, f.flags.c_contiguous, f.flags.f_contiguous) for f in fields}
            )
            > 1
        ):
            raise ValueError("Global nodal storage requires matching dtype and layout.")
        self.nodes = (
            _nodes(self.fields, grids, self.periods) if gradient == "nodal" else None
        )

    def __call__(self, points):
        """Return float64 arrays of shape (...,3) and (...,3,3)."""
        p = np.asarray(points, dtype=np.float64)
        if p.shape[-1:] != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite points with shape (...,3).")
        flat = np.ascontiguousarray(p.reshape(-1, 3))
        b = np.empty_like(flat)
        j = np.empty((len(flat), 3, 3))
        self.last_hits = _sample(
            *self.fields,
            *self.y_first,
            *self.z_first,
            self.grids,
            self.periods,
            self.uniform,
            self.inv,
            self.tables,
            self.nodes,
            *(self.coeff or (None,) * 3),
            np.empty((get_num_threads(), 8 if self.cached else 0, 9)),
            flat,
            b,
            j,
        )
        return b.reshape(p.shape), j.reshape(p.shape + (3,))
