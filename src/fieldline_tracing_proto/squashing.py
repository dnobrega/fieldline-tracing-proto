"""Experimental boundary and perpendicular squashing from one transport."""

from dataclasses import dataclass

import numpy as np

from .tangents import transport_tangents


@dataclass(frozen=True)
class SquashingResult:
    q: np.ndarray
    q_perp: np.ndarray
    status: np.ndarray
    flux_error: np.ndarray


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _factor(w, normal):
    # Independent isotropic scaling at each end cancels in Q.
    scale = np.max(np.abs(w), axis=(-2, -1), keepdims=True)
    w = w / scale
    u, v = w[:, :, 0], w[:, :, 1]
    area = _dot(np.cross(u, v), normal)
    # Frobenius norm of J+ adj(J-), invariant under orthonormal rotations.
    m = u[:, 1, :, None] * v[:, 0, None, :] - v[:, 1, :, None] * u[:, 0, None, :]
    value = np.sum(m * m, axis=(1, 2)) / np.abs(area[:, 0] * area[:, 1])
    good = (np.abs(area) > 64 * np.finfo(float).eps).all(axis=1) & np.isfinite(value)
    return np.where(good, np.maximum(value, 2.0), np.nan), area * scale[:, :, 0, 0] ** 2


def project_squashing(field, r, *, grazing_tol=1e-10, bmin=0.0):
    """Project a TangentResult from the same field. Invalid values are NaN."""
    if not 0 <= grazing_tol < 1 or not np.isfinite(bmin) or bmin < 0:
        raise ValueError("Invalid projection thresholds")
    shape = r.status.shape[:-1]
    codes = r.status.reshape(-1, 2)
    ok = ((codes >= 1) & (codes <= 6)).all(axis=1)
    q, qp, flux = np.full((3, len(ok)), np.nan)
    if ok.any():
        p = r.position.reshape(-1, 2, 3)[ok]
        w = r.tangents.reshape(-1, 2, 2, 3)[ok]
        B = field(p)[0]
        mag = np.hypot.reduce(B, axis=-1)
        axes = (6 - codes[ok]) // 2
        n = np.eye(3)[axes]
        edge = np.zeros_like(axes, dtype=bool)
        for i, g in enumerate(field.grids):
            if not field.periods[i]:
                margin = 64 * np.finfo(float).eps * max(abs(g[0]), abs(g[-1]))
                edge |= (axes != i) & (
                    (p[:, :, i] <= g[0] + margin) | (p[:, :, i] >= g[-1] - margin)
                )
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            b = B / mag[..., None]
            b[mag <= bmin] = np.nan
            bn = _dot(b, n)
            direction = b[:, :, None, :]
            transverse = w - direction * _dot(w, direction)[..., None]
            qp[ok], area = _factor(transverse, b)
            f = area * mag
            flux[ok] = np.abs(f[:, 1] - f[:, 0]) / np.max(np.abs(f), axis=1)
            surface = (
                w - direction * (_dot(w, n[:, :, None, :]) / bn[..., None])[..., None]
            )
            values, _ = _factor(surface, n)
            values[(edge | (np.abs(bn) <= grazing_tol)).any(axis=1)] = np.nan
            q[ok] = values
    return SquashingResult(
        q.reshape(shape), qp.reshape(shape), r.status, flux.reshape(shape)
    )


def squashing_factors(
    field,
    seeds,
    *,
    max_length,
    ds,
    block_size=16384,
    grazing_tol=1e-10,
    bmin=0.0,
    **options,
):
    """Compute both factors in bounded batches. Other options go to transport_tangents."""
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("Invalid block size")
    seeds = np.asarray(seeds)
    if seeds.shape[-1:] != (3,):
        raise ValueError("Expected seeds with shape (...,3)")
    shape = seeds.shape[:-1]
    flat = seeds.reshape(-1, 3)
    q, qp, flux = np.empty((3, len(flat)))
    status = np.empty((len(flat), 2), dtype=np.int16)
    for start in range(0, len(flat), block_size):
        s = slice(start, start + block_size)
        r = transport_tangents(
            field, flat[s], max_length=max_length, ds=ds, bmin=bmin, **options
        )
        a = project_squashing(field, r, grazing_tol=grazing_tol, bmin=bmin)
        q[s], qp[s], flux[s], status[s] = a.q, a.q_perp, a.flux_error, a.status
    return SquashingResult(
        q.reshape(shape),
        qp.reshape(shape),
        status.reshape(shape + (2,)),
        flux.reshape(shape),
    )
