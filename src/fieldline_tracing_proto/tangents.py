"""Experimental fixed-arc transport of two tangent vectors, without path storage."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ._kernels import _DP_A, _DP_E, _field_norm
from .gradients import _cell, _component, _reuse, _weights
from .grid import (
    EXIT_BNORM_TOO_SMALL,
    EXIT_MAX_ATTEMPTS,
    EXIT_MAX_STEPS,
    EXIT_NAN,
    EXIT_STEP_UNDERFLOW,
    _apply_indices,
)


@dataclass
class TangentResult:
    """Final state per seed and branch (-,+). Status zero means target reached."""

    position: np.ndarray
    tangents: np.ndarray
    length: np.ndarray
    status: np.ndarray
    steps: np.ndarray
    rejected: np.ndarray
    nfev: np.ndarray


@njit(cache=True)
def _rhs(data, state, out, cache, last, b, j, initial, bmin):
    fs, fy, fz, g, p, u, inv, t, cx, cy, cz = data
    ix, jx, x, hx = _cell(g[0], state[0], p[0], u[0], inv[0], t[0])
    iy, jy, y, hy = _cell(g[1], state[1], p[1], u[1], inv[1], t[1])
    iz, jz, z, hz = _cell(g[2], state[2], p[2], u[2], inv[2], t[2])
    if ix < 0:
        return 5 if state[0] < g[0][0] else 6
    if iy < 0:
        return 3 if state[1] < g[1][0] else 4
    if iz < 0:
        return 1 if state[2] < g[2][0] else 2
    w = _weights(x, y, z)
    if cache.size and ix == last[0] and iy == last[1] and iz == last[2]:
        for i in range(3):
            b[0, i] = _apply_indices(fs[i], ix, iy, iz, jx, jy, jz, w)
        _reuse(cache, x, y, z, 0, j)
    else:
        cell = ix, jx, iy, jy, iz, jz, x, y, z, hx, hy, hz
        for i in range(3):
            _component(
                fs[i], fy[i], fz[i], i, cell, w, None, cx, cy, cz, cache, 0, b, j
            )
        last[0], last[1], last[2] = ix, iy, iz
    mag = _field_norm(b[0, 0], b[0, 1], b[0, 2])
    if not np.isfinite(mag):
        return EXIT_NAN
    if mag <= bmin:
        return EXIT_BNORM_TOO_SMALL
    for i in range(3):
        out[i] = b[0, i] / mag
    if initial:
        # Seed the same right-handed transverse frame in both directions.
        a = 0
        for i in range(1, 3):
            if abs(out[i]) < abs(out[a]):
                a = i
        d = np.sqrt(1.0 - out[a] * out[a])
        for i in range(3):
            state[3 + i] = ((1.0 if i == a else 0.0) - out[i] * out[a]) / d
        for i in range(3):
            m, n = (i + 1) % 3, (i + 2) % 3
            state[6 + i] = out[m] * state[3 + n] - out[n] * state[3 + m]
    for r in (3, 6):
        dot = 0.0
        for i in range(3):
            v = (
                j[0, i, 0] * state[r]
                + j[0, i, 1] * state[r + 1]
                + j[0, i, 2] * state[r + 2]
            )
            dot += v * out[i]
            out[r + i] = v
        for i in range(3):
            out[r + i] = (out[r + i] - dot * out[i]) / mag
            if not np.isfinite(out[r + i]):
                return EXIT_NAN
    return 0


@njit(cache=True)
def _branch(data, state, sign, params, limit, adaptive, cached):
    length, ds, cap, pos_tol, tan_tol, bmin = params
    cache = np.empty((8 if cached else 0, 9))
    last = np.full(3, -1, np.int64)
    b = np.empty((1, 3))
    j = np.empty((1, 3, 3))
    trial = np.empty(9)
    stages = np.empty((7, 9))
    s = 0.0
    steps = reject = 0
    calls = 1
    code = _rhs(data, state, stages[0], cache, last, b, j, True, bmin)
    h = min(ds, cap)
    recovery = 0
    retried = False
    while not code and s < length:
        if steps >= limit:
            code = EXIT_MAX_STEPS
            break
        if reject > 10 * limit:
            code = EXIT_MAX_ATTEMPTS
            break
        h = min(h, length - s)
        if s + h == s:
            code = EXIT_STEP_UNDERFLOW
            break
        end = 6 if adaptive else 2
        for stage in range(1, end + 1):
            for i in range(9):
                if adaptive:
                    delta = 0.0
                    for k in range(stage):
                        delta += _DP_A[stage, k] * stages[k, i]
                else:
                    delta = 0.5 * stages[0, i] if stage == 1 else stages[1, i]
                trial[i] = state[i] + sign * h * delta
                if not np.isfinite(trial[i]):
                    code = EXIT_NAN
            if code:
                break
            code = _rhs(data, trial, stages[stage], cache, last, b, j, False, bmin)
            calls += 1
            if code:
                break
        if code:
            break
        if adaptive:
            err = 0.0
            for i in range(9):
                v = 0.0
                for k in range(7):
                    v += _DP_E[k] * stages[k, i]
                tol = (
                    pos_tol
                    if i < 3
                    else tan_tol * max(1.0, abs(state[i]), abs(trial[i]))
                )
                err = max(err, abs(h * v) / tol)
            factor = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err ** (-0.2)))
            if err > 1.0:
                h *= factor
                reject += 1
                retried = True
                recovery = 4
                continue
        for i in range(9):
            state[i] = trial[i]
            stages[0, i] = stages[end, i]
        s += h
        steps += 1
        if adaptive:
            if recovery:
                recovery -= 1
                factor = min(1.2, factor)
            h = min(cap, h * (min(1.0, factor) if retried else factor))
            retried = False
    return s, code, steps, reject, calls


@njit(cache=True, parallel=True)
def _batch(
    fs,
    fy,
    fz,
    g,
    p,
    u,
    inv,
    t,
    cx,
    cy,
    cz,
    seeds,
    params,
    limit,
    adaptive,
    cached,
    states,
    arc,
    stats,
):
    for n in prange(len(seeds)):
        data = fs, fy, fz, g, p, u, inv, t, cx, cy, cz
        for d in range(2):
            for i in range(3):
                states[n, d, i] = seeds[n, i]
            length, code, steps, reject, calls = _branch(
                data, states[n, d], 2 * d - 1, params, limit, adaptive, cached
            )
            arc[n, d] = length
            stats[n, d, 0] = code
            stats[n, d, 1] = steps
            stats[n, d, 2] = reject
            stats[n, d, 3] = calls


def transport_tangents(
    field,
    seeds,
    *,
    length,
    ds,
    method="rk45",
    max_step=np.inf,
    position_tol=1.0e-8,
    tangent_tol=1.0e-5,
    bmin=0.0,
    max_steps=20000,
):
    """Transport a transverse frame to fixed signed arc lengths.

    A nonzero status indicates an incomplete segment. Face status means an
    exterior trial stage, with the last accepted state retained. There is
    no face localization or projection. Positions stay unwrapped.
    """
    if method not in ("rk2", "rk45"):
        raise ValueError("Unknown method")
    if field.nodes is not None:
        raise ValueError("Use cell or a local nodal gradient")
    if (
        len(
            {
                (f.dtype, f.flags.c_contiguous, f.flags.f_contiguous)
                for f in field.fields
            }
        )
        > 1
    ):
        raise ValueError("Transport requires matching component layout and dtype")
    if not isinstance(max_steps, (int, np.integer)) or max_steps <= 0:
        raise ValueError("Invalid step limit")
    if (
        not all(
            np.isfinite(v) and v > 0 for v in (length, ds, position_tol, tangent_tol)
        )
        or not max_step > 0
        or not np.isfinite(bmin)
        or bmin < 0
    ):
        raise ValueError("Invalid integration parameters")
    seeds = np.asarray(seeds, dtype=float)
    if seeds.shape[-1:] != (3,) or not np.isfinite(seeds).all():
        raise ValueError("Invalid seeds")
    shape = seeds.shape[:-1] + (2,)
    q = np.ascontiguousarray(seeds.reshape(-1, 3))
    states = np.full((len(q), 2, 9), np.nan)
    arc = np.empty((len(q), 2))
    stats = np.empty((len(q), 2, 4), dtype=np.int64)
    params = np.array(
        [length, ds, max_step, position_tol, tangent_tol, bmin], dtype=float
    )
    _batch(
        field.fields,
        field.y_first,
        field.z_first,
        field.grids,
        field.periods,
        field.uniform,
        field.inv,
        field.tables,
        *(field.coeff or (None,) * 3),
        q,
        params,
        int(max_steps),
        method == "rk45",
        field.cached,
        states,
        arc,
        stats,
    )
    return TangentResult(
        states[:, :, :3].reshape(shape + (3,)),
        states[:, :, 3:].reshape(shape + (2, 3)),
        arc.reshape(shape),
        *(stats[:, :, i].reshape(shape) for i in range(4)),
    )
