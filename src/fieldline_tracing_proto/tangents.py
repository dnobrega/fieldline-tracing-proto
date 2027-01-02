"""Experimental boundary and fixed-arc transport of two tangent vectors, without path storage."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ._kernels import _DP_A, _DP_E, _cycle_count, _field_norm, _initial_face_exit
from .events import _DP_P, _first_face_crossing_into
from .gradients import _cell, _component, _reuse, _weights
from .grid import (
    EXIT_BNORM_TOO_SMALL,
    EXIT_MAX_ATTEMPTS,
    EXIT_MAX_LENGTH,
    EXIT_MAX_STEPS,
    EXIT_NAN,
    EXIT_STAGNATION,
    EXIT_STEP_UNDERFLOW,
    _apply_indices,
)


@dataclass
class RK45Diagnostics:
    """Cumulative totals over both branches and all blocks, for sequential use."""

    accepted: int = 0
    nfev: int = 0
    position_only: int = 0
    tangents_only: int = 0
    both: int = 0
    face_position_only: int = 0
    face_tangents_only: int = 0
    face_both: int = 0
    face_other: int = 0

    @property
    def rejected(self):
        return (
            self.position_only
            + self.tangents_only
            + self.both
            + self.face_position_only
            + self.face_tangents_only
            + self.face_both
            + self.face_other
        )


@dataclass
class TangentResult:
    """Final states in (-,+) order. Codes 1 through 6 are physical faces."""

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
def _cross(state, stages, h, adaptive, lo, hi, flags, c, split, roots, skip):
    """First outward crossing along a dense step (also in normal coordinates)."""
    first, face = 2.0, 0
    for axis in range(3):
        if flags[axis] or axis == skip:
            continue
        c[0] = state[axis]
        if adaptive:
            for power in range(4):
                v = 0.0
                for k in range(7):
                    v += stages[k, axis] * _DP_P[k, power]
                c[power + 1] = h * v
        else:
            c[1] = h * stages[0, axis]
            c[2] = h * (stages[1, axis] - stages[0, axis])
            c[3] = c[4] = 0.0
        f, side = _first_face_crossing_into(c, lo[axis], hi[axis], split, roots)
        if side and f < first - 64 * np.finfo(np.float64).eps:
            first, face = f, 5 - 2 * axis + int(side > 0)
    return first, face


@njit(cache=True)
def _finish(state, stages, h, adaptive, f, face, lo, hi):
    for i in range(9):
        if adaptive:
            v = 0.0
            for power in range(3, -1, -1):
                a = 0.0
                for k in range(7):
                    a += stages[k, i] * _DP_P[k, power]
                v = (v + a) * f
        else:
            v = f * (stages[0, i] + f * (stages[1, i] - stages[0, i]))
        state[i] += h * v
    axis = (6 - face) // 2
    state[axis] = lo[axis] if face % 2 else hi[axis]


@njit(cache=True)
def _normal(
    data,
    state,
    k1,
    sign,
    params,
    h,
    face,
    lo,
    hi,
    flags,
    cache,
    last,
    b,
    j,
    c,
    split,
    roots,
):
    """Short terminal DP step. Use the normal coordinate as independent
    variable and its state slot for positive arc. Keep W at fixed arc
    until the endpoint, without differentiating the change of variable.
    """
    axis = (6 - face) // 2
    bound = lo[axis] if face % 2 else hi[axis]
    dq = bound - state[axis]
    if (
        abs(k1[axis]) < 1.0e-12
        or dq * sign * k1[axis] <= 0
        or abs(dq / k1[axis]) > 1.5 * h
    ):
        return 0.0, 0, 6
    K = np.empty((7, 9))
    q = np.empty(9)
    arc = 0.0
    for stage in range(7):
        if stage == 0:
            for i in range(9):
                K[0, i] = k1[i]
        else:
            for i in range(9):
                v = 0.0
                for r in range(stage):
                    v += _DP_A[stage, r] * K[r, i]
                if i == axis:
                    arc = dq * v
                    q[i] = (
                        bound
                        if stage >= 5
                        else state[i]
                        + dq * (0.0, 0.2, 0.3, 0.8, 8 / 9, 1.0, 1.0)[stage]
                    )
                else:
                    q[i] = state[i] + dq * v
                if not np.isfinite(q[i]):
                    return 0.0, stage - 1, 6
            if _rhs(data, q, K[stage], cache, last, b, j, False, params[5]):
                return 0.0, stage, 6
        normal = K[stage, axis]
        if abs(normal) < 1.0e-12 or normal * k1[axis] <= 0:
            return 0.0, stage, 6
        for i in range(9):
            K[stage, i] = (sign if i == axis else K[stage, i]) / normal
    if not 0 < arc <= h:
        return 0.0, 6, 6
    mask = 0
    for i in range(9):
        v = 0.0
        for r in range(7):
            v += _DP_E[r] * K[r, i]
        tol = params[3] if i < 3 else params[4] * max(1.0, abs(state[i]), abs(q[i]))
        if not abs(dq * v) <= tol:
            mask |= 1 if i < 3 else 2
    if mask:
        return 0.0, 6, 2 + mask
    if _cross(state, K, dq, True, lo, hi, flags, c, split, roots, axis)[1]:
        return 0.0, 6, 6
    for i in range(9):
        state[i] = q[i]
    return arc, 6, 6


@njit(cache=True)
def _any_face(state, lo, hi, flags):
    for a in range(3):
        if not flags[a] and (state[a] == lo[a] or state[a] == hi[a]):
            return True
    return False


@njit(cache=True)
def _branch(data, state, sign, params, limit, adaptive, cached, counts):
    length, ds, cap, pos_tol, tan_tol, bmin, to_face, width = params
    fs, _, _, g, p, u, inv, t, _, _, _ = data
    lo = (g[0][0], g[1][0], g[2][0])
    hi = (g[0][-1], g[1][-1], g[2][-1])
    flags = (p[0] > 0, p[1] > 0, p[2] > 0)
    c, split, roots = np.empty(5), np.empty(4), np.empty(10)
    prev = np.zeros(3)
    cycles = 0
    # Monitor net displacement on tiny recurring orbits as well as two-cycles.
    anchor = np.empty(3)
    window = 0
    walked = 0.0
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
    if not code and _any_face(state, lo, hi, flags):
        code, v = _initial_face_exit(
            fs[0],
            fs[1],
            fs[2],
            g[0],
            g[1],
            g[2],
            flags,
            u,
            inv,
            p,
            t[0],
            t[1],
            t[2],
            state,
            (stages[0, 0], stages[0, 1], stages[0, 2]),
            sign,
            lo,
            hi,
            fs[0].itemsize == 4,
        )
        for i in range(3):
            stages[0, i] = v[i]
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
        near = False
        for a in range(3):
            if not flags[a] and min(state[a] - lo[a], hi[a] - state[a]) <= h:
                near = True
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
            if stage == 2 and not adaptive and near:
                fraction, face = _cross(
                    state, stages, sign * h, False, lo, hi, flags, c, split, roots, -1
                )
                if face:
                    _finish(state, stages, sign * h, False, fraction, face, lo, hi)
                    return s + h * fraction, face, steps + 1, reject, calls
            code = _rhs(data, trial, stages[stage], cache, last, b, j, False, bmin)
            calls += 1
            if code:
                break
        if 1 <= code <= 6:
            # At a sub-ulp distance the normal step may be too small to
            # change accumulated arc. Only snap with outward velocity.
            axis = (6 - code) // 2
            bound = lo[axis] if code % 2 else hi[axis]
            vn = sign * stages[0, axis]
            if vn != 0 and 0 < (bound - state[axis]) / vn <= min(
                h, 8 * np.finfo(np.float64).eps * max(width, s)
            ):
                state[axis] = bound
                return s, code, steps, reject, calls
            # An exterior stage is not by itself a physical exit.
            if adaptive:
                arc, n, reason = _normal(
                    data,
                    state,
                    stages[0],
                    sign,
                    params,
                    h,
                    code,
                    lo,
                    hi,
                    flags,
                    cache,
                    last,
                    b,
                    j,
                    c,
                    split,
                    roots,
                )
                calls += n
                if arc > 0:
                    return s + arc, code, steps + 1, reject, calls
                if counts is not None:
                    counts[reason] += 1
            code = 0
            reject += 1
            h *= 0.5
            retried = True
            if h == 0:
                code = EXIT_STEP_UNDERFLOW
                break
            continue
        if code:
            break
        if adaptive:
            err = pos_err = 0.0
            for i in range(9):
                if counts is not None and i == 3:
                    pos_err = err
                    err = 0.0
                v = 0.0
                for k in range(7):
                    v += _DP_E[k] * stages[k, i]
                tol = (
                    pos_tol
                    if i < 3
                    else tan_tol * max(1.0, abs(state[i]), abs(trial[i]))
                )
                err = max(err, abs(h * v) / tol)
            if counts is not None:
                tan_err = err
                err = max(pos_err, tan_err)
            factor = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err ** (-0.2)))
            if err > 1.0:
                if counts is not None:
                    reason = (1 if pos_err > 1.0 else 0) + (2 if tan_err > 1.0 else 0)
                    counts[reason - 1] += 1
                h *= factor
                reject += 1
                retried = True
                recovery = 4
                continue
        if near:
            if adaptive:
                fraction, face = _cross(
                    state, stages, sign * h, True, lo, hi, flags, c, split, roots, -1
                )
                if face:
                    _finish(state, stages, sign * h, True, fraction, face, lo, hi)
                    return s + h * fraction, face, steps + 1, reject, calls
            for a in range(3):
                if flags[a]:
                    continue
                speed = sign * stages[end, a]
                if (trial[a] == lo[a] and speed < 0) or (
                    trial[a] == hi[a] and speed > 0
                ):
                    for i in range(9):
                        state[i] = trial[i]
                    return s + h, 5 - 2 * a + int(speed > 0), steps + 1, reject, calls
        if adaptive:
            if h < 1.0e-4 * width:
                if window == 0:
                    for i in range(3):
                        anchor[i] = state[i]
                    walked = 0.0
                walked += h
                window += 1
                if window == 64:
                    net = 0.0
                    for i in range(3):
                        net += (trial[i] - anchor[i]) ** 2
                    if net < (0.05 * walked) ** 2:
                        code = EXIT_STAGNATION
                        break
                    window = 0
            else:
                window = 0
            cycles = (
                _cycle_count(prev, state, trial, cycles, width)
                if steps
                and (
                    stages[0, 0] * stages[end, 0]
                    + stages[0, 1] * stages[end, 1]
                    + stages[0, 2] * stages[end, 2]
                )
                < -0.999
                else 0
            )
            if cycles >= 5:
                code = EXIT_STAGNATION
                break
            for i in range(3):
                prev[i] = state[i]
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
    if not code and to_face:
        code = EXIT_MAX_LENGTH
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
    counts,
):
    for n in prange(len(seeds)):
        data = fs, fy, fz, g, p, u, inv, t, cx, cy, cz
        for d in range(2):
            for i in range(3):
                states[n, d, i] = seeds[n, i]
            length, code, steps, reject, calls = _branch(
                data,
                states[n, d],
                2 * d - 1,
                params,
                limit,
                adaptive,
                cached,
                None if counts is None else counts[n],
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
    length=None,
    max_length=None,
    ds,
    method="rk45",
    max_step=np.inf,
    position_tol=1.0e-8,
    tangent_tol=1.0e-5,
    bmin=0.0,
    max_steps=20000,
    diagnostics=None,
):
    """Transport a transverse frame to physical faces or fixed arc.

    Specify max_length for face tracing, length for fixed arc. A face code
    always denotes a localized endpoint. Positions remain unwrapped.
    """
    if diagnostics is not None and (
        method != "rk45" or not isinstance(diagnostics, RK45Diagnostics)
    ):
        raise ValueError("Use RK45Diagnostics with rk45")
    if (length is None) == (max_length is None):
        raise ValueError("Specify exactly one of length or max_length")
    to_face = length is None
    if to_face:
        length = max_length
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
    for i, g in enumerate(field.grids):
        if not field.periods[i] and np.any((q[:, i] < g[0]) | (q[:, i] > g[-1])):
            raise ValueError("Seed outside open grid")
    width = min(np.diff(g).min() for g in field.grids)
    states = np.full((len(q), 2, 9), np.nan)
    arc = np.empty((len(q), 2))
    stats = np.empty((len(q), 2, 4), dtype=np.int64)
    params = np.array(
        [length, ds, max_step, position_tol, tangent_tol, bmin, to_face, width],
        dtype=float,
    )
    counts = None if diagnostics is None else np.zeros((len(q), 7), dtype=np.int64)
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
        counts,
    )
    if diagnostics is not None:
        totals = counts.sum(axis=0)
        if totals.sum() != stats[:, :, 2].sum():
            raise RuntimeError("Unclassified RK45 rejection")
        diagnostics.accepted += int(stats[:, :, 1].sum())
        diagnostics.nfev += int(stats[:, :, 3].sum())
        diagnostics.position_only += int(totals[0])
        diagnostics.tangents_only += int(totals[1])
        diagnostics.both += int(totals[2])
        diagnostics.face_position_only += int(totals[3])
        diagnostics.face_tangents_only += int(totals[4])
        diagnostics.face_both += int(totals[5])
        diagnostics.face_other += int(totals[6])
    return TangentResult(
        states[:, :, :3].reshape(shape + (3,)),
        states[:, :, 3:].reshape(shape + (2, 3)),
        arc.reshape(shape),
        *(stats[:, :, i].reshape(shape) for i in range(4)),
    )
