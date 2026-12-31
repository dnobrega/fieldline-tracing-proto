# Experimental fixed-arc tangent transport

This experiment isolates the transport error from face localization. It
does not compute Q. Import directly from the experimental submodule.

```python
from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.tangents import transport_tangents

field = FieldGradientInterpolator(
    bx, by, bz, x, y, z, gradient="nodal_local_cached",
    periodic_x=True, periodic_y=True, period=(32., 32., 0.),
)
r = transport_tangents(
    field, seeds, length=2., ds=0.025, method="rk45",
    max_step=0.1, position_tol=5e-8, tangent_tol=1e-5,
)
valid = (r.status == 0).all(axis=-1)
```

With b = B/|B| and J the supplied field Jacobian, evolve position
and two vectors W by dr/ds = b and dW/ds = (I - bbᵀ) J W / |B|.
Both branches start in the same transverse frame. Project the coordinate
axis least aligned with b onto the normal plane, normalize to U, and set
V = b × U. The branch sign applies to the whole nine-component system.
The returned vectors are transported without endpoint projection.
This is the Cartesian fixed-arc part of [Scott, Pontin and Hornig
(2017)](https://doi.org/10.3847/1538-4357/aa8a64).

Seeds have shape (..., 3). The branch dimension is ordered minus, plus.
Positions have shape (..., 2, 3) and tangents (..., 2, 2, 3) with U and V
stored as rows. Per-branch diagnostics are length, status, steps, rejected
and nfev. Position stays unwrapped. Only status zero means completion.
A face code (1 through 6) indicates an exterior evaluation. The returned
position is the last accepted state, not a localized footpoint. Other
codes follow the tracer's weak-field, nonfinite, step and attempt limits.
Use seeds with sufficient clearance from open boundaries. No dense events,
period-two detection, rescaling of large tangents or face projection yet.

Use cell, nodal_local or nodal_local_cached with matching field layouts and
dtypes. Local gradients need only axis coefficients and optional 576-byte
worker caches. The kernel allocates fixed-size scratch per active branch
and returns 224 bytes per seed in float64 and int64 arrays. Supply bounded
batches for large volumes. No trajectory arrays are retained.

RK2 uses fixed midpoint steps clipped to max_step and the remaining length.
RK45 uses Dormand–Prince 5(4) with damped growth after rejection. It tests
the maximum embedded component error against position_tol in physical units
and tangent_tol times max(1, |old|, |new|) per tangent component. Set an
explicit physical max_step. These controls are local, with no global error
guarantee. Nodal and cell represent different gradient models.

From the checkout, set PYTHONPATH=src:. and run
`python -m validation.check_tangent_reference` and
`python -m validation.benchmark_tangents`. Set CBP to the snapshot
directory to include the 32 Mm Bifrost data. Results are JSON lines.
