# Experimental tangent transport to physical boundaries

This module evolves a position and two tangents to a physical boundary
or a fixed arc. It does not compute Q. Import directly from the experimental submodule.

```python
from fieldline_tracing_proto import FieldGradientInterpolator
from fieldline_tracing_proto.tangents import transport_tangents

field = FieldGradientInterpolator(
    bx, by, bz, x, y, z, gradient="nodal_local_cached",
    periodic_x=True, periodic_y=True, period=(32., 32., 0.),
)
r = transport_tangents(
    field, seeds, max_length=70., ds=0.025, method="rk45",
    max_step=0.1, position_tol=5e-8, tangent_tol=1e-5,
)
valid = ((r.status >= 1) & (r.status <= 6)).all(axis=-1)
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
and nfev. Position stays unwrapped. Choose one stopping rule.

- Use max_length for physical boundaries with a finite arc budget. Codes
  1/2, 3/4 and 5/6 denote lower/upper z, y and x. Code 11 indicates an
  exhausted length budget. Periodic axes never generate a face exit.
- Use length for fixed-arc runs. Status zero means that arc was reached.
  Earlier physical exits return face codes and localized states.

Face codes are unsigned in both branches. A start pointing out of the box
has zero arc. Tangential starts use the tracer's one-sided curvature test.
RK2 evaluates its quadratic continuous extension at the first outward root.
RK45 uses the quartic Dormand–Prince extension for internal excursions.
An exterior stage triggers a trial in the face-normal coordinate. All six
tangent components are integrated to the same face and the normal slot
tracks arc. Failed error, monotonicity at stages or competing-face checks
trigger shorter steps. A normal speed below 1e-12 also triggers subdivision.
Choose a finite max_step to resolve fine structures and grazing events.

Tangents are unprojected variations at the terminal arc. The surface
projection of W along b would be W - b (n · W)/(n · b) for a transversal
hit. Flag grazing hits and edges separately before using a surface map.
A face code alone does not establish that the map is well conditioned.

Exclude incomplete branches. Status 7 indicates a step limit, 8 a weak
field, 9 a nonfinite value, 12 underflow, 13 too many attempts, and 14
stagnation. The latter includes repeated two-step reversals and groups of
64 tiny steps (each below 1e-4 of minimum mesh spacing) with net progress
below 5 percent of the accumulated arc. This heuristic may also flag
extremely small closed orbits. It does not certify a magnetic null.
Large tangents are not rescaled. Check convergence near separatrices.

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

## Experimental squashing factors

Use the field and seeds above. A single bidirectional transport supplies
both projections, independently of the shape or spacing of the seeds.

```python
from fieldline_tracing_proto.squashing import squashing_factors, project_squashing

a = project_squashing(field, r)  # reuse a previous boundary transport
a = squashing_factors(field, seeds, ds=0.0125, max_step=0.05,
                      max_length=70., position_tol=5e-9, tangent_tol=1e-6,
                      max_steps=150000)
Q, Q_perp = a.q, a.q_perp
```

Following [Scott, Pontin & Hornig (2017)](https://doi.org/10.3847/1538-4357/aa8a64),
project each endpoint pair U,V along the unit field b onto the physical
face for Q, or onto the plane normal to b for Q_perp. The seed plane only
samples the result. For either projection, divide the squared Frobenius
norm of U+ ⊗ V− − V+ ⊗ U− by the product of the two unsigned projected
areas. We evaluate areas directly from transported vectors, without
assuming exact magnetic flux conservation. The diagnostic flux_error is
the absolute difference of signed transverse areas times local field
magnitudes, divided by the larger absolute flux. It is not an error bound.

Both factors require two face hits. Inspect status for incomplete traces.
NaN also marks weak fields and numerically singular projected frames.
Q is masked at edges and when |b · n| <= grazing_tol (default 1e-10).
Q_perp can still describe the transverse deformation there. Test
convergence before interpreting extreme values. No tangent rescaling
occurs during transport. Endpoint scaling cancels in the ratio.

Batch processing defaults to 16384 seeds. Output costs 28 bytes per seed
including two int16 statuses. For large volumes stream slabs of seeds and
write each result to disk before generating the next slab.

For the initial 32 Mm CBP run, set CBP to the snapshot directory and OUT
to the output directory. With bifrost_proto and matplotlib installed, run
`PYTHONPATH=src:. python -m validation.cbp_q`. The two NPZ files include
coordinates, factors, flux_error and status. Arrays use image row, column
order (y,x) or (z,x). Printed percentiles are 50, 95, 99 and 100.

## RK45 rejection diagnostics

Pass an optional accumulator to either transport_tangents or squashing_factors.
Create a fresh instance per snapshot. Sequential calls add to its totals,
including both directions and all blocks. Do not share it between concurrent calls.

```python
from fieldline_tracing_proto.tangents import RK45Diagnostics
from fieldline_tracing_proto.squashing import squashing_factors

d = RK45Diagnostics()
result = squashing_factors(field, seeds, diagnostics=d, ds=0.0125,
                           max_step=0.05, max_length=70.,
                           position_tol=5e-9, tangent_tol=1e-6,
                           max_steps=150000)
print(d)
print(d.rejected / max(1, d.accepted + d.rejected))
```

Each rejected attempt belongs to exactly one category. For ordinary steps,
position_only, tangents_only and both indicate which groups exceeded their
respective tolerances. The same names prefixed with face_ describe terminal
steps in the normal coordinate, where arc replaces the normal position.
face_other covers all remaining face retries, including geometry, stage
failures and competing faces. A successful terminal step counts as accepted.
An attempt in both would still fail if only one tolerance were relaxed.
The counters describe the actual trials, not predictions for other settings.

When enabled the accumulator uses seven int64 counters per seed in the
current block (896 KiB for 16384 seeds). No additional grid arrays are needed.
To reproduce the CBP comparison with bifrost_proto, set CBP to the simulation
directory and run `PYTHONPATH=src:. python -m validation.cbp_rejections`.
