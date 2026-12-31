# Changelog

## 0.3.0 (unreleased)

- Add FieldGradientInterpolator with cell, local nodal, cached local nodal
  and optional precomputed nodal derivatives on XYZ grids.

- Add optional Morton and shuffled Morton group scheduling via
  `seed_order="morton"` and `seed_order="tiled"`. Preserve input indexing
  and keep the existing balanced default.

- Inline guarded two-stage field normalization for RK2 and RK45 on
  Apple Silicon. Keep scalar hypot for extreme magnitudes, nonfinite
  inputs, disabled JIT and other platforms.

- Reuse the checked vertical cell index between stages of RK2 and RK45
  on binary XY grids. Extend on-demand conversion of float32 samples to
  RK2 with float64 output and preserved layout. In this case the recorded
  field_dtype is now float32.

- Add opt-in RK45 `step_controller="damped"` to slow step growth after
  error rejections. The standard controller remains the default.

- Increase automatic batch size when save_stride >= max_steps. Explicit
  block sizes, buffer limits and trajectory defaults are unchanged.

- Specialize RK2 and RK45 interpolation on exact periodic binary XY grids
  with stretched open Z. Record the selected path in trace settings.

- Stop persistent subcell RK45 period-two oscillations with code 14.
  Retain the last accepted endpoint and arc. RK2 is unchanged.

- Finish isolated RK45 exits using Dormand–Prince in the coordinate
  normal to the face (Hénon 1982), with embedded control of the transverse
  and arc errors. This avoids most repeated step reductions near open faces.
  Shallow exits, competing faces and unsuccessful proposals use the previous
  arc-length solver.
- Interior samples near an exit, step and evaluation counters, and the last
  digits of RK45 endpoints and arc lengths can differ from 0.2.1. RK2 is
  unchanged at the integration level.
- Split terminal RK45 proposals at the first estimated grid-plane crossing
  to reduce cancellation in the embedded error across derivative jumps.
- Preserve closed returns after a resolved excursion even with a large
  constant coordinate and sparse output. Settings record
  `xyz-flat-normal-v6` for RK45 and `xyz-flat-boundary-v4` for RK2.
- Add footpoint derivative regressions and a normal threshold sweep.

### Earlier changes since 0.2.0

- Recover outward-rounded float32 samples along matching open faces.
- Report scalar output overflow with code 9 and return NaN diagnostics
  when a line has no valid interval.
- Release branch buffers before allocating the next block and reduce
  RK45 retries for large batches with sufficient buffer space.
- Document weak-field limitations and recommended convergence checks.
  RK2 and RK45 integration rules are unchanged.
- Avoid widening float32 volumes when RK45 output is float64 and the
  default array options are used. Results are unchanged; settings record
  `field_dtype`.

## 0.2.0

First public version of Fieldline Tracing Proto.

- Bidirectional RK2 and adaptive RK45 on rectilinear Cartesian grids.
- Native XYZ field layout, C and Fortran arrays, periodic seams, and exact
  projection of resolved endpoints onto open faces.
- Boundary handling for tangent seeds and shallow returns, ragged traces,
  scalar sampling, line diagnostics, and relative winding.
- An RK2/RK45 comparison example and analytic validation scripts, including
  the Olshevsky et al. (2020) 14-null field.
