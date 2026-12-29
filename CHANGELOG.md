# Changelog

## 0.2.1 (unreleased)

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
