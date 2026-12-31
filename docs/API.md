# Public API

Import from `fieldline_tracing_proto`.

## Tracing

```python
trace_field_lines(bx, by, bz, xgrid, ygrid, zgrid, seeds, ds, max_steps, **options)
```

Fields have native shape `(nx,ny,nz)`; seed columns are `(x,y,z)`.
`field_order="zyx"` is an explicit deprecated adapter for old cubes.
`dtype=None` inherits common floating field precision (other types become
float64). `array_order="K"` preserves C/F/strided layouts; C/F can be requested.
`field_layout="interleaved"` optionally copies the components into
`(nx,ny,nz,3)` storage and exposes component views to the shared interpolator.
It trades allocation/copy cost for locality; a speedup is workload dependent.

Both tracing methods select an interpolation path automatically.
`json.loads(result.settings_json)["interpolation_path"]` reports
`binary_xy` for periodic X and Y axes that start at zero, have exact
power-of-two spacing and a period of N times that spacing, with an open
nonuniform Z axis. For example, 512 nodes at 0.0625 Mm with a 32 Mm
period qualify. Other configurations use `general`, including nearly
uniform axes with rounded nodes. No field transpose or resampling is
required. Each path compiles separately on first use.

The specialized path addresses horizontal cells directly, wraps the last
neighbor to zero and uses a denser lookup table for Z. Within an RK2 or RK45
trial, each stage can reuse the preceding vertical cell index if its Z
coordinate is still inside the same half-open interval. A miss uses the
usual table and checked binary search fallback. Each trial starts with
index zero and shares no mutable state with other branches.
The trilinear weights and their evaluation order are shared. This applies
to field-line tracing only. Scalar sampling uses the general stencil.

The method defaults to RK2. `ds` is a fixed RK2 step or initial RK45 step.
`max_steps` and `max_length` bound each branch. RK2 rejects explicit adaptive
controls (`rtol`, `atol`, `min_step`, `max_step`, `max_attempts`, `error_scale`),
whose sentinels are None. `max_step_cells` and `step_controller` also require RK45.
The resolved controller name is recorded in `settings_json` for RK45.
See [RK45](RK45.md) for adaptive defaults.
`bmin=1e-12` checks field strength at discrete evaluations. It cannot
guarantee detection of a threshold crossing between stages.
See [tracing near magnetic nulls](RK45.md#tracing-near-magnetic-nulls).

Omitted X/Y flags still resolve to True (Z defaults False), but omission or
period inference emits `PeriodicInferenceWarning`. Set flags and physical
periods explicitly for simulation data, especially cropped subdomains.
`warn_periodic=False` suppresses that warning when the assumptions are known;
metadata still records inferred axes and defaulted flags.
`periodic_convention="endpoint_excluded"` is the default; uniform periodic
axes infer n·dx. `"endpoint_included"` uses last−first for a repeated endpoint.
`period=(Px,Py,Pz)` overrides inferred lengths; disabled axes take 0 or None.
A nonuniform endpoint-excluded periodic axis requires its physical period.
Periodic seeds are wrapped; seeds outside a nonperiodic axis raise ValueError.
`original_seeds` retains supplied positions in float64.

`save_stride=1` saves accepted endpoints, the seed, and the terminal point.
Successive positions identical at output precision are merged only when their
arc separation is consistent with coordinate roundoff and no intermediate
accepted step left the saved position at output precision. Substantial closed-path
returns (including full wrapped periods) retain their nonzero arc. It is a step stride, not independent uniform physical output spacing.
`wrap_output=False` stores continuous periodic positions (sampling still wraps).

## Storage

`storage="auto"` uses bounded branch buffers and compiled block compaction.
With `buffer_points=None`, RK45 normally starts with up to 256 saved
points per branch. For a target block of at least 128 seeds it starts
with up to 640 if the full target block still fits the buffer budget.
The target is the smaller of the requested block size and the seed count.
This trades temporary memory for fewer repeated integrations on long lines.
RK2 may reserve its full fixed
budget if the memory bound still accommodates at least the selected minimum
parallel batch; otherwise it also starts optimistically. Explicit positive
`buffer_points` sets the initial capacity, capped by the step/stride budget.

A full buffer is an **internal retry**, never an interpolation exit. Only seeds
that overflow are retraced using exact count/fill storage. Common overflows
can enlarge later buffers based on the observed 90th-percentile size. Auto mode
uses exact two-pass storage when memory cannot sustain the minimum batch;
a transition after an optimistic block is recorded as storage="mixed".
Explicit "single_pass" retains optimistic blocks/retries and raises if even
one requested row cannot fit. "two_pass" always uses exact count/fill.

`block_size=None` targets 4096 seeds per active Numba thread when
`save_stride >= max_steps` (at most one saved point per branch). This
amortizes scheduling and compaction for endpoint maps. Other strides
retain the target of 64 seeds per thread. Both targets have a floor of
128 seeds before applying the available seed count and the branch buffer
budget (`memory_limit_mb=64` MiB by default). For 18 threads these targets
are 73728 and 1152, respectively. Check `effective_block_size` in
`settings_json` for the largest block actually processed. Auto mode uses a minimum
batch heuristic of min(available,requested,16*threads) before preferring exact
storage. Explicit positive block_size overrides the target. These are workload
heuristics, not guarantees of parallel efficiency.

### Seed scheduling

Each mode changes only the order of work within a batch. All output arrays
retain the original seed order. The selected mode is recorded in
`settings_json`. The available `seed_order` values are:

| Mode | Work order |
| --- | --- |
| `"balanced"` (default) | Deterministic permutation of individual seeds. |
| `"input"` | Original order, with no spatial sort. |
| `"morton"` | Stable XYZ Morton (Z-order) sort of wrapped seed positions. |
| `"tiled"` | Deterministically shuffled groups of 16 consecutive Morton entries. |

Morton keys interleave 21 bits per axis using a common physical scale.
Quantization only affects scheduling. Groups can include fewer than 16
seeds at the end of a batch. In exact two-pass mode the same permutation
is used for counting and filling. Overflow retries order their own subset.

For large endpoint maps, try `seed_order="tiled"` to keep nearby starts
together while distributing regions of different tracing cost. Timings
include sorting. Small batches, sparse seeds and highly variable line
lengths may favor other modes. Spatial modes allocate temporary keys and
index arrays proportional to the batch size, outside the branch budget.

The memory limit bounds **branch buffers only**. It excludes inputs, small
workspaces/metadata, exact retry outputs, retained/final outputs, compaction,
concatenation and Python/Numba runtime memory. Large requested output can still
need substantial RAM. Check `peak_branch_buffer_bytes`, not process RSS, to
verify that particular budget.

Settings record actual storage mode, num_threads, block/capacity peaks, overflow_retraced,
and work_nfev (including initial partial integrations and both exact passes).
Logical nfev_minus/plus still describe each final branch integration once.

## TraceResult and persistence

`get_line(i)` returns `(x,y,z,s)` views into concatenated ragged arrays.
`line_start/count` delimit each line. `seed_index` is an absolute array index.
`sfl` is float64 integrated arc from the minus endpoint, not chord length.
`nsteps_minus/plus`, `length_minus/plus`, `nrejected_minus/plus`,
`nfev_minus/plus` describe each branch. In two-pass mode nfev describes one
integration; total integration evaluation work is twice that value.
`endpoints_minus/plus` retain float64 endpoint positions and
`exit_faces_minus/plus` give absolute face codes or 0 for other terminations.
`settings_json` records conventions, layout, actual storage mode and controls,
including grid bounds since 0.2.1. It omits field values, full grids and
data provenance. Preserve those separately.
`ragged_to_padded` returns four `(nlines,max_points)` matrices; s stays float64.

`save_trace_npz(..., compressed=True)` writes schema 3 without pickle.
`load_trace_npz` accepts schemas 2/3 and original files; unavailable fields are
None. Old files retain old geometry and metadata; loading does not retrace them.

| Absolute code | Reason |
| --- | --- |
| 1/2 | zmin/zmax |
| 3/4 | ymin/ymax |
| 5/6 | xmin/xmax |
| 7 | max_steps |
| 8 | weak field |
| 9 | NaN/Inf |
| 10 | interpolation/internal storage error |
| 11 | max_length |
| 12 | step underflow/no representable progress |
| 13 | max_attempts |
| 14 | RK45 period-two stagnation, no exit face |

Minus-branch codes are negative, plus-branch positive. Face metadata is unsigned.

## Sampling and diagnostics

`sample_scalar_on_lines(result, scalar, xgrid, ygrid, zgrid, ...)` accepts
native XYZ scalar cubes and preserves their C/F/strided layout. Flags,
periods and output dtype default to trace metadata/precision. Explicit flag
or period disagreement warns. Legacy metadata without periods uses the old
repeated-endpoint convention. Work positions/grids stay float64. Invalid
samples use `bad_value=np.nan` and a nonzero `codes_all` entry.
A value outside the finite float32 range receives code 9 for float32 output.
`exact_anchors=True` restores float64 seed/endpoint metadata when the float32
stored coordinate still equals that metadata rounded to float32. This prevents
an exact face such as z=1.1 rounding just outside the scalar domain and losing
a valid terminal interval. For traces with stored grid bounds, the same
option also restores an exterior float32 coordinate exactly equal to a
rounded open face when both axis bounds match the tracing domain. This
includes interior samples along the face. An edit to that same rounded
value is indistinguishable from storage rounding. Trace arrays are never
modified. Use `exact_anchors=False` for literal stored positions.
Older files without bounds only support anchor recovery.
Exact-face claims refer to float64 endpoint metadata;
saved float32 coordinates retain their output rounding.

`ScalarSampleResult.get_values/get_codes` return per-line views.

`compute_line_diagnostics(result, samples, dtype=np.float64, eps=1e-30)`
uses valid adjacent samples and trapezoidal arc integration. Absolute-weight
percentiles invert the piecewise-linear |f| density inside each valid segment;
they are continuous within segments, but still depend on resolved samples.
No-valid-interval results are NaN. Sparse storage can miss narrow peaks.

## Local winding

`compute_local_winding(result, seed_shape, nsample=200, min_sep=1e-8,
dtype=np.float64, parameterization="seed_arc", plane="mean_tangent", ...)`
compares requested forward neighbors on a two-dimensional seed grid.
`seed_shape` is `(nrows,ncols)` and offsets are `(drow,dcol)`.

Default correspondence uses signed arc relative to each seed, only on their
common interval. The fixed pair plane is normal to the mean of their seed
tangents; its orientation follows increasing arc. It is not a moving frame
along the field, a fan/spine classification or a Gauss linking invariant.
`parameterization="normalized", plane="xy"` explicitly selects the historic
s/L, XY proxy. That mode resamples each line once and caches the geometry;
seed_arc uses two-pointer interpolation over each pair's overlap.

Finite coordinates, strictly increasing finite arc and at least two points
are required; invalid lines/pairs produce no contribution (NaN and n_pairs=0
when none remain). A close projected encounter invalidates the whole pair.
Periodic paths use a continuous cover anchored to minimum-image seed separation.
Wrapped data with saved arc gaps >=half any period are rejected as ambiguous;
use dense storage or `wrap_output=False`. The default sparse_policy="raise"
preserves conservative failure of the whole call. Optional sparse_policy="mask"
excludes only ambiguous lines and warns once with their count. `valid_lines`
and `invalid_reason` expose per-line status: 0 valid, 1 short/nonfinite/
nonmonotone, 2 ambiguous wrapped sampling, 3 degenerate tangent. Disjoint ragged
segments are required for parallel preparation. A valid line can still have
invalid pairs (e.g. close projected encounters). Other sparse sampling can alias
turns. Converge geometry density and nsample separately.


## Scalar controls and boundary details

`ds` accepts finite positive real scalars and zero-dimensional NumPy arrays containing such scalars. `max_attempts` is a positive integer at most `2**53`.
Very large positive save_stride remains valid and saves only terminal points
when it exceeds max_steps. Its requested value is retained in metadata.

Outward-curving tangent boundary starts return the face with zero arc. Flat and inward tangencies can proceed. A face/length tie within eight float64 eps relative to `max_length` receives code 11. See [boundary events](RK45.md#events) for the numerical limits.

## Joint field and gradient sampling

```python
from fieldline_tracing_proto import FieldGradientInterpolator

sample = FieldGradientInterpolator(
    bx, by, bz, x, y, z, gradient="cell",
    periodic_x=True, periodic_y=True, period=(32.0, 32.0, 0.0),
)
B, J = sample(points)
```

For points of shape `(..., 3)`, B has the same shape and J has shape
`(..., 3, 3)`. Both outputs use float64. J[..., i, j] is the derivative
of component i with respect to coordinate j in physical grid units.
These are derivatives of B before normalization. At a magnetic null,
the raw gradient can remain meaningful while the unit direction is undefined.

- `cell` differentiates the trilinear interpolant using the same eight
  vertices as B. The derivative can jump at cell faces. Internal nodes
  select the cell on the right, and an open upper boundary uses the last
  cell. A periodic upper endpoint wraps to the first node.
- `nodal_local` computes the derivatives at the eight corners on demand
  using neighboring field samples, then interpolates those derivatives.
- `nodal_local_cached` reuses the 72 float64 derivatives while consecutive
  points stay in one cell. This suits ordered paths. A worker resets its
  cache at each chunk boundary and on each call. The attribute `last_hits`
  reports the number of reuses in the last batch. It is zero in other modes.
- `nodal` is an explicit high-memory reference. It stores nine derivative
  volumes in the input dtype and needs matching field dtype and layout.
  This costs 4.5 GiB at 512³ float32 or 36 GiB at 1024³ float32.

All nodal modes use three-point quadratic differences with actual node
spacings and one-sided open edges. A two-node open axis uses a secant.
Periodic axes require three distinct nodes. Repeated endpoint samples
must agree. The nodal estimate is continuous and generally differs from
the derivative of the sampled B. Local modes keep intermediate derivatives
in float64, including for float32 fields.

The local coefficient arrays require 32 times (nx + ny + nz) bytes on
64-bit platforms. The optional gradient cache uses 576 bytes per active
Numba thread. Additional grid metadata scales with axis lengths. There
are no volume-sized work arrays in cell or local modes.

All axes default to open. Use physical periods for periodic stretched
axes. The default convention is endpoint_excluded. Outside an open axis,
both outputs are NaN. Nonfinite coordinates raise ValueError. Supply finite
XYZ fields of dtype float32 or float64. Field arrays are shared, including
strided views. Keep fields and grids unchanged while reusing the sampler.
The batch API leaves the tracing kernels unchanged. Bound memory by
feeding batches of points and consuming each result before continuing.
Outputs require 96 bytes per point, plus possible coordinate conversion
and validation temporaries.

```python
sample = FieldGradientInterpolator(
    bx, by, bz, x, y, z, gradient="nodal_local_cached",
    periodic_x=True, periodic_y=True, period=(32.0, 32.0, 0.0),
)
for points in point_batches:
    B, J = sample(points)
    consume(B, J)
    del B, J
```
