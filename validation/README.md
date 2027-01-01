# Validation and benchmarks

Run from the source checkout after installing `python -m pip install -e ".[test]"`.
The scripts use synthetic or analytic fields and write results under
`validation/output/` by default. For repeat runs use a fresh output directory
when the script preserves existing results.

| Script | Study |
| --- | --- |
| `run_validation.py` | Integration and interpolation error, open faces, and tangent contacts |
| `benchmark_tracing.py` | RK2 and RK45 at matched trajectory error targets |
| `benchmark_olshevsky.py` | General and near-null seeds in the analytic 14-null field, with optional DOP853 references |
| `benchmark_threading_layers.py` | Output equality and timings across Numba backends |
| `diagnostic_sensitivity.py` | Effects of saved-point spacing on sampling, diagnostics, and winding |

```sh
NUMBA_NUM_THREADS=2 python validation/benchmark_olshevsky.py \
  --n 64 --threads 1 2 --orders C F --reference both \
  --out validation/output/olshevsky
```

See [the fixture guide](olshevsky/README.md) for the field definition,
provenance, and memory requirements. For a simulation snapshot, record the reader
version, centering, grid axes and periods, seed set, field precision, integration
controls, and endpoint codes before comparing trajectories.

## Normal-coordinate checks

Run `python validation/normal_exit_sweep.py --samples 64` from the checkout.
Redirect stdout to save the CSV. This independent sensitivity check uses a
32³ four-source field and a shallow sheared arcade. The default thresholds
range from 0.001 to 0.7. A fresh process with JIT disabled makes changes
to the internal threshold visible without altering compiled caches. Use
the evaluation counts for comparisons, not elapsed times. The reference
uses a threshold of 1, a 0.125 step cap and tighter tolerances. The script
reports the worse endpoint error per seed in grid units and counts branch
exit code mismatches. The reference is numerical.

Run `python -m pytest -q tests/test_map_regressions.py` for the analytic
map check. With B = (0.6, 0.4|x|, 1) and seeds (−0.48t, 0, 0.2), the
upper footpoint has y = 0.0768(t² + (1−t)²). The test compares neighboring
footpoints over 3,001 seeds and repeats with reversed transverse motion.

### Joint B and gradient benchmark

From the repository root with the test dependencies installed, run

```sh
export PYTHONPATH=src:.
python -m validation.benchmark_gradients > analytic.jsonl
python -m validation.benchmark_gradients --cbp /path/to/np3D_10G_8Mm > cbp.jsonl
```

The optional second command requires bifrost-proto and snapshots 0 and
2500 of the 32 Mm periodic XY CBP dataset. Set NUMBA_NUM_THREADS and
NUMBA_THREADING_LAYER before Python starts. Allow memory for the 512³
fields, nine derivative volumes and scratch arrays (over 6 GiB total).
The analytic run compares the periodic ABC field and the 14-null model
with closed-form and complex-step derivatives respectively.

Rows report setup seconds, derivative storage bytes, or eight alternating
sample times in seconds. The ratio is median nodal time divided by median
cell time. Path sampling excludes tracing. B, J and unit are relative L2
errors of the field, its Jacobian and the unit-field Jacobian. p99 is
the 99th percentile of pointwise relative Frobenius errors for J. The
same_cell check measures consistency with the interpolant by centered
probes. Withheld tests compare coarse inputs to excluded fine nodes and
their centered derivatives. These tests use distinct references and
neither measures absolute physical error in a snapshot.

The benchmark explicitly opts into global nodal storage for comparison.
Local and cached local runs must agree exactly. The local_vs_nodal field
reports the relative L2 difference from the global reference. The extra
field counts derivative volumes or axis coefficients plus any worker caches,
excluding coordinates, common grid metadata, inputs and outputs.

### Physical face and tangent study

Run the following from the candidate checkout. OUT must be a dedicated
writable directory. The scripts save point samples as NPZ files locally.
Set CBP only if the two private Bifrost snapshots are available.

```sh
export PYTHONPATH=src:. NUMBA_THREADING_LAYER=tbb NUMBA_NUM_THREADS=18
export OPENBLAS_NUM_THREADS=1
export OUT="$(mktemp -d)"
export CBP=/path/to/np3D_10G_8Mm
python -m validation.benchmark_faces > "$OUT/second.jsonl"
python -m validation.check_face_reference > "$OUT/continuous2.jsonl"
python -m validation.face_convergence > "$OUT/convergence.jsonl"
# Only for CBP
python -m validation.face_outliers > "$OUT/outliers.jsonl"
```

The first script compares each gradient model with a stricter integration
of the same model. The second uses independent DOP853 events on the
continuous 14-null model. The third checks mesh refinement and compares
CBP footpoints with the position-only tracer. The last audits evolved
snapshot outliers. Do not mix the references when interpreting errors.
