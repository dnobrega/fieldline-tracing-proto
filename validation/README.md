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
