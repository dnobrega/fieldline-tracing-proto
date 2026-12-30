"""Reproducible accuracy and evaluation-count checks for RK45 open faces."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.7],
    )
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    if args.samples < 2 or not all(0 < t <= 1 for t in args.thresholds):
        parser.error("Use at least two samples and thresholds in (0, 1].")
    # Keep the experiment in a child process. Numba otherwise freezes the
    # module constant at compile time, including in its on-disk cache.
    if os.environ.get("NUMBA_DISABLE_JIT") != "1":
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            env=dict(os.environ, NUMBA_DISABLE_JIT="1"),
            check=True,
        )
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import numpy as np

    from fieldline_tracing_proto import _kernels, trace_field_lines

    def trace(fields, g, seeds, **kw):
        return trace_field_lines(
            *fields,
            g,
            g,
            g,
            seeds,
            0.5,
            20000,
            method="rk45",
            periodic_x=False,
            periodic_y=False,
            periodic_z=False,
            save_stride=20001,
            dtype=np.float64,
            **kw,
        )

    print("field,threshold,median,p99,maximum,wrong_faces,mean_nfev")
    for label in ("charges", "arcade"):
        g = np.arange(32.0)
        x, y, z = np.meshgrid(g, g, g, indexing="ij")
        fields = [np.zeros_like(x) for _ in range(3)]
        if label == "charges":
            for charge, cx, cy in [(1, 8, 11), (-1, 15, 14), (1, 17, 18), (-1, 23, 20)]:
                d = (x - cx, y - cy, z + 3)
                norm = sum(v * v for v in d) ** 1.5
                for a, v in zip(fields, d):
                    a += charge * v / norm
            seeds = np.random.default_rng(42).uniform(
                [4, 4, 0], [27, 27, 0], (args.samples, 3)
            )
        else:
            # Shallow sheared parabolic loops anchored at z=0.
            fields = [np.ones_like(x), np.full_like(y, 0.25), 0.025 * (15.5 - x)]
            offsets = np.geomspace(0.08, 10, args.samples)
            seeds = np.column_stack(
                (15.5 - offsets, np.full(args.samples, 10.0), np.zeros(args.samples))
            )
        _kernels._MIN_NORMAL = 1.0
        ref = trace(fields, g, seeds, max_step=0.125, rtol=1.0e-10, atol=1.0e-12)
        for t in args.thresholds:
            _kernels._MIN_NORMAL = t
            result = trace(fields, g, seeds)
            errors = []
            wrong = 0
            for side in ("minus", "plus"):
                key = "endpoints_" + side
                errors.append(
                    np.linalg.norm(getattr(result, key) - getattr(ref, key), axis=1)
                )
                key = "exit_code_" + side
                wrong += np.count_nonzero(getattr(result, key) != getattr(ref, key))
            e = np.maximum(*errors)
            print(
                label,
                t,
                *np.quantile(e, [0.5, 0.99, 1]),
                wrong,
                np.mean(result.nfev_minus + result.nfev_plus),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    main()
