"""Reconstruct a calibrated image sequence or a directory of prepared scenes."""

import argparse
import os
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Folder containing input.json and images/"
    )
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process each immediate subdirectory containing input.json",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Odd number of measured runs; save the median-time model",
    )
    parser.add_argument(
        "--warmup", action="store_true", help="Run once on each scene before timing"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.runs % 2 == 0:
        parser.error("Use a positive odd number of runs")
    if args.output.exists():
        parser.error("Use a new output directory")
    if args.batch:
        folders = sorted(p.parent for p in args.input.glob("*/input.json"))
    else:
        folders = [args.input]
    if not folders or not all(
        (d / "input.json").is_file() and (d / "images").is_dir() for d in folders
    ):
        parser.error("No prepared photo sequence found")
    for key, value in {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "2",
        "OMP_WAIT_POLICY": "PASSIVE",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }.items():
        os.environ.setdefault(key, value)
    from .io import save
    from .pipeline import reconstruct

    for d in folders:
        dest = args.output / d.name if args.batch else args.output
        if args.warmup:
            reconstruct(d)
        runs = [reconstruct(d) for _ in range(args.runs)]
        times = [r["total_s"] for r, _ in runs]
        index = times.index(statistics.median(times))
        stats, cloud = runs[index]
        stats.update(
            warmup=args.warmup,
            selected_run=index,
            timings=[
                {
                    k: r[k]
                    for k in (
                        "extraction_s",
                        "matching_s",
                        "solver_s",
                        "total_s",
                        "registered",
                        "points",
                    )
                }
                for r, _ in runs
            ],
        )
        save(dest, stats, cloud)
        print(
            f"{d.name:14} {stats['registered']:4}/{stats['n']} cameras  {stats['points']:8,} points  {stats['total_s']:.3f} s",
            flush=True,
        )
        del runs, cloud


if __name__ == "__main__":
    main()
