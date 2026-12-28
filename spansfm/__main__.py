"""Reconstruct a folder of calibrated JPEGs or one or more prepared scenes."""

import argparse
import os
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(
        prog="python -m spansfm",
        description=__doc__,
        epilog=(
            "Timing starts with reading input.json and includes JPEG decoding and "
            "reconstruction. It excludes startup, photo validation, temporary "
            "manifest creation, warmup and saving the model."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="JPEG folder with --fx, or input.json and images/ in a prepared scene",
    )
    parser.add_argument("output", type=Path, help="New output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--batch",
        action="store_true",
        help="Process each immediate subdirectory containing input.json",
    )
    mode.add_argument(
        "--fx",
        type=float,
        help=(
            "Horizontal focal length in pixels for 7 to 4096 same-size, undistorted "
            "RGB JPEGs in filename order. Assumes a centred principal point."
        ),
    )
    parser.add_argument(
        "--fy", type=float, help="Vertical focal length in pixels, defaults to --fx"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Save the median-time model from an odd number of measured runs",
    )
    parser.add_argument(
        "--warmup", action="store_true", help="Run once on each scene before timing"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.runs % 2 == 0:
        parser.error("Use a positive odd number of runs")
    if args.fy is not None and args.fx is None:
        parser.error("--fy requires --fx")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Use a new output directory")
    if args.fx is not None:
        from .photos import prepare

        if (args.input / "input.json").exists():
            parser.error("Use a prepared scene without --fx or --fy")
        if args.output.resolve().is_relative_to(args.input.resolve()):
            parser.error("Choose an output directory outside the JPEG folder")
        with TemporaryDirectory(prefix="spansfm-") as scratch:
            scene = Path(scratch) / (args.input.resolve().name or "photos")
            try:
                prepare(args.input, scene, args.fx, args.fy)
            except (ValueError, OSError) as error:
                parser.error(str(error))
            return run(args, [scene])
    if args.batch:
        folders = sorted(p.parent for p in args.input.glob("*/input.json"))
    else:
        folders = [args.input]
    if not folders or not all(
        (d / "input.json").is_file() and (d / "images").is_dir() for d in folders
    ):
        parser.error("No prepared photo sequence found. For a JPEG folder, supply --fx")
    run(args, folders)


def run(args, folders):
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
