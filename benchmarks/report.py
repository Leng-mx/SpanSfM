"""Build the scene tables from CSVs, optionally collecting timing samples from each run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

SUITES = {
    "views": "All views · 13 scenes",
    "train-only": "Training split · 13 scenes",
    "eth3d": "ETH3D · 25 scenes",
    "tnt": "Tanks and Temples · 21 scenes",
    "scannetpp": "ScanNet++ · 5 scenes",
}
MIP = "bicycle bonsai counter flowers garden kitchen room stump treehill".split()
STAGES = ("extraction_s", "matching_s", "solver_s")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def average(rows, key):
    return mean(float(r[key]) for r in rows)


def line(label, rows):
    counts = [sum(int(r[k]) for r in rows) for k in ("reg", "n")]
    auc = " | ".join(
        f"{average(rows, k):.2f}" for k in ("auc1", "auc3", "auc5", "auc10")
    )
    times = " | ".join(f"{average(rows, k):.3f}" for k in (*STAGES, "total_s"))
    return f"| {label} | {counts[0]:,}/{counts[1]:,} | {average(rows, 'points'):,.0f} | {auc} | {times} |"


def collect(suites, root, dest):
    """Verify the exported runs and keep their raw stage timings."""
    samples = []
    for suite, rows in suites.items():
        name = "scan" if suite == "scannetpp" else suite
        for row in rows:
            stats = json.loads((root / name / row["scene"] / "stats.json").read_text())
            timings = stats["timings"]
            times = [m["total_s"] for m in timings]
            selected = stats["selected_run"]
            if (
                len(times) != 3
                or not stats["warmup"]
                or times[selected] != median(times)
            ):
                raise ValueError(
                    f"Expected one warmup and the median of three runs for {row['scene']}"
                )
            for field in (*STAGES, "total_s", "points", "registered"):
                value = row["reg" if field == "registered" else field]
                if (
                    float(value) != stats[field]
                    or stats[field] != timings[selected][field]
                ):
                    raise ValueError(
                        f"Selected run and CSV disagree for {row['scene']} / {field}"
                    )
            for i, sample in enumerate(timings):
                if abs(sum(sample[k] for k in STAGES) - sample["total_s"]) > 1e-7:
                    raise ValueError(
                        f"Stage times do not sum to total for {row['scene']}"
                    )
                samples.append(
                    dict(
                        suite=suite,
                        scene=row["scene"],
                        run=i + 1,
                        selected=int(i == selected),
                        **sample,
                    )
                )
    with dest.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=samples[0], lineterminator="\n")
        w.writeheader()
        w.writerows(samples)


def report(suites, geometry):
    print("# Measured reconstructions\n")
    print(
        "[Setup and metric definitions](../README.md) · [Three measured runs per scene](timings.csv)\n"
    )
    print(
        "Each row uses one run for poses, points and timing. Registration counts cameras. All other summary columns are arithmetic means over scenes. AUC is in percent and time is in seconds. Extraction includes JPEG input. Solve includes refinement and cloud fusion.\n"
    )
    header = "| Scene | Cameras | Points | AUC 1° | 3° | 5° | 10° | Extract | Match | Solve | Total |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    mip = [r for r in suites["views"] if r["scene"] in MIP]
    print("## Pose suite · 55 scenes\n")
    print(
        "The nine Mip-NeRF 360 sequences also appear in the all-views table. Train and Truck use the calibrated half-resolution release here. The 13-scene tables below use the 3DGS archive. Each suite is evaluated separately.\n"
    )
    print(header)
    print(line("Mip-NeRF 360", mip))
    print(line("ETH3D", suites["eth3d"]))
    print(line("Tanks and Temples", suites["tnt"]))
    print(line("**All 55**", mip + suites["eth3d"] + suites["tnt"]))
    for key, rows in suites.items():
        print(f"\n## [{SUITES[key]}]({key}.csv)\n")
        print(header)
        for r in rows:
            print(line(r["scene"].replace("_", " "), [r]))
        print(line("**Overall**", rows))
    print("\n## [ScanNet++ geometry](geometry.csv)\n")
    print(
        "Distances in metres, nearest laser mesh vertices, identical pose alignment for all rows. Matched averages eight uniform draws from the fused point cloud at the sparse point count. Precision, recall and F1 use a 5 cm threshold.\n"
    )
    print(
        "| Output | Points | To mesh ↓ | From mesh ↓ | Sum ↓ | Precision ↑ | Recall ↑ | F1 ↑ |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for kind in ("tracks", "matched", "fused"):
        group = [r for r in geometry if r["output"] == kind]
        dist = " | ".join(
            f"{average(group, k):.4f}"
            for k in ("point_to_mesh_m", "mesh_to_point_m", "cd_m")
        )
        rates = " | ".join(
            f"{average(group, k):.2%}"
            for k in ("precision_5cm", "recall_5cm", "f1_5cm")
        )
        print(
            f"| {kind.title()} | {average(group, 'points'):,.0f} | {dist} | {rates} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).with_name("results")
    )
    parser.add_argument(
        "--collect", type=Path, help="Root of run folders, writes timings.csv"
    )
    args = parser.parse_args()
    tables = {k: read(args.directory / f"{k}.csv") for k in SUITES}
    if args.collect:
        collect(tables, args.collect, args.directory / "timings.csv")
    report(tables, read(args.directory / "geometry.csv"))
