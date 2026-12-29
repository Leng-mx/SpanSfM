"""Build the scene tables from CSVs, optionally collecting timing samples from each run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

# Descriptive labels for the five ScanNet++ scenes. CSVs retain the dataset IDs.
SCAN_NAMES = {
    "00777c41d4": "Workshop",
    "00a231a370": "Bedroom",
    "0f69aefe3d": "White bathroom",
    "8c3169b088": "Amber bathroom",
    "ff17657f71": "Kitchen",
}

SUITES = {
    "views": "All views · 13 scenes",
    "train-only": "Training split · 13 scenes",
    "eth3d": "ETH3D · 25 scenes",
    "tnt": "Tanks and Temples · 21 scenes",
    "scannetpp": "ScanNet++ · 5 scenes",
}
MIP = [
    "bicycle",
    "bonsai",
    "counter",
    "flowers",
    "garden",
    "kitchen",
    "room",
    "stump",
    "treehill",
]
STAGES = ("extraction_s", "matching_s", "solver_s")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def average(rows, key):
    return mean(float(r[key]) for r in rows)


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


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|---|" + "---:|" * (len(headers) - 1))
    for cells in rows:
        print("| " + " | ".join(cells) + " |")
    print()


def coverage(geometry):
    kinds = {
        "tracks": "Sparse tracks",
        "matched": "Matched count",
        "fused": "Full cloud",
    }
    sets = {k: [r for r in geometry if r["output"] == k] for k in kinds}
    scores = [average(rows, "f1_5cm") for rows in sets.values()]
    print("## Point coverage\n")
    print(
        "Across the five ScanNet++ DSLR development scenes, sparse tracks scored "
        f"**{scores[0]:.2%}** mean F1 at 5 cm. Sampling the fused cloud at the "
        f"same point count gave **{scores[1]:.2%}** "
        f"({100 * (scores[1] - scores[0]):+.2f} percentage points). "
        f"The full cloud scored **{scores[2]:.2%}**.\n"
    )
    print(
        "Each scene uses one alignment fitted to camera centres. The full cloud contains "
        "tracks and depth points. For the matched count, we average eight uniform draws "
        "from the full cloud, each the size of the sparse set.\n"
    )
    summary = []
    for k, rows in sets.items():
        summary.append(
            [
                kinds[k],
                f"{average(rows, 'points'):,.0f}",
                f"{100 * average(rows, 'point_to_mesh_m'):.2f} cm",
                f"{100 * average(rows, 'mesh_to_point_m'):.2f} cm",
                f"{average(rows, 'precision_5cm'):.2%}",
                f"{average(rows, 'recall_5cm'):.2%}",
            ]
        )
    table(
        [
            "Point set",
            "Mean points",
            "Point → mesh",
            "Mesh → point",
            "Precision",
            "Recall",
        ],
        summary,
    )
    print(
        "Chamfer distance (CD, cm) sums the two mean nearest-neighbour distances to and "
        "from laser mesh vertices. Precision, recall and F1 use a 5 cm threshold. "
        "[Geometry CSV](geometry.csv)\n"
    )
    comparison = []
    for scene in sorted({r["scene"] for r in geometry}):
        rows = {r["output"]: r for r in geometry if r["scene"] == scene}
        if rows["tracks"]["points"] != rows["matched"]["points"]:
            raise ValueError(f"Point counts differ in {scene}")
        comparison.append(
            [
                SCAN_NAMES.get(scene, f"`{scene}`"),
                *(f"{float(rows[k]['f1_5cm']):.2%}" for k in kinds),
                *(f"{100 * float(rows[k]['cd_m']):.2f}" for k in kinds),
            ]
        )
    comparison.append(
        [
            "**Mean**",
            *(f"{v:.2%}" for v in scores),
            *(f"{100 * average(rows, 'cd_m'):.2f}" for rows in sets.values()),
        ]
    )
    table(
        [
            "Scene",
            "Sparse F1",
            "Matched F1",
            "Full F1",
            "Sparse CD",
            "Matched CD",
            "Full CD",
        ],
        comparison,
    )


def cameras(rows):
    return "/".join(f"{sum(int(r[k]) for r in rows):,}" for k in ("reg", "n"))


def poses(groups, primary):
    print("## Pose robustness\n")
    print(
        "All photos are undistorted and calibrated. For each pair, *e* is the larger of "
        "the rotation and translation-direction errors. AUC at *t* degrees is the mean "
        "of `max(0, 1 − e/t)` as a percentage. Missing cameras score zero on every "
        "affected pair. We average scenes equally and pool camera counts.\n"
    )
    rows = []
    for label, group in groups:
        complete = sum(r["n"] == r["reg"] for r in group)
        rows.append(
            [
                label,
                f"{complete}/{len(group)}",
                cameras(group),
                *(
                    f"{average(group, key):.2f}"
                    for key in ("auc1", "auc3", "auc5", "auc10")
                ),
            ]
        )
    table(["Dataset", "Complete scenes", "Cameras", "AUC 1°", "3°", "5°", "10°"], rows)
    print(
        "A complete scene registers every camera. The 55-scene total combines only the "
        "first three datasets. The separate 13-scene set reuses Mip-NeRF 360 and adds "
        "Train and Truck from the 3DGS archive plus two Deep Blending scenes. The "
        "training split omits every eighth photo from both reconstruction and scoring.\n"
    )
    print("### Where poses fail\n")
    print(
        "These five scenes have the lowest AUC at 5° in the 55-scene suite. "
        "A retained pair has two registered cameras. The last column divides the "
        "overall score by the fraction of pairs retained.\n"
    )
    cases = []
    for r in sorted(primary, key=lambda r: float(r["auc5"]))[:5]:
        n, k = int(r["n"]), int(r["reg"])
        total, kept = n * (n - 1) // 2, k * (k - 1) // 2
        auc = float(r["auc5"])
        cases.append(
            [
                f"`{r['scene']}`",
                cameras([r]),
                f"{kept:,}/{total:,}",
                f"{auc:.2f}",
                f"{auc * total / kept:.2f}" if kept and k >= 4 else "—",
            ]
        )
    table(
        ["Scene", "Cameras", "Pairs retained", "AUC 5° · all", "AUC 5° · retained"],
        cases,
    )


def latency(groups):
    print("## Latency\n")
    print(
        "Seconds per scene. After one warmup, we select the median-time run of three "
        "for all scores and stage timings. The table reports scene means and the "
        "median total across scenes. [Individual runs](timings.csv)\n"
    )
    rows = []
    for label, group in groups:
        rows.append(
            [
                label,
                *(f"{average(group, key):.3f}" for key in (*STAGES, "total_s")),
                f"{median(float(r['total_s']) for r in group):.3f}",
            ]
        )
    table(["Dataset", "Extract", "Match", "Solve", "Mean total", "Median total"], rows)
    print(
        "Extraction includes manifest reading, JPEG decoding and feature extraction. "
        "Solving includes refinement and depth fusion through GPU synchronization. "
        "Preparation, process startup, saving and evaluation are excluded.\n"
    )


def details(suites):
    print("## Scene details\n")
    print(
        "Sparse and full are point counts before and after depth fusion. "
        "Each CSV also includes AUC at 3° and 10°, image dimensions and stage times.\n"
    )
    print(" · ".join(f"[{label}]({key}.csv)" for key, label in SUITES.items()))
    for key, group in suites.items():
        print(f"\n<details>\n<summary>{SUITES[key]}</summary>\n")
        rows = []
        for r in group:
            rows.append(
                [
                    SCAN_NAMES.get(r["scene"], f"`{r['scene']}`"),
                    cameras([r]),
                    f"{float(r['auc1']):.2f}",
                    f"{float(r['auc5']):.2f}",
                    f"{int(r['sparse_points']):,}",
                    f"{int(r['points']):,}",
                    f"{float(r['total_s']):.3f}",
                ]
            )
        table(
            ["Scene", "Cameras", "AUC 1°", "AUC 5°", "Sparse", "Full", "Time (s)"], rows
        )
        print("</details>")


def report(suites, geometry):
    print("# SpanSfM measurements\n")
    print(
        "[Point coverage](#point-coverage) · [Pose robustness](#pose-robustness) · "
        "[Latency](#latency) · [Scene details](#scene-details) · "
        "[Reproduce](../README.md)\n"
    )
    groups = [
        ("Mip-NeRF 360", [r for r in suites["views"] if r["scene"] in MIP]),
        ("ETH3D DSLR", suites["eth3d"]),
        ("Tanks and Temples", suites["tnt"]),
    ]
    primary = [r for _, group in groups for r in group]
    groups.extend(
        [
            ("**All 55 scenes**", primary),
            ("13 scenes · all views", suites["views"]),
            ("13 scenes · training", suites["train-only"]),
            ("ScanNet++ DSLR", suites["scannetpp"]),
        ]
    )
    coverage(geometry)
    poses(groups, primary)
    latency(groups)
    details(suites)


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
