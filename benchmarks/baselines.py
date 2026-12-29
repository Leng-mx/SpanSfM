"""Score calibrated runs or rebuild comparison tables from the published CSVs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from report import SCAN_NAMES, average, cameras, read, table

METHODS = {
    "colmap": "COLMAP",
    "glomap": "GLOMAP",
    "instant": "InstantSfM",
    "spansfm": "SpanSfM",
}
SCENES = tuple(SCAN_NAMES)
VIEW_SCENES = ("garden", "kitchen")
VIEW_METHODS = ("colmap", "glomap", "spansfm")
RESULTS = Path(__file__).with_name("results")


def check_model(method, stats, pose):
    if method != "spansfm" and (
        stats["method"] != method or not stats["fixed_intrinsics"]
    ):
        raise ValueError("Expected fixed-intrinsics mapper output")
    points = stats["points" if method == "spansfm" else "sparse"]
    if (stats["n"], stats["registered"], points) != (
        pose["n"],
        pose["reg"],
        pose["points"],
    ):
        raise ValueError("Input, registration or point count differs from the log")


def clocks(method, stats, front):
    """Keep the clocks recorded by the original runners, including export where timed."""
    if method == "spansfm":
        runs = stats["timings"]
        t = stats["total_s"]
        if (
            not stats["warmup"]
            or len(runs) != 3
            or median(r["total_s"] for r in runs) != t
        ):
            raise ValueError("Expected a warmup and the median of three measured runs")
        if any(stats[k] != v for k, v in runs[stats["selected_run"]].items()):
            raise ValueError("Selected run and model statistics disagree")
        extract, match = stats["extraction_s"], stats["matching_s"]
        other, solve = 0.0, stats["solver_s"]
        width = stats["feature_width"]
    else:
        stages = front["stages_s"]
        extract, match = stages["extraction"], stages["matching_and_verification"]
        other = stages["setup"] + stages["prior_removal_and_check"]
        solve = stats["sfm_from_db_s"]
        t = front["total_s"] + solve
        width = front["width"]
    if abs(extract + match + other + solve - t) > 1e-6:
        raise ValueError("Stage times do not sum to total time")
    return {
        "feature_width": width,
        "extraction_s": extract,
        "matching_s": match,
        "front_other_s": other,
        "solver_s": solve,
        "total_s": t,
    }


def save(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rescore(prepared, span, references, dest, meshes=None):
    import numpy as np
    from evaluate import score
    from geometry import align, centres, distances, mesh_points
    from scipy.spatial import cKDTree

    poses, clouds = [], []
    scan = meshes is not None
    for scene in SCENES if scan else VIEW_SCENES:
        ref = prepared / "gt" / f"{scene}.npz"
        manifest = json.loads((prepared / scene / "input.json").read_text())
        with np.load(ref) as gt:
            names, K, target = gt["files"], gt["K"], centres(gt)
            if "train" in gt and not gt["train"].all():
                raise ValueError("This comparison requires all input views")
        front = json.loads((references / scene / "front/features.json").read_text())
        n = len(names)
        if manifest["files"] != names.tolist() or front["images"] != n:
            raise ValueError(f"Different inputs for {scene}")
        if any(front[k] != manifest[k] for k in ("width", "height")):
            raise ValueError(f"Resolution mismatch for {scene}")
        np.testing.assert_allclose(manifest["K"], K, rtol=0, atol=1e-8)
        # COLMAP places the first pixel centre at (0.5, 0.5).
        params = [K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5]
        np.testing.assert_allclose(front["params"], params, rtol=0, atol=1e-8)
        if any(
            front["counts_total_rows_ge30"][name][0] != n * (n - 1) // 2
            for name in ("matches", "two_view_geometries")
        ):
            raise ValueError(f"Incomplete exhaustive matching for {scene}")
        if scan:
            vertices = mesh_points(meshes, scene)
            index = cKDTree(vertices)
        for method in METHODS if scan else VIEW_METHODS:
            folder = (
                span / scene if method == "spansfm" else references / scene / method
            )
            path = folder / "cloud.npz"
            stats = json.loads((folder / "stats.json").read_text())
            pose = score(ref, path)
            check_model(method, stats, pose)
            with np.load(path) as model:
                if not np.array_equal(model["files"], names):
                    raise ValueError(f"Unexpected frame order in {path}")
                np.testing.assert_allclose(model["K"], K, rtol=0, atol=1e-8)
                source = centres(model)
                points = model["X"]
                sparse = (
                    int(model["sparse_count"]) if method == "spansfm" else len(points)
                )
            if not 0 < sparse <= len(points) or not np.isfinite(points).all():
                raise ValueError(f"Invalid points in {path}")
            record = dict(scene=scene, method=method, **pose)
            poses.append(record)
            if not scan:
                record.update(sparse_points=sparse, depth_points=len(points) - sparse)
                continue
            record.update(clocks(method, stats, front))
            points = align(points, source, target)
            error = np.linalg.norm(align(source, source, target) - target, axis=1)
            record["median_camera_error_m"] = np.nanmedian(error)
            outputs = {"tracks": points[:sparse]}
            if method == "spansfm":
                outputs["fused"] = points
            for output, xyz in outputs.items():
                clouds.append(
                    dict(
                        scene=scene,
                        method=method,
                        output=output,
                        **distances(xyz, vertices, index),
                        mesh_vertices=len(vertices),
                    )
                )
    dest.mkdir(parents=True, exist_ok=True)
    if not scan:
        save(dest / "views-comparison.csv", poses)
        return
    save(dest / "baselines.csv", poses)
    save(dest / "baselines-geometry.csv", clouds)


def view_table(dest):
    rows = read(dest / "views-comparison.csv")
    if [(r["scene"], r["method"]) for r in rows] != [
        (s, m) for s in VIEW_SCENES for m in VIEW_METHODS
    ]:
        raise ValueError("Expected one row per method for both Garden and Kitchen")
    table(
        ["Scene", "Method", "Cameras", "AUC 1°", "AUC 5°", "Tracks", "Depth points"],
        [
            [
                r["scene"].title(),
                METHODS[r["method"]],
                cameras([r]),
                f"{float(r['auc1']):.2f}",
                f"{float(r['auc5']):.2f}",
                f"{int(r['sparse_points']):,}",
                f"{int(r['depth_points']):,}",
            ]
            for r in rows
        ],
    )


def report(dest):
    poses = read(dest / "baselines.csv")
    clouds = read(dest / "baselines-geometry.csv")
    prefix = "results/" if dest.resolve() == RESULTS.resolve() else ""
    print("# ScanNet++ DSLR comparison\n")
    print(
        f"[Pose and time CSV]({prefix}baselines.csv) · "
        f"[Geometry CSV]({prefix}baselines-geometry.csv) · "
        "[Timing protocol](#timing-protocol)\n"
    )
    print(
        "All four methods receive the same 2,673 undistorted photographs at 1752 × 1168 "
        "and fixed pinhole calibration. The five scenes were used during SpanSfM "
        "development. We pool camera counts and average each metric equally over scenes.\n"
    )
    accuracy, geometry, times = [], [], []
    for key, label in METHODS.items():
        rows = [r for r in poses if r["method"] == key]
        if sorted(r["scene"] for r in rows) != list(SCENES):
            raise ValueError(f"Incomplete pose rows for {key}")
        accuracy.append(
            [
                label,
                cameras(rows),
                *(f"{average(rows, k):.2f}" for k in ("auc1", "auc3", "auc5", "auc10")),
            ]
        )
        times.append(
            [
                label,
                *(
                    "included"
                    if key == "spansfm" and k == "front_other_s"
                    else f"{average(rows, k):,.3f}"
                    for k in (
                        "extraction_s",
                        "matching_s",
                        "front_other_s",
                        "solver_s",
                        "total_s",
                    )
                ),
            ]
        )
        for kind in ("tracks", "fused") if key == "spansfm" else ("tracks",):
            g = [r for r in clouds if r["method"] == key and r["output"] == kind]
            if sorted(r["scene"] for r in g) != list(SCENES):
                raise ValueError(f"Incomplete geometry rows for {key}/{kind}")
            name = label + (" · full" if kind == "fused" else " · sparse")
            geometry.append(
                [
                    name,
                    f"{average(g, 'points'):,.0f}",
                    *(
                        f"{100 * average(g, k):.2f}"
                        for k in ("point_to_mesh_m", "mesh_to_point_m", "cd_m")
                    ),
                    *(
                        f"{average(g, k):.2%}"
                        for k in ("precision_5cm", "recall_5cm", "f1_5cm")
                    ),
                ]
            )
    print("## Relative poses\n")
    table(["Method", "Cameras", "AUC 1°", "3°", "5°", "10°"], accuracy)
    print(
        "AUC (%) uses every unordered pair and the larger of rotation and translation-direction "
        "errors. Missing cameras score zero on affected pairs. The reference poses come from "
        "the DSLR calibration pipeline.\n"
    )
    print("## Point clouds\n")
    table(
        [
            "Point set",
            "Points",
            "To mesh",
            "From mesh",
            "CD",
            "Precision",
            "Recall",
            "F1",
        ],
        geometry,
    )
    print(
        "We fit a similarity transform to registered camera centres and use every point and "
        "every laser mesh vertex. Chamfer distance (CD) adds the two mean nearest-neighbour "
        "distances. Distances are in centimetres. Precision, recall and F1 use a 5 cm threshold. "
        "SpanSfM’s full output includes its sparse tracks plus depth samples "
        "from the same run. Point counts differ across methods.\n"
    )
    if prefix:
        print(
            "![Five aligned reconstructions per scene, colored by distance to the laser scan](../docs/images/scan-comparison.webp)\n\n"
            "Teal points lie within 5 cm of a scan vertex. Orange points lie farther away. "
            "Each row shares a viewpoint and scale except for the labeled 200× detail. "
            "Magnification affects only the display. Colors and scores use the original alignment.\n"
        )
    outlier = next(
        r for r in poses if r["method"] == "glomap" and r["scene"] == "8c3169b088"
    )
    f1 = next(
        float(r["f1_5cm"])
        for r in clouds
        if r["method"] == "glomap" and r["scene"] == outlier["scene"]
    )
    print(
        f"In the {SCAN_NAMES[outlier['scene']].lower()}, GLOMAP registered {cameras([outlier])} cameras. The median "
        f"camera error after alignment was {float(outlier['median_camera_error_m']):.3f} m "
        f"and F1 was {f1:.2%}. The fit retains outlying cameras and the averages include this scene.\n"
    )
    print("### F1 by scene at 5 cm\n")
    scores = {
        (r["scene"], r["method"], r["output"]): float(r["f1_5cm"]) for r in clouds
    }
    table(
        ["Scene", "COLMAP", "GLOMAP", "InstantSfM", "SpanSfM tracks", "SpanSfM full"],
        [
            [
                SCAN_NAMES[s],
                *(f"{scores[s, m, 'tracks']:.2%}" for m in METHODS),
                f"{scores[s, 'spansfm', 'fused']:.2%}",
            ]
            for s in SCENES
        ],
    )
    print("## Timing protocol\n")
    table(
        [
            "Seconds per scene",
            "Extract",
            "Match",
            "Setup & checks",
            "Map & output",
            "Total",
        ],
        times,
    )
    print(
        "COLMAP, GLOMAP and InstantSfM share one exhaustive CUDA RootSIFT pass per scene. "
        "Each total charges that pass once. Their mapping clocks include native model "
        "export. SpanSfM selects pairs, extracts at 448 or 640 pixels wide and stops "
        "at a synchronized in-memory cloud. Its setup is included in extraction. "
        "Sparse and full refer to the same run.\n"
    )
    print(
        "The baselines use one measured run per scene. SpanSfM uses one warmup and the "
        "median-time run of three. Runs shared the host with other jobs. The timings "
        "describe these pipelines under different loads, thread counts and output boundaries.\n"
    )
    print("## Recorded configurations\n")
    print(
        "- **Shared front end.** PyCOLMAP 4.2.1, 18 threads, seed 0, full-size images, "
        "exhaustive matching and geometric verification. Setup and pre-match checks are "
        "timed. Post-run validation is excluded. No pose priors were present."
    )
    print(
        "- **COLMAP and GLOMAP.** PyCOLMAP incremental and global mapping on CPU, "
        "Ceres 2.2.0, eight threads, seed 0. Mapper setup, database validation, "
        "private database copies and NPZ conversion are excluded."
    )
    print(
        "- **[InstantSfM](https://github.com/cre185/InstantSfM/tree/d3e599e1a42b4c5a806a84d9f383e1005d25f61b).** "
        "SolveGlobalMapper, seed 0, no view-graph calibration, intrinsic updates, depth "
        "or semantics. Track IDs use 64-bit integers for NumPy compatibility. Mapping "
        "includes database input and synchronized native export. NPZ conversion is excluded."
    )
    print(
        "- **Hardware.** Intel Xeon Platinum 8362 host. Each GPU job used one A100 SXM4 80 GB. Process startup and scoring are outside the timers.\n"
    )
    print(
        "In the recorded runs, we scored the original pose and point arrays saved as NPZ. PyCOLMAP "
        "rejected inconsistent observation links in InstantSfM’s binary exports. "
        "We checked the exported camera and XYZ fields independently against those arrays. "
        "Neither metric uses observation links.\n"
    )
    print("## Reproduce the tables\n")
    if prefix:
        print(
            "[Run the three baselines](reference/README.md) · [Render the comparisons](README.md#rebuild-the-tables-and-figures)\n"
        )
    print(
        "Run `python benchmarks/baselines.py` from the repository root to rebuild the "
        "tables from the two supplied CSVs. Recomputing the CSVs requires the original "
        "solver outputs and timing logs, which are not distributed here.\n"
    )
    print(
        "```bash\n"
        "python benchmarks/baselines.py --score data/scan runs/scan runs/reference data/scannetpp "
        "--output runs > runs/baselines.md\n"
        "```\n"
    )
    print(
        "The four paths select the prepared ScanNet++ inputs, SpanSfM results, baseline "
        "results and original meshes. Each `runs/reference/<scene>/` contains "
        "`front/features.json` and a folder per method (`colmap`, `glomap`, `instant`) "
        "with `stats.json` and `cloud.npz`. Models use manifest order, `files`, shared "
        "`K`, world-to-camera `R` and `t` with NaNs for missing views, and point coordinates `X`."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--views",
        action="store_true",
        help="Print the Garden and Kitchen table from CSV",
    )
    mode.add_argument(
        "--score-views",
        nargs=3,
        type=Path,
        metavar=("PREPARED", "SPAN", "REFERENCES"),
        help="Score the three Garden and Kitchen reconstructions per scene",
    )
    mode.add_argument(
        "--score",
        nargs=4,
        type=Path,
        metavar=("PREPARED", "SPAN", "REFERENCES", "MESHES"),
        help="Recompute CSVs from existing model outputs and source timing logs",
    )
    parser.add_argument("--output", type=Path, default=RESULTS, help="CSV directory")
    args = parser.parse_args()
    if args.score:
        rescore(*args.score[:3], args.output, meshes=args.score[3])
    if args.score_views:
        rescore(*args.score_views, args.output)
    if args.views or args.score_views:
        view_table(args.output)
    else:
        report(args.output)
