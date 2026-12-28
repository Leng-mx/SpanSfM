"""Evaluate depth fusion with fixed pose alignment and a point-count control."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def centres(model):
    return -np.einsum("nji,nj->ni", model["R"], model["t"])


def align(X, source, target):
    """Fit a positive-scale similarity using only registered camera centres."""
    keep = np.isfinite(source).all(1) & np.isfinite(target).all(1)
    a, b = source[keep], target[keep]
    if len(a) < 3 or np.linalg.matrix_rank(a - a.mean(0)) < 2:
        raise ValueError("Insufficient camera geometry to estimate scale")
    A, B = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(A.T @ B)
    direction = np.array([1.0, 1.0, np.linalg.det(u @ vt)])
    scale = (s @ direction) / np.sum(A * A)
    return (X - a.mean(0)) @ ((u * direction) @ vt) * scale + b.mean(0)


def mesh_points(folder, scene):
    from plyfile import PlyData

    mesh = folder / scene / "scans/mesh_aligned_0.05.ply"
    if not mesh.is_file():
        mesh = folder / f"{scene}.ply"
    vertices = PlyData.read(mesh)["vertex"]
    return np.column_stack([vertices[key] for key in ("x", "y", "z")])


def distances(points, vertices, index):
    pred = index.query(points, workers=4)[0]
    ref = cKDTree(points).query(vertices, workers=4)[0]
    precision = np.mean(pred <= 0.05)
    recall = np.mean(ref <= 0.05)
    return dict(
        points=len(points),
        point_to_mesh_m=pred.mean(),
        mesh_to_point_m=ref.mean(),
        cd_m=pred.mean() + ref.mean(),
        precision_5cm=precision,
        recall_5cm=recall,
        f1_5cm=2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
    )


def compare(ref_path, run, mesh_root):
    scene = ref_path.stem
    with np.load(ref_path) as gt, np.load(run / scene / "cloud.npz") as model:
        if not np.array_equal(gt["files"], model["files"]):
            raise ValueError(
                "Geometry evaluation requires the complete scene in manifest order"
            )
        X = align(model["X"], centres(model), centres(gt))
        sparse = int(model["sparse_count"])
    vertices = mesh_points(mesh_root, scene)
    index = cKDTree(vertices)
    for kind, points in [("tracks", X[:sparse]), ("fused", X)]:
        yield dict(scene=scene, output=kind, **distances(points, vertices, index))
    # Fixed RNG and full reference mesh. Uniform samples without replacement.
    rng = np.random.default_rng(62)
    rows = [
        distances(X[rng.choice(len(X), sparse, replace=False)], vertices, index)
        for _ in range(8)
    ]
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    means["points"] = sparse
    yield dict(scene=scene, output="matched", **means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("mesh_root", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    refs = sorted((args.prepared / "gt").glob("*.npz"))
    if not refs:
        parser.error("No prepared reference cameras")
    rows = []
    for ref in refs:
        for row in compare(ref, args.results, args.mesh_root):
            print(
                f"{ref.stem} {row['output']:8} {row['points']:7,} points  CD {row['cd_m']:.4f} m"
            )
            rows.append(row)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
