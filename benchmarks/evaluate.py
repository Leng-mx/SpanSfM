"""Evaluate registered poses on calibrated photo sets with the FlashSfM AUC convention.

See https://github.com/harryzhangzhx/FlashSfM/blob/main/flashsfm/evalpose.py
The model and reference are NPZ files with files, R and t (world to camera).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def unpack(model):
    names = [Path(name).stem for name in model["files"].astype(str)]
    R, t = (model[k].astype(float) for k in ("R", "t"))
    n = len(names)
    if len(set(names)) != n or R.shape != (n, 3, 3) or t.shape != (n, 3):
        raise ValueError("Expected distinct image stems, R[N,3,3] and t[N,3]")
    return names, R, t


def relative(R, centres, i, j):
    """Relative rotation and displacement, expressed in camera j."""
    rotation = R[j] @ R[i].transpose(0, 2, 1)
    displacement = (R[j] @ (centres[i] - centres[j])[..., None])[..., 0]
    return rotation, displacement


def pair_auc(R, t, ref_R, ref_t, registered):
    """A missed camera fails every pair containing it. AUC is in percentage points."""
    thresholds = np.array([1, 3, 5, 10])
    credit = np.zeros(4)
    count = len(R)
    if registered.sum() < 4:
        return credit
    i, j = np.triu_indices(count, 1)
    total = len(i)
    good = registered[i] & registered[j]
    i, j = i[good], j[good]
    # Use camera centres explicitly, even for lightly rounded reference rotations.
    centres = -(R.transpose(0, 2, 1) @ t[..., None])[..., 0]
    ref_centres = -(ref_R.transpose(0, 2, 1) @ ref_t[..., None])[..., 0]
    for start in range(0, len(i), 65536):
        part = slice(start, start + 65536)
        pred, a = relative(R, centres, i[part], j[part])
        ref, b = relative(ref_R, ref_centres, i[part], j[part])
        cos_r = (np.sum(pred * ref, axis=(1, 2)) - 1) / 2
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cos_t = np.sum(a * b, axis=1) / (norm + 1e-12)
        # arccos decreases, so min(cos) gives the larger angular error.
        angle = np.degrees(np.arccos(np.clip(np.minimum(cos_r, cos_t), -1, 1)))
        credit += np.maximum(0, 1 - angle[:, None] / thresholds).sum(axis=0)
    return credit * 100 / total


def score(reference, prediction):
    """Score one model in the reference order, including omitted input cameras."""
    with np.load(reference, allow_pickle=False) as ref:
        names, ref_R, ref_t = unpack(ref)
        mask = ref["train"] if "train" in ref else np.ones(len(names), bool)
    if mask.dtype != bool or mask.shape != (len(names),):
        raise ValueError("Invalid reference split")
    selected = [name for name, keep in zip(names, mask) if keep]
    if (
        not selected
        or not np.isfinite(ref_R[mask]).all()
        or not np.isfinite(ref_t[mask]).all()
    ):
        raise ValueError("Empty split or invalid reference cameras")
    with np.load(prediction, allow_pickle=False) as pred:
        outputs, r, v = unpack(pred)
        points = len(pred["X"]) if "X" in pred else 0
    index = {name: i for i, name in enumerate(selected)}
    unknown = set(outputs).difference(index)
    if unknown:
        raise ValueError(f"Output includes non-input frames: {sorted(unknown)[:3]}")
    rows = [index[name] for name in outputs]
    R = np.full_like(ref_R[mask], np.nan)
    t = np.full_like(ref_t[mask], np.nan)
    R[rows], t[rows] = r, v
    valid = np.isfinite(R).all(axis=(1, 2)) & np.isfinite(t).all(axis=1)
    a1, a3, a5, a10 = pair_auc(R, t, ref_R[mask], ref_t[mask], valid)
    return {
        "n": len(selected),
        "reg": int(valid.sum()),
        "points": points,
        "auc1": float(a1),
        "auc3": float(a3),
        "auc5": float(a5),
        "auc10": float(a10),
    }


def timed_score(ref, result):
    model = result / ref.stem / "cloud.npz"
    stats = model.with_name("stats.json")
    if not model.is_file():
        model = result / ref.name
        stats = model.with_suffix(".json")
    row = dict(scene=ref.stem, **score(ref, model))
    fields = ("extraction_s", "matching_s", "solver_s", "total_s")
    data = json.loads(stats.read_text()) if stats.is_file() else {}
    for key, source in [("n", "n"), ("reg", "registered"), ("points", "points")]:
        if source in data and row[key] != data[source]:
            raise ValueError(f"{model} and {stats} disagree on {source}")
    row.update((k, data.get(k)) for k in fields)
    # All released runs have a centred pinhole camera and separate point counts.
    manifest = ref.parent.parent / ref.stem / "input.json"
    meta = json.loads(manifest.read_text()) if manifest.is_file() else {}
    details = data.get("details", {})
    row.update(
        width=meta.get("width"),
        height=meta.get("height"),
        feature_width=data.get("feature_width"),
        sparse_points=details.get("sparse"),
        depth_points=details.get("fused"),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="Output of tools/prepare.py")
    parser.add_argument(
        "results", type=Path, help="Contains <scene>/cloud.npz or <scene>.npz"
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    refs = sorted((args.prepared / "gt").glob("*.npz"))
    rows = [timed_score(ref, args.results) for ref in refs]
    if not rows:
        parser.error(f"No ground truth in {args.prepared / 'gt'}")
    print(
        "Scene        Registered      Points     AUC@1     AUC@3     AUC@5    AUC@10   Time (s)"
    )
    for row in rows:
        elapsed = f"{row['total_s']:.3f}" if row["total_s"] is not None else "—"
        print(
            f"{row['scene']:12} {row['reg']:4}/{row['n']:<4} {row['points']:12,}"
            + "".join(f"{row[k]:10.3f}" for k in ("auc1", "auc3", "auc5", "auc10"))
            + f"{elapsed:>11}"
        )
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
