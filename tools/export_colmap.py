"""Export registered cameras and observed tracks as a COLMAP text reconstruction."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def numbers(values):
    return " ".join(f"{float(x):.17g}" for x in values)


def export(model, target):
    with np.load(model, allow_pickle=False) as m:
        names, K, R, t = (m[k] for k in ("files", "K", "R", "t"))
        count = int(m["sparse_count"])
        X, colors = m["X"][:count], m["rgb"][:count]
        images, points, uv = (m[k] for k in ("ci", "pi", "uv"))
    # Native pixel (0, 0) is the centre of the upper left pixel.
    cx, cy = K[:2, 2] + 0.5
    intrinsics = numbers([K[0, 0], K[1, 1], cx, cy])
    placed = np.flatnonzero(np.isfinite(t).all(axis=1))
    if np.any(points >= count) or not np.isin(images, placed).all():
        raise ValueError("Missing camera or out-of-range point reference")
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target / "cameras.txt").write_text(
        f"1 PINHOLE {round(2 * cx)} {round(2 * cy)} {intrinsics}\n"
    )
    order = np.argsort(images, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(images, minlength=len(names)))]
    index = np.empty_like(images)
    with (target / "images.txt").open("w") as stream:
        for i in placed:
            q = Rotation.from_matrix(R[i]).as_quat()[[3, 0, 1, 2]]
            stream.write(f"{i + 1} {numbers(q)} {numbers(t[i])} 1 {names[i]}\n")
            rows = order[ends[i] : ends[i + 1]]
            index[rows] = np.arange(len(rows))
            stream.write(
                " ".join(f"{numbers(uv[j] + 0.5)} {points[j] + 1}" for j in rows) + "\n"
            )
    cam = (R[images] @ X[points, :, None])[..., 0] + t[images]
    pixels = cam[:, :2] / cam[:, 2:] * K.diagonal()[:2] + K[:2, 2]
    error = np.bincount(
        points, weights=np.linalg.norm(pixels - uv, axis=1)
    ) / np.bincount(points)
    order = np.argsort(points, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(points))]
    with (target / "points3D.txt").open("w") as stream:
        for i in range(count):
            rows = order[ends[i] : ends[i + 1]]
            track = " ".join(f"{images[j] + 1} {index[j]}" for j in rows)
            stream.write(
                f"{i + 1} {numbers(X[i])} {numbers(colors[i])} {error[i]:.8f} {track}\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="SpanSfM cloud.npz")
    parser.add_argument("target", type=Path, help="New sparse/0 directory")
    args = parser.parse_args()
    export(args.model, args.target)
