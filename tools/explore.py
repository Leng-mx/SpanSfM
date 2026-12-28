"""Create an offline 3D comparison of feature tracks and depth fusion."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def unit(vector, fallback):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-7 else fallback


def encode(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def pack(folder):
    """Normalize to the camera rig, preserving point order and all measured RGB values."""
    with np.load(folder / "cloud.npz", allow_pickle=False) as m:
        R, t = m["R"], m["t"]
        xyz, rgb = m["X"], m["rgb"]
        sparse = int(m["sparse_count"])
    valid = np.isfinite(t).all(1) & np.isfinite(R).all((1, 2))
    if not valid.any() or not len(xyz):
        raise ValueError(f"No registered model in {folder}")
    if not (xyz.shape == rgb.shape == (len(xyz), 3) and 0 <= sparse <= len(xyz)):
        raise ValueError(f"Inconsistent point data in {folder}")
    R = R[valid]
    centers = -(R.transpose(0, 2, 1) @ t[valid, :, None])[..., 0]
    origin = centers.mean(0)
    radius = np.linalg.norm(centers - origin, axis=1).mean()
    down = unit(R[:, 1].mean(0), R[0, 1])
    candidates = np.cross(down, R[0])
    right = unit(candidates[2], unit(candidates[0], R[0, 2]))
    front = np.cross(right, down)
    xyz = (xyz - origin) @ np.stack([right, down, front], axis=1) / max(radius, 1e-8)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Nonfinite points in {folder}")
    distances = np.linalg.norm(xyz, axis=1)
    focus = float(np.percentile(distances, 90))
    # The orbit target follows the surface even when the cameras surround a table.
    centre = np.median(xyz[distances <= focus], axis=0)
    return {
        "name": folder.name,
        "registered": int(valid.sum()),
        "cameras": len(t),
        "sparse": sparse,
        "total": len(xyz),
        "positions": encode(xyz, "<f4"),
        "colors": encode(rgb, "u1"),
        "radius": max(focus, 1e-5),
        "centre": centre.tolist(),
        "angle": [12, 22],
        "extent": float(distances.max()),
    }


def write(models, output):
    template = Path(__file__).with_name("viewer.html").read_text()
    # Model names may contain markup. Never inject an HTML end tag.
    data = json.dumps(models, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/*MODEL_DATA*/[]", data.replace("<", r"\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenes", nargs="+", type=Path, help="Result folders with cloud.npz"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="New HTML file with embedded point data",
    )
    args = parser.parse_args()
    write([pack(d) for d in args.scenes], args.output)
    print(f"Open {args.output} locally with a WebGL browser")
