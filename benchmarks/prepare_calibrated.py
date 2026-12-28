"""Prepare undistorted ETH3D DSLR images with a shared centred calibration.

Requires pycolmap and Pillow. See README.md for archive layout and evaluation limits.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ETH3D = [
    "courtyard",
    "delivery_area",
    "electro",
    "facade",
    "kicker",
    "meadow",
    "office",
    "pipes",
    "playground",
    "relief",
    "relief_2",
    "terrace",
    "terrains",
    "botanical_garden",
    "boulders",
    "bridge",
    "door",
    "exhibition_hall",
    "lecture_room",
    "living_room",
    "lounge",
    "observatory",
    "old_computer",
    "statue",
    "terrace_2",
]


def prepare(root, dest, scene, long_edge):
    import pycolmap

    images = root / scene / "images"
    model = root / scene / "dslr_calibration_undistorted"
    if not images.is_dir():
        raise FileNotFoundError(f"Expected undistorted JPEGs at {images}")
    paths = sorted(
        (p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"}),
        key=lambda p: p.name,
    )
    reconstruction = pycolmap.Reconstruction(model)
    by_name = {Path(i.name).name: i for i in reconstruction.images.values()}
    names = [p.name for p in paths]
    if (
        len(names) != len(set(names))
        or set(names) != set(by_name)
        or len(names) != len(reconstruction.images)
        or len(names) < 4
    ):
        raise ValueError(f"Need a complete, one-to-one image/pose mapping in {scene}")

    if len(names) < 7:
        print(f"{scene} has {len(names)} views. SpanSfM needs 7 registered cameras.")
    views = [by_name[n] for n in names]
    cameras = [reconstruction.cameras[v.camera_id] for v in views]
    if any(c.model.name not in {"PINHOLE", "SIMPLE_PINHOLE"} for c in cameras):
        raise ValueError(
            "Distorted images must first be undistorted using their true calibration"
        )
    # Crop the common angular field around the optical axis. No orientation is changed.
    shape = np.array([(c.width, c.height) for c in cameras])
    centre = np.array([(c.principal_point_x, c.principal_point_y) for c in cameras])
    focal = np.array([(c.focal_length_x, c.focal_length_y) for c in cameras])
    radius = (np.minimum(centre, shape - centre) / focal).min(axis=0)
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError(f"Unsupported principal point or focal length in {scene}")
    size = np.rint(radius * (long_edge / max(radius))).astype(int)
    K = np.diag([*(size / (2 * radius)), 1])
    K[:2, 2] = (size - 1) / 2
    out = dest / scene
    ref = dest / "gt" / f"{scene}.npz"
    if out.exists() or ref.exists():
        raise FileExistsError(f"Choose a new output directory for {scene}")
    (out / "images").mkdir(parents=True)

    def rectify(i):
        path = paths[i]
        with Image.open(path) as image:
            if image.size != tuple(shape[i]):
                raise ValueError(f"Calibration and image dimensions differ for {path}")
            half = focal[i] * radius
            low = np.maximum(centre[i] - half, 0)
            high = np.minimum(centre[i] + half, shape[i])
            target = image.convert("RGB").resize(
                tuple(size), Image.Resampling.LANCZOS, box=(*low, *high)
            )
            target.save(out / "images" / path.name, quality=95, subsampling=0)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(rectify, range(len(paths))))

    meta = {
        "files": names,
        "width": int(size[0]),
        "height": int(size[1]),
        "K": K.tolist(),
    }
    (out / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    transforms = np.stack([v.cam_from_world().matrix() for v in views])
    ref.parent.mkdir(exist_ok=True)
    np.savez(ref, files=names, R=transforms[:, :, :3], t=transforms[:, :, 3], K=K)
    print(f"{scene}   {len(paths)} cameras   {size[0]} x {size[1]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=ETH3D, default=ETH3D)
    parser.add_argument("--long-edge", type=int, default=3200)
    args = parser.parse_args()
    if args.long_edge < 24 or args.long_edge > 16384:
        parser.error("Choose a long edge between 24 and 16384 pixels")
    for scene in args.scenes:
        prepare(args.source, args.output, scene, args.long_edge)
