"""Prepare all calibrated views from the NerfBaselines Tanks and Temples 2down archives.

Extract each <scene>_2down.tar.gz into one source directory. Keep the original
<scene>/sparse/ and <scene>/images_2/ folders. The solver receives the JPEGs
and intrinsics only. The COLMAP poses are written separately under gt/.
"""

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare import calibration, photos, poses  # noqa: E402

TANKS = [
    f"tnt_{split}_{scene}"
    for split, scenes in (
        ("trng", "Barn Caterpillar Church Courthouse Ignatius Meetingroom Truck"),
        ("intrmdt", "Family Francis Horse Lighthouse M60 Panther Playground Train"),
        ("advn", "Auditorium Ballroom Courtroom Museum Palace Temple"),
    )
    for scene in scenes.split()
]


def prepare(root, dest, scene, copy=False):
    source = root / scene.split("_")[-1].lower()
    model = source / "sparse"
    paths = photos(source / "images_2")
    with Image.open(paths[0]) as image:
        w, h = image.size

    # NerfBaselines v1 rescales each axis by its actual image ratio. For odd
    # dimensions rounding the output up changes the factor slightly from 0.5.
    camera_file = model / "cameras.bin"
    camera, K = calibration(camera_file, w, h)
    full_w, full_h = struct.unpack_from("<QQ", camera_file.read_bytes(), 16)
    if (w, h) != ((full_w + 1) // 2, (full_h + 1) // 2):
        raise ValueError(f"Expected undistorted 2down image dimensions in {source}")
    ref = poses(model / "images.bin", camera)
    if set(ref) != {p.stem for p in paths}:
        raise ValueError(f"Expected one pose per JPEG and no extra poses in {scene}")
    for path in paths:
        with Image.open(path) as im:
            if im.size != (w, h) or im.format != "JPEG" or im.mode != "RGB":
                raise ValueError(f"Inconsistent size, format or colour mode: {path}")

    out = dest / scene
    reference = dest / "gt" / f"{scene}.npz"
    if out.exists() or reference.exists():
        raise FileExistsError(f"Choose a new output directory for {scene}")
    (out / "images").mkdir(parents=True)
    for path in paths:
        target = out / "images" / path.name
        if copy:
            shutil.copyfile(path, target)
        else:
            target.symlink_to(path.resolve())

    names = [p.name for p in paths]
    R, t = zip(*(ref[p.stem] for p in paths))
    reference.parent.mkdir(exist_ok=True)
    np.savez(reference, files=names, R=R, t=t, K=K, train=np.ones(len(paths), bool))
    meta = {"files": names, "width": w, "height": h, "K": K}
    (out / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{scene}   {len(names)} cameras   {w} x {h}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Parent of the extracted scenes")
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=TANKS, default=TANKS)
    parser.add_argument("--copy", action="store_true", help="Copy instead of linking")
    args = parser.parse_args()
    for scene in args.scenes:
        prepare(args.source, args.output, scene, args.copy)
