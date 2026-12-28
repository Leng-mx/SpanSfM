"""Prepare calibrated views and separate pose references from public scene archives."""

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
from PIL import Image

INDOOR = ("room", "counter", "kitchen", "bonsai")
OUTDOOR = ("bicycle", "flowers", "garden", "stump", "treehill")
SCENES = OUTDOOR + INDOOR + ("train", "truck", "drjohnson", "playroom")
SCAN = ("00777c41d4", "00a231a370", "0f69aefe3d", "8c3169b088", "ff17657f71")


def locate(root, scene):
    """Accept either the extracted archives or one directory per dataset."""
    if scene in OUTDOOR + INDOOR:
        groups = ("mipnerf360", "mipnerf_360", "360_v2", "360_extra_scenes")
    elif scene in ("train", "truck"):
        groups = ("tandt", "tanksandtemples")
    else:
        groups = ("db", "deepblending")
    for prefix in ("", *groups):
        path = root / prefix / scene
        if (path / "sparse").is_dir():
            return path
    raise FileNotFoundError(f"Missing {scene}/sparse under {root}")


def calibration(path, width, height):
    # COLMAP uses pixel-corner coordinates. SpanSfM places the first pixel centre at (0, 0).
    data = path.read_bytes()
    if len(data) != 64:
        raise ValueError(f"Expected one PINHOLE camera in {path}")
    count, camera, model, w, h, fx, fy, cx, cy = struct.unpack("<QIIQQ4d", data)
    if (count, model, 2 * cx, 2 * cy) != (1, 1, w, h) or not (fx > 0 and fy > 0):
        raise ValueError(f"Expected a shared, centred PINHOLE camera in {path}")
    return camera, [
        [fx * width / w, 0, (width - 1) / 2],
        [0, fy * height / h, (height - 1) / 2],
        [0, 0, 1],
    ]


def poses(path, camera):
    """Read world-to-camera poses. Track observations and landmarks are not needed."""
    result = {}
    with path.open("rb") as stream:
        (count,) = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            _, qw, qx, qy, qz, x, y, z, cid = struct.unpack("<I7dI", stream.read(64))
            name = bytearray()
            while (char := stream.read(1)) != b"\0":
                if not char:
                    raise ValueError(f"Truncated image record in {path}")
                name.extend(char)
            (num_points,) = struct.unpack("<Q", stream.read(8))
            stream.seek(24 * num_points, 1)
            stem = Path(name.decode()).stem
            if stem in result or cid != camera:
                raise ValueError(f"Ambiguous camera or filename: {stem}")
            q = np.array([qw, qx, qy, qz])
            a, b, c, d = q / np.linalg.norm(q)
            skew = np.array([[0, -d, c], [d, 0, -b], [-c, b, 0]])
            result[stem] = (np.eye(3) + 2 * (a * skew + skew @ skew), [x, y, z])
    return result


def public_scene(root, scene):
    source = locate(root, scene)
    images = source / (
        "images_4" if scene in OUTDOOR else "images_2" if scene in INDOOR else "images"
    )
    model = source / "sparse"
    if (model / "0").is_dir():
        model /= "0"

    paths = photos(images)
    with Image.open(paths[0]) as im:
        w, h = im.size
    camera, K = calibration(model / "cameras.bin", w, h)
    ref = poses(model / "images.bin", camera)
    if set(ref) != {p.stem for p in paths}:
        raise ValueError(f"Expected one pose per JPEG and no extra poses in {scene}")
    R, t = zip(*(ref[p.stem] for p in paths))
    return paths, w, h, K, {"R": R, "t": t}


def scan_scene(root, scene):
    source = root / scene / "dslr"
    paths = photos(source / "resized_undistorted_images")
    calib = json.loads((source / "nerfstudio/transforms_undistorted.json").read_text())
    w, h = calib["w"], calib["h"]
    if calib["camera_model"] != "PINHOLE" or (calib["cx"] * 2, calib["cy"] * 2) != (
        w,
        h,
    ):
        raise ValueError("Expected centred undistorted ScanNet++ DSLR images")
    K = [[calib["fl_x"], 0, (w - 1) / 2], [0, calib["fl_y"], (h - 1) / 2], [0, 0, 1]]

    # Convert Nerfstudio camera-to-world matrices to COLMAP world-to-camera poses.
    records = calib["frames"] + calib["test_frames"]
    frame = {Path(r["file_path"]).name: r["transform_matrix"] for r in records}
    if len(records) != len(paths) or set(frame) != {p.name for p in paths}:
        raise ValueError(f"Expected one pose per JPEG and no extra poses in {scene}")
    M = np.array([frame[p.name] for p in paths])
    cols = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    centres = M[:, :3, 3] @ cols.T
    R = (cols @ M[:, :3, :3] * [1, -1, -1]).transpose(0, 2, 1)
    ref = {"R": R, "t": -(R @ centres[..., None])[..., 0]}
    return paths, w, h, K, ref


def photos(folder):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    if len(paths) < 4 or len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"Expected distinct JPEG filenames in {folder}")
    return paths


def prepare(root, dest, scene, holdout, copy):
    reader = scan_scene if scene in SCAN else public_scene
    paths, w, h, K, reference = reader(root, scene)
    train = [p for i, p in enumerate(paths) if not holdout or i % 8]
    out = dest / scene
    ref_file = dest / "gt" / f"{scene}.npz"
    if out.exists() or ref_file.exists():
        raise FileExistsError(f"Choose a new output directory for {scene}")

    (out / "images").mkdir(parents=True)
    for p in train:
        with Image.open(p) as image:
            if image.size != (w, h) or image.format != "JPEG" or image.mode != "RGB":
                raise ValueError(
                    f"Inconsistent image dimensions, format or colour mode: {p}"
                )
        target = out / "images" / p.name
        if copy:
            shutil.copyfile(p, target)
        else:
            target.symlink_to(p.resolve())

    meta = {"files": [p.name for p in train], "width": w, "height": h, "K": K}
    (out / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Keep the full reference and explicit split outside the image-only solver input.
    ref_file.parent.mkdir(exist_ok=True)
    np.savez(
        ref_file,
        files=[p.name for p in paths],
        K=K,
        **reference,
        train=np.array([not holdout or i % 8 != 0 for i in range(len(paths))]),
    )
    print(
        f"{scene:<12} {len(train):3d} inputs, {len(paths) - len(train):2d} held out, {w} x {h}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Parent of the scene directories")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=("views", "scannetpp"), default="views")
    parser.add_argument("--scenes", nargs="+", choices=SCENES + SCAN)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Exclude indices 0, 8, 16, ... from solver input",
    )
    parser.add_argument(
        "--copy", action="store_true", help="Copy JPEGs instead of linking them"
    )
    args = parser.parse_args()
    scenes = SCAN if args.dataset == "scannetpp" else SCENES
    if args.scenes and not set(args.scenes).issubset(scenes):
        parser.error("Selected scenes do not match --dataset")
    for scene in args.scenes or scenes:
        prepare(args.source, args.output, scene, args.holdout, args.copy)
