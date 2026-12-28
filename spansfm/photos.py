"""Prepare an ordered sequence of undistorted RGB JPEGs with a shared focal length."""

import json
import math
import shutil

from PIL import Image


def prepare(source, output, fx, fy=None, copy=False):
    """Validate all inputs before creating a manifest or staging the JPEGs."""
    if fy is None:
        fy = fx
    if not all(math.isfinite(f) and f > 0 for f in (fx, fy)):
        raise ValueError(
            "Focal lengths must be positive, finite and expressed in pixels"
        )
    paths = sorted(
        p
        for p in source.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not 7 <= len(paths) <= 4096:
        raise ValueError("Expected 7 to 4096 JPEG files in the source directory")
    with Image.open(paths[0]) as image:
        w, h = image.size
    if not all(24 <= n <= 16384 for n in (w, h)):
        raise ValueError("Image dimensions must be between 24 and 16384 pixels")
    for path in paths:
        with Image.open(path) as image:
            if image.size != (w, h) or image.mode != "RGB" or image.format != "JPEG":
                raise ValueError(f"Expected {w} x {h} RGB JPEG: {path}")
            if image.getexif().get(274, 1) != 1:
                raise ValueError(
                    f"Bake the EXIF rotation into the image and adjust calibration: {path}"
                )

    K = [[fx, 0, (w - 1) / 2], [0, fy, (h - 1) / 2], [0, 0, 1]]
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    for src in paths:
        dst = images / src.name
        if copy:
            shutil.copyfile(src, dst)
        else:
            dst.symlink_to(src.resolve())
    meta = {"files": [p.name for p in paths], "width": w, "height": h, "K": K}
    (output / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(paths)} photos, {w} x {h}, ordered by filename")
