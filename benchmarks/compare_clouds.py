"""Plot the estimated ScanNet++ point sets against a common 5 cm tolerance."""

import argparse
from pathlib import Path

import numpy as np
from geometry import align, centres, mesh_points
from PIL import Image, ImageDraw, ImageFont
from report import SCAN_NAMES
from scipy.spatial import cKDTree

# Crop centre (m), width (m), ceiling cut (m), azimuth and elevation (degrees).
VIEWS = {
    "00777c41d4": ((4.4, 4.2, 1.35), 12.5, 2.95, -25, 35),
    "00a231a370": ((3, 2.4, 1.2), 9, 2.30, -25, 35),
    "0f69aefe3d": ((1.9, 0.95, 0.95), 5, 2.10, 200, 55),
    "8c3169b088": ((2.25, 1.65, 1), 6.5, 2.10, 200, 55),
    "ff17657f71": ((2.8, 1, 1.15), 6, 2.55, -23, 37),
}
W, H, GAP = 560, 412, 24
LABEL = 288
BG = (15, 22, 31)
NEAR, FAR = (89, 227, 220), (255, 164, 100)


def detail_view(u, v):
    """Magnify a collapsed projection only. Never refit the 3D alignment."""
    if not len(u):
        return u, v, 1
    # Use the central 99% only to estimate display size. Keep every candidate.
    width, height = np.ptp(np.percentile([u, v], [0.5, 99.5], axis=1), axis=0)
    extent = max(width, height * W / H)
    if not 0 < extent < 0.01:
        return u, v, 1
    zoom = next(k for k in (200, 100, 50) if extent * k <= 0.8)
    return (u - np.median(u)) * zoom, (v - np.median(v)) * zoom, zoom


def project(xyz, distances, view):
    """One common orthographic projection and depth shading for the entire row."""
    centre, span, roof, azimuth, elevation = view
    a, b = np.radians([azimuth, elevation])
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    basis = np.array([[ca, sa, 0], [sa * sb, -ca * sb, -cb], [sa * cb, -ca * cb, sb]])
    u, v, z = ((xyz - centre) @ basis.T / span).T
    u, v, zoom = detail_view(u, v)
    x, y = (u + 0.5) * 2 * W, v * 2 * W + H
    keep = (x >= 0) & (x < 2 * W) & (y >= 0) & (y < 2 * H)
    ids = np.flatnonzero(keep & (xyz[:, 2] > -0.2) & (xyz[:, 2] < roof))
    ids = ids[np.argsort(z[ids])]
    base = np.where(distances[ids, None] <= 0.05, NEAR, FAR)
    colors = (base * np.clip(0.78 + z[ids, None], 0.3, 1)).astype(np.uint8)
    tile = Image.new("RGB", (2 * W, 2 * H), BG)
    draw = ImageDraw.Draw(tile)
    for px, py, col in zip(x[ids], y[ids], colors):
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), tuple(col))
    if zoom > 1:
        draw.text(
            (26, 22),
            f"{zoom}×",
            fill="#f4f7fb",
            font=ImageFont.truetype("Lato-Bold.ttf", 92),
            anchor="lt",
            stroke_width=7,
            stroke_fill=BG,
        )
    return tile.resize((W, H), Image.Resampling.LANCZOS)


def panels(scene, prepared, span, references, meshes):
    vertices = cKDTree(mesh_points(meshes, scene))
    with np.load(prepared / "gt" / f"{scene}.npz") as gt:
        files, target = gt["files"], centres(gt)
    for method in ("colmap", "glomap", "instant", "spansfm"):
        folder = span / scene if method == "spansfm" else references / scene / method
        with np.load(folder / "cloud.npz") as model:
            if not np.array_equal(files, model["files"]):
                raise ValueError(f"Unexpected camera order for {scene} {method}")
            xyz = align(model["X"], centres(model), target)
            error = vertices.query(xyz, workers=4)[0]
            if method == "spansfm":
                n = int(model["sparse_count"])
                yield project(xyz[:n], error[:n], VIEWS[scene])
            yield project(xyz, error, VIEWS[scene])


def render(prepared, span, references, meshes, output):
    columns = ("COLMAP", "GLOMAP", "InstantSfM", "SpanSfM · tracks", "SpanSfM · full")
    img = Image.new(
        "RGB",
        (LABEL + W * len(columns) + 24, 208 + H * len(VIEWS) + GAP * (len(VIEWS) - 1)),
        BG,
    )
    draw = ImageDraw.Draw(img)
    head = ImageFont.truetype("Lato-Bold.ttf", 51)
    sub = ImageFont.truetype("Lato-Regular.ttf", 46)
    for j, name in enumerate(columns):
        draw.text((LABEL + j * W + W // 2, 60), name, "#e8f3fa", head, anchor="mm")
    for i, scene in enumerate(VIEWS):
        y = 105 + i * (H + GAP)
        draw.multiline_text(
            (40, y + H // 2),
            SCAN_NAMES[scene].replace(" ", "\n"),
            "#c5d5e0",
            sub,
            anchor="lm",
        )
        for j, tile in enumerate(panels(scene, prepared, span, references, meshes)):
            img.paste(tile, (LABEL + j * W, y))
    for offset, label, color in [
        (1000, "Within 5 cm of the scan", NEAR),
        (1660, "More than 5 cm away", FAR),
    ]:
        y = img.height - 58
        draw.ellipse((offset - 43, y - 12, offset - 19, y + 12), fill=color)
        draw.text((offset, y), label, "#dde7ef", sub, anchor="lm")
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output, quality=93, method=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "span", "references", "meshes", "output"):
        parser.add_argument(name, type=Path)
    render(**vars(parser.parse_args()))
