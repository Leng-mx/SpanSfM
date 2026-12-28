"""Render the README figures from estimated point clouds and camera poses.

Requires NumPy and Pillow. By default, supply the directory with Garden and
Kitchen results (<scene>/cloud.npz). For --gallery, supply the parent of
the eth3d/ and tnt/ result directories. No source images or reference poses.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BACKGROUND = (248, 248, 244)
WIDTH = 1024  # Width of one panel, rendered at 2x for antialiasing.
# Azimuth, elevation, panel span, vertical offset, clipping radius.
OVERVIEW = {
    "garden": (5, 23, 3.58, 0.365, 1.68),
    "kitchen": (211, 23, 3.36, 0.405, 1.52),
}


@dataclass(frozen=True)
class Palette:
    background: tuple = BACKGROUND
    path: tuple = ((23, 45, 54), (30, 106, 111), (159, 105, 74), (198, 62, 25))
    plane_alpha: int = 30


PAPER = Palette()


def unit(v):
    return v / np.linalg.norm(v)


def cameras(
    draw,
    project,
    centers,
    rotations,
    K,
    radius,
    frame_ids,
    palette=PAPER,
    *,
    wireframes=None,
):
    """Show all registered centers. A fixed wireframe subset avoids popping during motion."""
    u, v = K[0, 2] / K[0, 0], K[1, 2] / K[1, 1]
    plane = np.array([[-u, -v, 1], [u, -v, 1], [u, v, 1], [-u, v, 1]]) * (
        0.138 * radius
    )
    corners = project(centers[:, None, :] + plane @ rotations)[:, :, :2]
    xy = project(centers)[:, :2]
    order = frame_ids / max(frame_ids[-1], 1)
    colors = (
        np.column_stack(
            [
                np.interp(order, [0, 0.44, 0.63, 1], channel)
                for channel in zip(*palette.path)
            ]
        )
        .round()
        .astype(int)
    )

    shown = []
    for i, (x, y) in enumerate(xy):
        color = tuple(colors[i])
        if (
            i
            and frame_ids[i] == frame_ids[i - 1] + 1
            and np.linalg.norm(centers[i] - centers[i - 1]) < 0.33 * radius
        ):
            draw.line([tuple(xy[i - 1]), (x, y)], (*color, 190), width=3)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), (*color, 235))
        if wireframes is not None:
            if i not in wireframes:
                continue
        elif (
            shown
            and np.linalg.norm(xy[shown] - xy[i], axis=1).min() < 0.073 * 2 * WIDTH
        ):
            continue
        shown.append(i)
        box = list(map(tuple, corners[i]))
        draw.polygon(box, (*color, palette.plane_alpha))
        draw.line(box + [box[0]], color, width=4)
        for corner in box:
            draw.line([corner, (x, y)], (*color, 240), width=3)


def panel(
    model,
    framing,
    height,
    *,
    sparse=False,
    show_cameras=False,
    vertical=1,
    palette=PAPER,
):
    """Orthographic view in a frame relative to the camera rig, with a spherical crop."""
    azimuth, elevation, span, offset, clip = framing
    R, t = model["R"], model["t"]
    ids = np.flatnonzero(np.isfinite(t).all(1) & np.isfinite(R).all((1, 2)))
    R = R[ids]
    centers = -np.einsum("nji,nj->ni", R, t[ids])
    pivot = centers.mean(0)
    radius = np.linalg.norm(centers - pivot, axis=1).mean()
    down = unit(R[:, vertical].mean(0))
    right = unit(np.cross(down, R[0, 2]))
    front = np.cross(right, down)
    a, b = np.deg2rad([azimuth, elevation])
    x = right * np.cos(a) - front * np.sin(a)
    z = right * np.sin(a) + front * np.cos(a)
    y = down * np.cos(b) - z * np.sin(b)
    frame = np.stack([x, y, np.cross(x, y)], axis=1)
    w, h = 2 * WIDTH, 2 * height

    def project(points):
        return (points - pivot) @ frame * (w / (span * radius)) + [w / 2, offset * h, 0]

    count = int(model["sparse_count"]) if sparse else len(model["X"])
    points = model["X"][:count]
    uvz = project(points)
    u, v, depth = uvz.T
    crop = np.linalg.norm(points - pivot, axis=1) < clip * radius
    ids_in = np.flatnonzero(crop & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    # Far to near, with the same disk radius on both sides of the comparison.
    image = Image.new("RGB", (w, h), palette.background)
    draw = ImageDraw.Draw(image, "RGBA")
    for i in ids_in[np.argsort(-depth[ids_in])]:
        px, py = u[i], v[i]
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), tuple(model["rgb"][i]))
    if show_cameras:
        cameras(draw, project, centers, R, model["K"], radius, ids, palette)
    return image.resize((WIDTH, height), Image.Resampling.LANCZOS)


def load_model(scene):
    with np.load(scene / "cloud.npz") as data:
        return {k: data[k] for k in ("R", "t", "K", "X", "rgb", "sparse_count")}


def gallery(results, output):
    # Use the cameras' local x-axis as the display vertical for Statue.
    views = [
        ("eth3d/facade", (92, 33, 6.86, 0.771, 3.18)),
        ("eth3d/statue", (112, 43, 3.98, 0.274, 1.53)),
        ("tnt/tnt_intrmdt_Lighthouse", (207, 31, 3.17, 0.466, 1.19)),
        ("tnt/tnt_intrmdt_Horse", (157, 32, 3.66, 0.445, 0.99)),
    ]
    height = 601
    image = Image.new("RGB", (2 * WIDTH, 2 * height), BACKGROUND)
    for i, (scene, framing) in enumerate(views):
        model = load_model(results / scene)
        tile = panel(
            model,
            framing,
            height,
            show_cameras=True,
            vertical=0 if scene == "eth3d/statue" else 1,
        )
        image.paste(tile, ((i % 2) * WIDTH, (i // 2) * height))
    image.save(output / "gallery.webp", quality=92, method=5)


def inspector(root, output):
    """Reproduce the two-scene interactive example with the cover orientation."""
    from explore import pack, write

    models = []
    for scene, angle, radius, height in (
        ("garden", [58, 13], 1.27, 0.621),
        ("kitchen", [211, 23], 1.5, 0.594),
    ):
        model = pack(root / scene)
        model.update(zoom=1.10, angle=angle, radius=radius, centre=[0, height, 0])
        models.append(model)
    write(models, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--gallery", action="store_true", help="Render ETH3D and Tanks and Temples"
    )
    parser.add_argument(
        "--inspector", type=Path, help="Also write the Garden and Kitchen HTML demo"
    )
    args = parser.parse_args()
    if args.inspector and args.gallery:
        parser.error(
            "The inspector requires the directory containing Garden and Kitchen"
        )
    if args.inspector:
        inspector(args.results, args.inspector)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.gallery:
        gallery(args.results, args.output)
        return
    from cover import cover

    cover(load_model(args.results / "garden")).save(
        args.output / "cover.webp", quality=93, method=6
    )
    details = {
        "garden": (75, 20, 1.98, -0.085, 1.46),
        "kitchen": (166, 26, 2.08, 0.075, 1.29),
    }
    overview = Image.new("RGB", (2 * WIDTH, 700), BACKGROUND)
    comparison = Image.new("RGB", (2 * WIDTH + 4, 2 * 600 + 4), BACKGROUND)
    for row, (scene, wide) in enumerate(OVERVIEW.items()):
        model = load_model(args.results / scene)
        overview.paste(panel(model, wide, 700, show_cameras=True), (row * WIDTH, 0))
        for col in (0, 1):
            tile = panel(model, details[scene], 600, sparse=col == 0)
            comparison.paste(tile, (col * (WIDTH + 4), row * 604))
    overview.save(args.output / "overview.webp", quality=92, method=5)
    comparison.save(args.output / "fusion.webp", quality=92, method=5)


if __name__ == "__main__":
    main()
