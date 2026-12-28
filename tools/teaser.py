"""Render two synchronized views of Garden with one measured feature track."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render import WIDTH, cameras, unit
from trajectories import DARK

HEIGHT = 672
GOLD = (255, 193, 89)
FRAMES = 96


def render(model, track):
    # Normalize once in the camera rig's frame. Keep the same 3D crop for both views.
    R, K = model["R"], model["K"]
    C = -np.einsum("nji,nj->ni", R, model["t"])
    if not np.isfinite(C).all():
        raise ValueError("Expected a fully registered Garden model")
    center = C.mean(0)
    radius = np.linalg.norm(C - center, axis=1).mean()
    C = (C - center) / radius
    X = (model["X"] - center) / radius
    obs = model["ci"][model["pi"] == track]
    n = int(model["sparse_count"])
    if not 0 <= track < n or len(obs) < 2:
        raise ValueError("Choose a sparse landmark with at least two observations")
    down = unit(R[:, 1].mean(0))
    right = unit(np.cross(down, R[0, 2]))
    front = np.cross(right, down)

    # Log scale for track length, from two to twenty observations.
    counts = np.bincount(model["pi"], minlength=n)
    strength = np.clip(np.log10(np.maximum(counts, 2) / 2), 0, 1)
    colors = [(44, 102, 141), (47, 170, 184), (187, 245, 238)]
    cyan = np.column_stack([np.interp(strength, [0, 0.5, 1], v) for v in zip(*colors)])
    visible = np.flatnonzero(np.linalg.norm(X, axis=1) < 1.22)
    cyan = cyan.astype(np.uint8)
    rgb = model["rgb"]
    u, v = K[0, 2] / K[0, 0], K[1, 2] / K[1, 1]
    plane = np.array([[-u, -v, 1], [u, -v, 1], [u, v, 1], [-u, v, 1]]) * 0.09
    corners = C[obs, None, :] + plane @ R[obs]
    w, h = 2 * WIDTH, 2 * HEIGHT

    def rotation(phase):
        a, b = np.radians([10 + 14 * np.sin(phase), 18 - 2 * np.cos(phase)])
        x = right * np.cos(a) - front * np.sin(a)
        z = right * np.sin(a) + front * np.cos(a)
        y = down * np.cos(b) - z * np.sin(b)
        return np.stack([x, y, np.cross(x, y)], axis=1) * (w / 2.88)

    # A stable subset of camera icons across the loop. Every camera center is shown.
    bases = [rotation(i * 2 * np.pi / FRAMES) for i in range(FRAMES)]
    paths = (C @ np.array(bases[::8]))[:, :, :2]
    wireframes = []
    for i in range(len(C)):
        gaps = np.linalg.norm(paths[:, wireframes] - paths[:, i, None], axis=2)
        if not wireframes or (gaps.min() > 0.043 * w and gaps[0].min() > 0.074 * w):
            wireframes.append(i)

    for basis in bases:

        def project(points):
            return points @ basis + [w / 2, h * 0.378, 0]

        img = Image.new("RGB", (w * 2, h), DARK.background)
        draw = ImageDraw.Draw(img, "RGBA")
        uvz = project(X)
        for i in visible[np.argsort(-uvz[visible, 2])]:
            px, py = uvz[i, :2]
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), tuple(rgb[i]))
            if i < n:
                px += w
                draw.ellipse((px - 4, py - 4, px + 4, py + 4), tuple(cyan[i]))
        ids = np.arange(len(C))
        cameras(draw, project, C, R, K, 1, ids, DARK, wireframes=wireframes)
        path = project(C)[:, :2] + [w, 0]
        draw.line(list(map(tuple, path)), (54, 92, 114), width=3)
        for px, py in path:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), (106, 153, 176))
        target = tuple(uvz[track, :2] + [w, 0])
        for p in path[obs]:
            draw.line([tuple(p), target], (*GOLD, 204), width=4)
        for p, box in zip(path[obs], project(corners)[:, :, :2] + [w, 0]):
            box = list(map(tuple, box))
            draw.polygon(box, (*GOLD, 64))
            draw.line(box + [box[0]], GOLD, width=4)
            for pt in box:
                draw.line([tuple(p), pt], GOLD, width=4)
        px, py = target
        draw.ellipse(
            (px - 33, py - 33, px + 33, py + 33), DARK.background, outline=GOLD, width=6
        )
        draw.ellipse((px - 12, py - 12, px + 12, py + 12), GOLD)
        yield img


def stills(frame, output):
    """A high-resolution static view and a stacked layout for narrow screens."""
    poster = frame.resize((2 * WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    poster.save(output / "garden.webp", quality=95, method=5)
    mobile = Image.new("RGB", (WIDTH, 2 * HEIGHT))
    for col in range(2):
        tile = poster.crop((col * WIDTH, 0, (col + 1) * WIDTH, HEIGHT))
        mobile.paste(tile, (0, col * HEIGHT))
    mobile.save(output / "garden-mobile.webp", quality=88, method=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--track", type=int, default=2807)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    with np.load(args.model) as data:
        for i, frame in enumerate(render(data, args.track)):
            if i == 0:
                stills(frame, args.output)
            frames.append(frame.resize((1024, 336), Image.Resampling.LANCZOS))
    frames[0].save(
        args.output / "garden-orbit.webp",
        save_all=True,
        append_images=frames[1:],
        duration=55,
        loop=0,
        quality=65,
        method=4,
    )
