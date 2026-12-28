"""Render the README carousel from paired views of measured feature tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import WIDTH, cameras, unit
from trajectories import DARK

HEIGHT = 672
GOLD = (255, 193, 89)
FRAMES = 43
BAR_HEIGHT = 54
MOBILE_WIDTH = 384
# Landmark ID and camera framing (azimuth, elevation, span, vertical offset, crop).
SCENES = {
    "garden": (2807, (19, 18, 2.88, 0.38, 1.22)),
    "kitchen": (427, (159, 21, 3.10, 0.408, 1.30)),
    "flowers": (43537, (74, 30, 2.56, 0.49, 0.90)),
    "bonsai": (1063, (103, 18, 2.84, 0.393, 1.00)),
    "truck": (50626, (10, 31, 3.20, 0.508, 0.96)),
    "counter": (34444, (232, 24, 2.87, 0.39, 1.065)),
}


def render(model, track, framing):
    azimuth, elevation, span, offset, clip = framing
    # Normalize once in the camera rig's frame. Keep the same 3D crop for both views.
    R, K = model["R"], model["K"]
    C = -np.einsum("nji,nj->ni", R, model["t"])
    if not np.isfinite(C).all():
        raise ValueError("Expected a fully registered model")
    center = C.mean(0)
    radius = np.linalg.norm(C - center, axis=1).mean()
    C = (C - center) / radius
    X = (model["X"] - center) / radius
    obs = np.unique(model["ci"][model["pi"] == track])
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
    visible = np.flatnonzero(np.linalg.norm(X, axis=1) < clip)
    if track not in visible:
        raise ValueError("Selected landmark lies outside the scene crop")
    cyan = cyan.astype(np.uint8)
    rgb = model["rgb"]
    u, v = K[0, 2] / K[0, 0], K[1, 2] / K[1, 1]
    plane = np.array([[-u, -v, 1], [u, -v, 1], [u, v, 1], [-u, v, 1]]) * 0.09
    corners = C[obs, None, :] + plane @ R[obs]
    w, h = 2 * WIDTH, 2 * HEIGHT

    def rotation(t):
        a, b = np.radians([azimuth + 10 * t, elevation + 1.5 * t])
        x = right * np.cos(a) - front * np.sin(a)
        z = right * np.sin(a) + front * np.cos(a)
        y = down * np.cos(b) - z * np.sin(b)
        return np.stack([x, y, np.cross(x, y)], axis=1) * (w / span)

    # A stable subset of camera icons across the loop. Every camera center is shown.
    bases = [rotation(-np.cos(t)) for t in np.linspace(0, np.pi, FRAMES)]
    paths = (C @ np.array(bases[::6]))[:, :, :2]
    wireframes = []
    for i in range(len(C)):
        gaps = np.linalg.norm(paths[:, wireframes] - paths[:, i, None], axis=2)
        if not wireframes or (gaps.min() > 0.043 * w and gaps[0].min() > 0.074 * w):
            wireframes.append(i)

    segments = np.flatnonzero(np.linalg.norm(np.diff(C, axis=0), axis=1) < 0.33)
    ids = np.arange(len(C))
    for basis in bases:

        def project(points):
            return points @ basis + [w / 2, h * offset, 0]

        img = Image.new("RGB", (w * 2, h), DARK.background)
        draw = ImageDraw.Draw(img, "RGBA")
        uvz = project(X)
        order = visible[np.argsort(-uvz[visible, 2])]
        for i in order:
            px, py = uvz[i, :2]
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), tuple(rgb[i]))
            if i < n:
                px += w
                draw.ellipse((px - 4, py - 4, px + 4, py + 4), tuple(cyan[i]))
        cameras(draw, project, C, R, K, 1, ids, DARK, wireframes=wireframes)
        path = project(C)[:, :2] + [w, 0]
        for i in segments:
            draw.line([tuple(path[i]), tuple(path[i + 1])], (54, 92, 114), width=3)
        for px, py in path:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), (106, 153, 176))
        target = tuple(uvz[track, :2] + [w, 0])
        for px, py in path[obs]:
            draw.line([(px, py), target], (*GOLD, 204), width=4)
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), GOLD)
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


def caption(scene, stats, *, mobile=False):
    """Render the label once per scene so that the text stays still during the orbit."""
    width, height = (448, 76) if mobile else (WIDTH, BAR_HEIGHT)
    bar = Image.new("RGB", (width * 2, height * 2), DARK.background)
    draw = ImageDraw.Draw(bar)
    title = ImageFont.truetype("Lato-Bold.ttf", 42)
    text = ImageFont.truetype("Lato-Regular.ttf", 34)
    x, y = (36, 36) if mobile else (52, 48)
    draw.text((x, y), scene.title(), "#f3f7fa", title, anchor="lm")
    label = (
        f"{stats['registered']:,} views    ·    {stats['points']:,} points"
        f"    ·    {stats['total_s']:.2f} s"
    )
    if "A100" in stats["device"]:
        label += " on A100"
    draw.text((x, 95) if mobile else (266, y + 1), label, "#c0d1df", text, anchor="lm")
    step = 42 if mobile else 64
    for i, name in enumerate(SCENES):
        start = width * 2 - x - (len(SCENES) - i) * step
        color = GOLD if name == scene else (64, 83, 101)
        draw.rectangle((start, y - 3, start + step - 12, y + 2), color)
    return bar


def stack(frame, width):
    """Keep the same field of view on narrow displays by stacking the two panels."""
    h = round(frame.height * 2 * width / frame.width)
    pair = frame.resize((2 * width, h), Image.Resampling.LANCZOS)
    image = Image.new("RGB", (width, 2 * h))
    for i in range(2):
        image.paste(pair.crop((i * width, 0, (i + 1) * width, h)), (0, i * h))
    return image


def compose(frame, bar):
    image = Image.new("RGB", (frame.width, frame.height + bar.height))
    image.paste(frame)
    image.paste(bar, (0, frame.height))
    return image


def save_loop(frames, path, quality):
    # Ease into each shot and briefly hold each endpoint before the next cut.
    duration = [170] + [70] * (FRAMES - 2) + [210]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration * len(SCENES),
        loop=0,
        quality=quality,
        method=4,
    )


def carousel(results, output):
    output.mkdir(parents=True, exist_ok=True)
    desktop, mobile = [], []
    row_height = HEIGHT + 2 * BAR_HEIGHT
    posters = Image.new("RGB", (2 * WIDTH, row_height * len(SCENES)), DARK.background)
    for row, (scene, (track, framing)) in enumerate(SCENES.items()):
        folder = results / scene
        stats = json.loads((folder / "stats.json").read_text())
        bar = caption(scene, stats)
        wide = bar.resize((WIDTH, BAR_HEIGHT), Image.Resampling.LANCZOS)
        narrow = caption(scene, stats, mobile=True).resize(
            (MOBILE_WIDTH, 66), Image.Resampling.LANCZOS
        )
        with np.load(folder / "cloud.npz") as data:
            if (
                len(data["R"]) != stats["registered"]
                or len(data["X"]) != stats["points"]
            ):
                raise ValueError(f"Check the timing record for {scene}")
            for i, frame in enumerate(render(data, track, framing)):
                if i == FRAMES // 2:
                    still = frame.resize((2 * WIDTH, HEIGHT), Image.Resampling.LANCZOS)
                    posters.paste(compose(still, bar), (0, row_height * row))
                    if scene == "garden":
                        still.save(output / "garden.webp", quality=95, method=5)
                        stacked = stack(still, WIDTH)
                        stacked.save(
                            output / "garden-mobile.webp", quality=88, method=5
                        )
                pair = frame.resize((WIDTH, HEIGHT // 2), Image.Resampling.LANCZOS)
                desktop.append(compose(pair, wide))
                mobile.append(compose(stack(pair, MOBILE_WIDTH), narrow))
    posters.save(output / "scenes-stills.webp", quality=91, method=5)
    save_loop(desktop, output / "scenes.webp", 68)
    save_loop(mobile, output / "scenes-mobile.webp", 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="Folder containing one run per scene"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    carousel(args.results, args.output)
