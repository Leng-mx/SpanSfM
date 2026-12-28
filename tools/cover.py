"""Draw the Garden cover from one SpanSfM cloud using NumPy and Pillow."""

import numpy as np
from PIL import Image, ImageDraw

PAPER = (248, 248, 244)
TRACK = (23, 45, 54)
FUSED = (212, 83, 48)
WIDTH, HEIGHT = 3070, 1228


def unit(v):
    return v / np.linalg.norm(v)


def project(model):
    """Frame the garden table relative to the estimated camera rig."""
    R, t = model["R"], model["t"]
    good = np.isfinite(t).all(1) & np.isfinite(R).all((1, 2))
    R = R[good]
    centers = -np.einsum("nji,nj->ni", R, t[good])
    pivot = centers.mean(0)
    radius = np.linalg.norm(centers - pivot, axis=1).mean()
    down = unit(R[:, 1].mean(0))
    right = unit(np.cross(down, R[0, 2]))
    front = unit(np.cross(right, down))
    a, b = np.deg2rad([58, 13])
    x = right * np.cos(a) - front * np.sin(a)
    z = right * np.sin(a) + front * np.cos(a)
    y = down * np.cos(b) - z * np.sin(b)
    frame = np.stack([x, y, np.cross(x, y)], axis=1)
    points = (model["X"] - pivot) @ frame / radius
    visible = np.linalg.norm(points, axis=1) < 1.317
    u, v, depth = (points * (WIDTH / 2.62) + [WIDTH / 2, -0.078 * HEIGHT, 0]).T
    visible &= (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    return u, v, depth, visible


def cover(model):
    """Reveal tracks, fused depths and original colors in one projection."""
    u, v, depth, visible = project(model)
    sparse = np.arange(len(u)) < int(model["sparse_count"])
    band = u / WIDTH + 0.136 * (v / HEIGHT - 0.5)
    visible &= sparse | (band > 0.404)

    # Retain luminance variation so the ink colors convey surface shading.
    rgb = model["rgb"]
    ink = np.where(sparse[:, None], TRACK, FUSED)
    tone = (rgb @ [0.3, 0.6, 0.1] / 255 - 0.5)[:, None]
    colors = ink * (1 + 1.29 * np.minimum(tone, 0))
    colors += (255 - ink) * 1.65 * np.maximum(tone, 0)
    colors = colors.astype(np.uint8)
    colors[band > 0.601] = rgb[band > 0.601]

    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    ids = np.flatnonzero(visible)
    for i in ids[np.argsort(-depth[ids])]:
        x, y = int(u[i]), int(v[i])
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), tuple(colors[i]))
    return image.resize((2040, 816), Image.Resampling.LANCZOS)
