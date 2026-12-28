"""Render camera paths from Garden, Kitchen, Flowers and Truck in runs/views."""

import argparse
from pathlib import Path

from PIL import Image
from render import OVERVIEW, WIDTH, Palette, load_model, panel

DARK = Palette(
    background=(15, 22, 31),
    path=((24, 193, 250), (92, 255, 227), (255, 230, 162), (255, 152, 91)),
    plane_alpha=55,
)
OUTDOOR = {
    "flowers": (140, 32, 2.61, 0.49, 0.876),
    "truck": (196, 37, 3.13, 0.49, 0.91),
}


def pair(results, views, output):
    """Use the same projection and camera-center sampling as the light overview."""
    image = Image.new("RGB", (WIDTH * len(views), 700), DARK.background)
    for i, (scene, framing) in enumerate(views.items()):
        model = load_model(results / scene)
        tile = panel(model, framing, image.height, show_cameras=True, palette=DARK)
        image.paste(tile, (i * WIDTH, 0))
    image.save(output, quality=92, method=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory with <scene>/cloud.npz")
    parser.add_argument("output", type=Path, help="Directory for the two WebP figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pair(args.results, OVERVIEW, args.output / "paths.webp")
    pair(args.results, OUTDOOR, args.output / "paths-outdoor.webp")
