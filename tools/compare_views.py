"""Compare colored Garden and Kitchen reconstructions. Requires the Lato font."""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import WIDTH, panel
from trajectories import DARK

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from geometry import align, centres

METHODS = ("COLMAP", "GLOMAP", "SpanSfM")
VIEWS = {
    "garden": (120, 23, 1.89, -0.01, 1.18),
    "kitchen": (224, 31, 2.16, 0.10, 1.15),
}
HEIGHT = 662


def panels(scene, span, baselines):
    """Fit a similarity on shared camera centers, keeping each cloud's own RGB."""
    with np.load(span / scene / "cloud.npz") as ref:
        files, target = ref["files"], centres(ref)
        rig = {"R": ref["R"], "t": ref["t"]}

        def project(xyz, rgb):
            model = dict(rig, X=xyz, rgb=rgb)
            return panel(model, VIEWS[scene], HEIGHT, palette=DARK)

        for method in METHODS[:-1]:
            with np.load(baselines / scene / method.lower() / "cloud.npz") as model:
                if not np.array_equal(files, model["files"]):
                    raise ValueError(f"Unexpected camera order for {scene} {method}")
                xyz = align(model["X"], centres(model), target)
                yield project(xyz, model["rgb"])
        yield project(ref["X"], ref["rgb"])


def render(span, baselines, output):
    header = 114
    size = (WIDTH * len(METHODS), header + HEIGHT * len(VIEWS))
    image = Image.new("RGB", size, DARK.background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("Lato-Bold.ttf", 56)
    for col, method in enumerate(METHODS):
        center = (col * WIDTH + WIDTH // 2, header // 2)
        draw.text(center, method, "#e8f3fa", font, anchor="mm")
    for row, scene in enumerate(VIEWS):
        for col, tile in enumerate(panels(scene, span, baselines)):
            image.paste(tile, (col * WIDTH, header + row * HEIGHT))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=92, method=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("span", type=Path, help="Root with <scene>/cloud.npz")
    parser.add_argument(
        "baselines", type=Path, help="Root with <scene>/<method>/cloud.npz"
    )
    parser.add_argument("output", type=Path, help="Output WebP path")
    args = parser.parse_args()
    render(args.span, args.baselines, args.output)
