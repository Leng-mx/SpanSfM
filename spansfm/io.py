"""Serialize colored world-space points and world-to-camera extrinsics."""

import json
from pathlib import Path

import numpy as np


def save(folder, stats, model):
    """Create a new result folder. Keep original point ordering in both formats."""
    folder = Path(folder)
    xyz, rgb = model["X"], model["rgb"]
    if not np.isfinite(xyz).all() or xyz.shape != rgb.shape:
        raise ValueError("Invalid output cloud")
    if int(model["sparse_count"]) + len(model["depth_votes"]) != len(xyz):
        raise ValueError("Point provenance is inconsistent")
    folder.mkdir(exist_ok=False, parents=True)
    np.savez(folder / "cloud.npz", **model)
    (folder / "stats.json").write_text(
        json.dumps(stats, indent=2, default=lambda x: x.tolist(), allow_nan=False)
        + "\n"
    )
    vertices = np.empty(len(xyz), dtype=[("position", "<f4", 3), ("color", "u1", 3)])
    vertices["position"] = xyz
    vertices["color"] = rgb
    with (folder / "cloud.ply").open("wb") as stream:
        stream.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"comment sparse_prefix_count {model['sparse_count']}\nelement vertex {len(xyz)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        vertices.tofile(stream)
