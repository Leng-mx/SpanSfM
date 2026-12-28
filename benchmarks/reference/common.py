"""Shared read-only checks for the fixed-intrinsic benchmark."""

import json
import sqlite3
from pathlib import Path

import numpy as np


def metadata(folder):
    data = json.loads((folder / "input.json").read_bytes())
    files = data["files"]
    K = np.asarray(data["K"], dtype=float)
    if (
        len(set(files)) != len(files)
        or len(files) < 3
        or any(Path(f).name != f for f in files)
    ):
        raise ValueError("Expected distinct image basenames, at least three")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Expected a calibrated 3x3 intrinsic matrix")
    if np.any(K[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]] != [0, 0, 0, 0, 1]):
        raise ValueError("Use an undistorted PINHOLE matrix with zero skew")
    # The manifest uses zero-based pixel centers, COLMAP locates the first center at (.5,.5).
    params = np.array([K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5])
    return files, K, int(data["width"]), int(data["height"]), params


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def validate(conn, files, width, height, params):
    cameras = list(
        conn.execute(
            "SELECT camera_id,model,width,height,params,prior_focal_length FROM cameras"
        )
    )
    if len(cameras) != 1:
        raise ValueError(f"Expected one camera, got {len(cameras)}")
    cid, model, w, h, data, prior = cameras[0]
    if (model, w, h, prior) != (1, width, height, 1):
        raise ValueError(
            f"Expected fixed PINHOLE {width}x{height}, got {model=} {w=} {h=} {prior=}"
        )
    np.testing.assert_allclose(
        np.frombuffer(data, dtype=np.float64), params, atol=1.0e-8, rtol=0
    )
    images = sorted(conn.execute("SELECT name,camera_id FROM images"))
    if images != sorted((name, cid) for name in files):
        raise ValueError("Database images or camera IDs do not match manifest")
    if conn.execute("SELECT COUNT(*) FROM pose_priors").fetchone()[0]:
        raise ValueError("Pose priors are forbidden in this benchmark")
    if conn.execute("SELECT COUNT(*) FROM rig_sensors").fetchone()[0]:
        raise ValueError("Expected a single camera, with no rig extrinsics")
    return cid


def write_json(path, info):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, default=str, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
