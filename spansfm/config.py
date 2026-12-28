"""Select a feature scale using only the number of image corners and native pixel budget."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np


def feature_scale(folder, meta, stats):
    names = meta["files"]
    probe = 448
    h = round(probe * meta["height"] / meta["width"])

    def count(i):
        image = cv.imread(str(folder / "images" / names[i]), cv.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot open {names[i]}")
        thumb = cv.resize(
            image.astype(np.float32), (probe, h), interpolation=cv.INTER_AREA
        )
        corners = cv.goodFeaturesToTrack(thumb, 2048, 0.02, 4)
        return len(corners) if corners is not None else 0

    ids = np.linspace(0, len(names) - 1, min(len(names), 13), dtype=int)
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        support = float(np.median(list(pool.map(count, ids))))
    # On sparsely textured inputs, keep more detail to find matches. If corners
    # saturate the detector, preserve detail and use extra nonlocal neighbors.
    policy = "weak" if support < 512 else ("rich" if support > 1024 else "normal")
    stats.update(corner_median=support, policy=policy)
    return PROFILES[policy]


PROFILES = {
    "normal": {
        "width": 448,
        "remote": 12,
        "ratio": 0.82,
        "local": True,
        "search": {"neighbors": 32, "angle": 0.24, "mode": 0, "prior": 0.1, "iters": 4},
        "corr": 0.84,
        "prior": 0.25,
        "trust": 0.4,
        "depth_power": 0.0,
        "tail": 0.5,
        "kernel": 0.18,
    },
    "weak": {
        "width": 640,
        "remote": 12,
        "ratio": 0.86,
        "local": True,
        "search": {
            "neighbors": 32,
            "angle": 0.24,
            "mode": 0,
            "prior": 0.035,
            "iters": 5,
        },
        "corr": 0.84,
        "prior": 0.25,
        "trust": 0.4,
        "depth_power": 0.0,
        "tail": 0.5,
        "kernel": 0.18,
    },
    "rich": {
        "width": 640,
        "remote": 16,
        "ratio": 0.86,
        "local": False,
        "search": {"neighbors": 16, "angle": 0.25, "mode": 2, "prior": 0.1, "iters": 4},
        "corr": 0.88,
        "prior": 0.25,
        "trust": 0.25,
        "depth_power": 0.25,
        "tail": 0.5,
        "kernel": 0.18,
    },
}
