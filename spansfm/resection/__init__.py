"""Recover previously unregistered images, keeping all registered poses fixed."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2 as cv
import numpy as np

from .consensus import exhaustive
from .epipolar import refine
from .triangulate import fit, proposals


def solve_view(rows, xy, i, R, t, K, scale):
    stats = {"index": int(i), "accepted": False, "matches": len(rows)}
    if len(rows) < 16:
        return None, stats
    cand = proposals(rows, xy, i, R, t, K, scale, max_ratio=0.9)
    fit0 = fit(cand, K, iterations=512)
    if fit0 is None or fit0[2].sum() < 8:
        stats["initial_inliers"] = 0 if fit0 is None else int(fit0[2].sum())
        fit0 = exhaustive(cand, K)
    if fit0 is None:
        return None, stats
    r, b, m, err = fit0
    Q = cv.Rodrigues(r)[0]
    frac = np.ptp(cand[1][m], axis=0) / (2 * K[:2, 2] + 1)
    stats.update(
        inliers=int(m.sum()), span=frac.tolist(), median_px=float(np.median(err[m]))
    )
    if m.sum() < 8 or frac.min() < 0.1 or frac.max() < 0.2:
        return None, stats
    Q, b, diag = refine(rows, xy, i, R, t, K, scale, Q, b.reshape(3))
    stats.update(diag)
    if not (np.isfinite(Q).all() and np.isfinite(b).all()):
        return None, stats
    if diag["ids"] < 8 or diag["sources"] < 4 or diag["inliers2"] < 30:
        return None, stats
    stats["accepted"] = True
    return (Q, b), stats


def apply(model, K, records, host, stats):
    """Use the original descriptor bank to register any missing cameras.

    The existing poses and points are never refitted. Unknown views are
    estimated independently, so an uncertain registration cannot propagate.
    """
    from ..matcher import matcher_for_thread

    start = perf_counter()
    R, t = model["R"], model["t"]
    valid = np.isfinite(t).all(1)
    targets = np.flatnonzero(~valid)
    refs = np.flatnonzero(valid)
    if not len(targets) or len(refs) < 4:
        return model
    n, h, w, _ = host.shape
    # Native positions are on the 640-pixel grid, irrespective of the detection scale.
    scale = np.array([w / 640, h / round(640 * h / w)])
    matcher = matcher_for_thread()
    xy = np.empty((n, 1024, 2), np.float64)
    for a, (_, u, _) in zip(xy, records):
        a[: len(u)] = u
    xy = xy.reshape(-1, 2)
    if matcher.n != n or matcher.cap != 1024:
        features = np.empty((n, 1024, 128), np.uint8)
        counts = np.asarray([len(r[2]) for r in records], np.int32)
        for a, (_, _, d) in zip(features, records):
            a[: len(d)] = d
        matcher.upload(features, counts)
    out = dict(model, R=R.copy(), t=t.copy())
    reports = []
    for j in range(0, len(targets), 4):
        part = targets[j : j + 4]
        pairs = np.stack(
            (np.repeat(part, len(refs)), np.tile(refs, len(part))), axis=1
        ).astype(np.int32)
        mark = perf_counter()
        edges, counts = matcher.match(pairs, 0.90)
        stats["rescue_match_s"] = (
            stats.get("rescue_match_s", 0.0) + perf_counter() - mark
        )

        def run(k, edges=edges, counts=counts, part=part):
            block = slice(k * len(refs), (k + 1) * len(refs))
            e = edges[block]
            c = counts[block]
            rows = e[np.arange(1024)[None, :] < c[:, None]]
            return solve_view(rows, xy, part[k], R, t, K, scale)

        with ThreadPoolExecutor(max_workers=len(part)) as pool:
            for i, (pose, row) in zip(part, pool.map(run, range(len(part)))):
                reports.append(row)
                if pose is not None:
                    out["R"][i], out["t"][i] = pose
    stats["resect"] = reports
    stats["resect_s"] = perf_counter() - start
    return out
