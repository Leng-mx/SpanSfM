"""Calibrated photographs to camera poses, feature tracks and a fused cloud."""

import json
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from . import completion, fusion, images, optical, registration, resection, sweep
from .config import feature_scale
from .matcher import matcher_for_thread
from .tracks import _tracks


def reconstruct(folder):
    """Return timing statistics and a model in world-to-camera convention.

    Run serially on the first visible GPU. The input contains input.json
    and an images directory. No reference poses or initial cloud are used.
    """
    d = Path(folder)
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.synchronize()
    start = clock()
    meta = json.loads((d / "input.json").read_text())
    st = {}
    files = meta["files"]
    if (
        len(files) < 7
        or len(files) > 4096
        or any(
            Path(name).name != name or name in ("", ".", "..") or "\0" in name
            for name in files
        )
    ):
        raise ValueError("Expected 7 to 4096 image filenames without directories")
    if not all(
        isinstance(meta[key], int) and 24 <= meta[key] <= 16384
        for key in ("width", "height")
    ):
        raise ValueError("Invalid sensor dimensions")
    recipe = feature_scale(d, meta, st)
    names, K, host, records, geom = images.read_pyramid(
        d, meta, 38, stats=st, width=recipe["width"]
    )
    torch.cuda.synchronize()
    extracted = clock()
    n, h, w, _ = host.shape
    cfg = SimpleNamespace(
        device="cuda",
        cuda_matcher=matcher_for_thread(),
        width=recipe["width"],
        limit=1024,
        w=640,
        h=round(640 * h / w),
        threads=24,
        seed_workers=8,
        remote=recipe["remote"],
        ratio=recipe["ratio"],
        sample=112,
        piters=9,
        recheck=21,
        iters=11,
    )
    scale = np.array([cfg.w / w, cfg.h / h])
    intr = K.copy()
    intr[:2] *= scale[:, None]
    intr[:2, 2] += 0.5 * (scale - 1)
    c, p, v, count = _tracks(host, cfg, st, records)
    torch.cuda.synchronize()
    matched = clock()
    model = registration.solve(n, count, c, p, v, intr, cfg, st)
    model["uv"] = (model["uv"] + 0.5) / scale - 0.5
    R, t, X, c, p, uv = optical.run(
        host.numpy(), K, cfg, st, model, 1, (geom[0], torch.cuda.current_stream())
    )
    m = dict(R=R, t=t, X=X, ci=c, pi=p, uv=uv)
    bank = dict(
        matches=cfg.aux[0], labels=cfg.aux[1], xy=cfg.bank[1], sizes=cfg.bank[2]
    )
    st.update(points=len(X), obs=len(c))
    torch.cuda.synchronize()
    mapped = clock()
    # An anchor, three sweep views and three further votes require seven
    # registered cameras. Preserve the sparse component on low-overlap sets.
    if np.isfinite(t).all(1).sum() < 7:
        refined = mapped
        m = resection.apply(m, K, records, host, st)
        base = len(m["X"])
        rgb = completion.color(m, host)
        y = np.empty((0, 8), np.float32)
        gridrgb = np.empty((0, 3), np.uint8)
        anchor = np.empty((0, 2), np.int32)
        st["sparse_only"] = "Fewer than seven cameras before depth estimation"
    else:
        m, args, ids = sweep.update(m, K, geom, recipe, st)
        torch.cuda.synchronize()
        refined = clock()
        o, back, _ = fusion.estimate(*args, k=24, tol=0.030, threshold=0.50)
        m = resection.apply(m, K, records, host, st)
        # Keep well-constrained distant tracks even beyond the camera path.
        keep, valid, variance = completion.support(m, K)
        keep &= variance < (0.10 * args[6]) ** 2
        m = completion._compact(m, keep, valid, st)
        base = len(m["X"])
        m = completion.apply(m, K, stats=st, maxrange=3.0, **bank)
        rgb = completion.color(m, host)
        y = fusion.sample(
            args[0],
            o,
            back,
            args[2],
            args[3],
            args[6],
            cell=0.014,
            threshold=2.3,
            penalty=0.50,
            angular=0.75,
        )
        gridrgb, anchor = appearance(y, ids, host, args[0])

        st.update(grid_shape=list(args[0].shape[1:3]))
    X = np.vstack([m["X"], y[:, :3]])
    st.update(base=base, sparse=len(m["X"]), fused=len(y))
    result = dict(
        files=names,
        K=K,
        R=m["R"],
        t=m["t"],
        X=X,
        rgb=np.vstack([rgb, gridrgb]),
        ci=m["ci"],
        pi=m["pi"],
        uv=m["uv"],
        initial_count=base,
        sparse_count=len(m["X"]),
        depth_anchor=anchor,
        depth_votes=y[:, 4:].copy(),
    )
    torch.cuda.synchronize()
    end = clock()

    extra = st.get("rescue_match_s", 0.0)
    return dict(
        n=n,
        registered=int(np.isfinite(m["t"]).all(1).sum()),
        points=len(X),
        device=torch.cuda.get_device_name(),
        extraction_s=extracted - start,
        matching_s=matched - extracted + extra,
        solver_s=end - matched - extra,
        map_s=mapped - matched,
        refine_s=refined - mapped,
        cloud_s=end - refined,
        total_s=end - start,
        details=st,
        feature_width=recipe["width"],
    ), result


def appearance(y, ids, host, grid):
    n, gy, gx, _ = grid.shape
    j = y[:, 3].view(np.int32)
    i = ids[j // (gx * gy)].astype(np.int32)
    x = ((j % gx + 0.5) * host.shape[2] / gx).astype(np.int32)
    v = ((j // gx % gy + 0.5) * host.shape[1] / gy).astype(np.int32)
    return host.numpy()[i, v, x, ::-1], np.stack([i, j % (gx * gy)], axis=1)
