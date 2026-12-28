import ctypes as ct
from time import perf_counter as clock

import numpy as np
from scipy.spatial.distance import cdist

from ._native import load
from .adjust import ba
from .tracks import _pack, _ptr, lib, residuals, triangulate

liblk = load("front_lk")
liblk.upload.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
liblk.upload.restype = ct.c_char_p
liblk.upload_rgb.argtypes = liblk.upload.argtypes
liblk.upload_rgb.restype = ct.c_char_p
liblk.align_patch.argtypes = [
    ct.c_void_p,
    ct.c_int,
    ct.c_float,
    ct.c_float,
    ct.c_int,
    ct.c_void_p,
]
liblk.align_patch.restype = ct.c_char_p


def upload_rgb(rgb, shape):
    import torch

    n, h, w, _ = shape
    if (
        tuple(rgb.shape) != (n, 3, h, w)
        or rgb.dtype != torch.uint8
        or not rgb.is_cuda
        or rgb.device.index != 0
        or not rgb.is_contiguous()
    ):
        raise ValueError("Expected a contiguous CUDA:0 RGB uint8 [N,3,H,W] batch")
    error = liblk.upload_rgb(rgb.data_ptr(), n, w, h)
    if error:
        raise RuntimeError(error)


liblk.extend.argtypes = (
    [ct.c_int] * 3
    + [ct.c_void_p] * 7
    + [ct.c_int, ct.c_void_p, ct.c_int, ct.c_float, ct.c_float, ct.c_int]
    + [ct.c_void_p] * 4
)
liblk.extend.restype = ct.c_char_p


def twoview(model, K, hcfg, im, ratio=0.89, deg=2, gate=1.7):
    """Seed unmatched features with strict two-view parallax and residual tests."""
    R, t, X, c, p, uv = [model[k] for k in ["R", "t", "X", "ci", "pi", "uv"]]
    matches, lab = hcfg.aux
    a, b = matches[:, :2].T.astype(int)
    keep = (lab[a] < 0) & (lab[b] < 0) & (matches[:, 2] < ratio)
    a, b = a[keep], b[keep]
    dist = matches[keep, 2]
    best = np.ones(len(lab))
    np.minimum.at(best, a, dist)
    np.minimum.at(best, b, dist)
    valid = (dist <= best[a]) & (dist <= best[b])
    valid &= np.isfinite(t[a // hcfg.limit, 0]) & np.isfinite(t[b // hcfg.limit, 0])
    if not valid.any():
        return model
    ids = np.stack([a[valid], b[valid]], axis=1).ravel()
    ii = ids // hcfg.limit
    jj = np.arange(len(ids)) // 2
    vv = (hcfg.bank[1][ids] + 0.5) * [im.shape[2] / hcfg.w, im.shape[1] / hcfg.h] - 0.5
    xx, w = triangulate(R, t, K, ii, jj, vv, len(jj) // 2)
    valid = (w > (1 - np.cos(np.deg2rad(deg)))) & (
        residuals(R, t, xx, ii, jj, vv, K).reshape(-1, 2).max(1) < gate**2
    )
    good = valid[jj]
    ext = dict(
        R=R,
        t=t,
        X=np.vstack([X, xx[valid]]),
        ci=np.r_[c, ii[good]],
        pi=np.r_[p, len(X) + np.arange(good.sum()) // 2],
        uv=np.vstack([uv, vv[good]]),
    )
    return ext


def add(m, K, allow=12, err=26, fb=0.75, extra=10, coarse=1):
    R, t, X, c, p, uv = [m[k] for k in ["R", "t", "X", "ci", "pi", "uv"]]
    centers = -np.einsum("nji,nj->ni", R, t)
    d = cdist(centers, centers)
    d += cdist(R[:, 2], R[:, 2]) * np.nanmedian(d) * 0.1
    np.fill_diagonal(d, np.inf)
    allow = min(allow, len(R) - 1)
    neighbors = np.ascontiguousarray(np.argsort(d, axis=1)[:, :allow], np.int32)
    cap = len(X) * extra
    count = np.zeros(1, np.int32)
    add_c = np.empty(cap, np.int32)
    add_p = np.empty(cap, np.int32)
    add_uv = np.empty((cap, 2))
    arrays = [
        np.ascontiguousarray(a, dtype)
        for a, dtype in zip(
            (R, t, K, X, c, p, uv), [float] * 4 + [np.int32] * 2 + [float]
        )
    ]
    error = liblk.extend(
        len(R),
        len(X),
        len(c),
        *(a.ctypes.data for a in arrays),
        allow,
        neighbors.ctypes.data,
        cap,
        err,
        fb,
        coarse,
        count.ctypes.data,
        add_c.ctypes.data,
        add_p.ctypes.data,
        add_uv.ctypes.data,
    )
    if error:
        raise RuntimeError(error)
    num = count[0]
    return dict(
        m,
        ci=np.r_[c, add_c[:num]],
        pi=np.r_[p, add_p[:num]],
        uv=np.vstack((uv, add_uv[:num])),
    )


def _anchor(m, K):
    R, t, X, c, p, uv = (m[key] for key in ("R", "t", "X", "ci", "pi", "uv"))
    c, p = [np.ascontiguousarray(a, np.int32) for a in (c, p)]
    jobs = np.empty((len(c), 6), np.float32)
    out = np.empty((len(c), 2), np.float32)
    lib.anchor_jobs(len(R), len(X), len(c), *_ptr(R, t, K, X, c, p, uv, jobs))
    e = liblk.align_patch(jobs.ctypes.data, len(c), 30.0, -1.0, 1, out.ctypes.data)
    if e:
        raise RuntimeError(e)
    ok = out[:, 0] >= 0
    v = uv.copy()
    v[ok] = out[ok]
    return dict(m, ci=c, pi=p, uv=v)


def filter_model(m, K, gate, st=None):
    ids, X, c, q, uv = _pack(
        *(m[k] for k in ("R", "t", "X", "ci", "pi", "uv")), K, gate
    )
    n = len(m["R"])
    count = np.bincount(c, minlength=n)
    missing = np.isfinite(m["t"][:, 0]) & (count == 0)
    if missing.any():
        if st is not None:
            st.setdefault("weak", []).append(np.flatnonzero(missing).tolist())
        # Carry the support of weak cameras into the filtered solve with independent point indices.
        src = m
        selected = np.zeros(len(src["X"]), bool)
        selected[src["pi"][missing[src["ci"]]]] = True
        keep = selected[src["pi"]]
        X = np.concatenate((X, src["X"][selected]))
        c = np.r_[c, src["ci"][keep]]
        q = np.r_[
            q, np.cumsum(selected, dtype=np.int32)[src["pi"][keep]] + len(ids) - 1
        ]
        uv = np.vstack([uv, src["uv"][keep]])
    return dict(m, X=X, ci=c, pi=q, uv=uv)


def run(images, K, cfg, stats, m, rounds, device_rgb):
    start = clock()
    rgb, stream = device_rgb
    stream.synchronize()
    upload_rgb(rgb, (len(rgb), rgb.shape[2], rgb.shape[3], 3))
    stats["lk_images"] = clock() - start
    z = _anchor(twoview(m, K, cfg, images), K)
    w = ba(z, K, iters=4, delta=0.5, warm=True)
    stats["lk_init"] = clock() - start
    for i in range(rounds):
        d = add(w, K, allow=16, err=24, fb=0.6, extra=18)
        w = ba(d, K, iters=4, delta=0.4, warm=True)

    w = ba(filter_model(w, K, 0.65, st=stats), K, iters=4, delta=0.4, warm=True)
    stats["lk_seconds"] = clock() - start
    return tuple(w[k] for k in ("R", "t", "X", "ci", "pi", "uv"))
