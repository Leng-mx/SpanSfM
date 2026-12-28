import ctypes as ct
from time import perf_counter

import numpy as np

from ._native import load

Int, P = ct.c_int, ct.c_void_p
native = load("graph")
native.init.restype = P
native.init.argtypes = [Int, Int, Int, P, P, P, P, P, P, ct.c_double, P]
native.push.argtypes = [P, Int, P, P]
native.release.argtypes = [P]
native.resect.argtypes = [Int] + [P] * 5
native.resect.restype = Int
native.reset.argtypes = [P]
native.reset.restype = native.push.restype = native.release.restype = None

lib = load("sparse")
lib.pack.argtypes = [Int] * 3 + [P] * 9 + [ct.c_double] + [P] * 5
lib.pack.restype = None
lib.anchor_jobs.argtypes = [Int] * 3 + [P] * 8
lib.anchor_jobs.restype = None


def _ptr(*arrays):
    return [None if a is None else a.ctypes.data for a in arrays]


def _pack(R, t, X, c, p, uv, K, gate, remap=None, quality=None):
    assert (
        R.flags.c_contiguous
        and t.flags.c_contiguous
        and X.flags.c_contiguous
        and K.flags.c_contiguous
    )
    c, p = [np.ascontiguousarray(a, np.int32) for a in (c, p)]
    uv = np.ascontiguousarray(uv, np.float64)
    ids = np.empty(len(X), np.int32)
    ci = np.empty_like(c)
    pi = np.empty_like(p)
    v = np.empty_like(uv)
    counts = np.empty(2, np.int32)
    lib.pack(
        len(R),
        len(X),
        len(c),
        *_ptr(R, t, K, X, c, p, uv, remap, quality),
        gate * gate,
        *_ptr(ids, ci, pi, v, counts),
    )
    m, obs_count = counts
    ids = ids[:m]
    return ids, X[ids], ci[:obs_count], pi[:obs_count], v[:obs_count]


tracks = load("burst")
tracks.burst_tracks.argtypes = [P, P, Int, Int, Int, Int, P, P]
tracks.burst_tracks.restype = Int
tracks.build_rows.argtypes = [Int, Int, P, P, P, P]
tracks.build_rows.restype = None
tracks.replay.argtypes = [P, P, Int, P, P, P]
tracks.replay.restype = None
_push = ct.cast(native.push, P)


def _tracks(images, cfg, stats, records=None):
    start = perf_counter()
    n, cap = len(images), cfg.limit
    if len(records) != n:
        raise ValueError("Expected one set of keypoints per image")
    f = np.empty((n, cap, 128), np.uint8)
    xy = np.empty((n, cap, 2))
    sizes = np.empty(n, np.int32)
    for i, (_, uv, desc) in enumerate(records):
        sizes[i] = len(uv)
        f[i, : len(uv)] = desc
        xy[i, : len(uv)] = uv
    coords = xy.reshape(-1, 2)
    stats["features"] = perf_counter() - start
    start = perf_counter()
    matcher = cfg.cuda_matcher
    matcher.upload(f, sizes)
    score = matcher.shortlist(cfg.sample)
    indices = np.arange(n)
    dist = abs(indices[:, None] - indices)
    local = np.isin(dist, (1, 2, 3, 5))
    score[dist <= 5] = 0
    count = min(cfg.remote, n)
    best = np.argpartition(-score, count - 1, axis=1)[:, :count]
    mask = np.zeros_like(local)
    mask[indices[:, None], best] = True
    mask = local | ((mask | mask.T) & (score >= 4))
    links = np.transpose(np.nonzero(np.triu(mask, 1))).astype(np.int32, order="C")
    edges, lengths = matcher.match(links, 0.93)
    native.support.argtypes = [P, P, Int, Int, P, Int, ct.c_double]
    native.support.restype = None
    native.support(
        edges.ctypes.data,
        lengths.ctypes.data,
        cap,
        len(links),
        coords.ctypes.data,
        cfg.threads,
        cfg.ratio,
    )
    labels = np.empty(n * cap, np.int32)
    length = ct.c_int()
    m = tracks.burst_tracks(
        *_ptr(edges, lengths),
        len(links),
        n,
        cap,
        3,
        labels.ctypes.data,
        ct.byref(length),
    )
    if not m:
        raise ValueError("No consistent tracks")
    matches = edges.reshape(-1, 3)[: length.value]
    flat = np.flatnonzero(labels >= 0)
    cfg.aux = matches, labels
    cfg.bank = f, coords, sizes, flat, score
    stats.update(matching=perf_counter() - start, pairs=len(links), tracks=m)
    return flat // cap, labels[flat], coords[flat], m


def triangulate(R, t, K, c, p, u, m):

    native.rayfit.argtypes = [Int, Int] + [P] * 8
    native.rayfit.restype = None
    x = np.zeros((m, 3))
    w = np.zeros(m)
    arrays = [np.ascontiguousarray(v, np.int32) for v in (c, p)] + [
        np.ascontiguousarray(v, np.float64) for v in (u, K, R, t, x, w)
    ]
    native.rayfit(m, len(c), *(a.ctypes.data for a in arrays))
    return x, w


def residuals(R, t, X, c, p, uv, K):
    q = np.einsum("ijk,ik->ij", R[c], X[p]) + t[c]
    d = q[:, :2] / np.maximum(q[:, 2:], 1e-12) * np.diag(K)[:2] + K[:2, 2] - uv
    return np.where(q[:, 2] > 0, np.einsum("ij,ij->i", d, d), np.inf)


def prune(X, c, p, uv, ok):
    keep = np.bincount(p[ok], minlength=len(X)) >= 3
    filt = ok & keep[p]
    return (
        np.flatnonzero(keep),
        X[keep],
        c[filt],
        np.cumsum(keep, dtype=np.int32)[p[filt]] - 1,
        uv[filt],
    )
