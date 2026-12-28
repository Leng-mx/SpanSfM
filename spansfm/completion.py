"""Fixed-pose native SIFT completion. Call before final color extraction."""

import ctypes as ct
from time import perf_counter

import numpy as np

from ._native import load

_complete = load("sift").complete
_complete.restype = ct.c_int
_complete.argtypes = [ct.c_int] * 12 + [ct.c_double] * 4 + [ct.c_void_p] * 16


def apply(
    model,
    K,
    matches,
    xy,
    sizes,
    stats,
    *,
    labels,
    feature_width=640,
    threads=8,
    cell=4,
    angle=1.25,
    err=2.0,
    maxrange=3.0,
    ratio=0.87,
):
    """Recover unused multi-view tracks and mutually disjoint, unlabeled matches.

    Keypoints use the 640-pixel working grid with padded per-view indices.
    """
    start = perf_counter()
    R, t, X, ci, pi, uv = (model[k] for k in ("R", "t", "X", "ci", "pi", "uv"))
    n = len(R)
    w = int(round(2 * K[0, 2] + 1))
    h = int(round(2 * K[1, 2] + 1))
    fw = feature_width
    fh = round(fw * h / w)
    cap = len(xy) // n
    if (
        len(xy) != cap * n
        or xy.shape != (len(xy), 2)
        or sizes.shape != (n,)
        or labels.shape != (len(xy),)
        or matches.shape != (len(matches), 3)
        or R.shape != (n, 3, 3)
        or t.shape != (n, 3)
        or K.shape != (3, 3)
        or X.shape != (len(X), 3)
        or pi.shape != ci.shape
        or ci.ndim != 1
        or uv.shape != (len(ci), 2)
        or n * cap > 2**24
        or threads < 1
        or cell < 1
        or err <= 0
        or angle <= 0
        or not 0 < maxrange
    ):
        raise ValueError("Incompatible input dimensions or parameters")
    if not len(ci):
        return model
    nat = int(labels.max(initial=-1)) + 1
    if nat > len(xy):
        raise ValueError("Native track id out of bounds")
    C = -np.einsum("nji,nj->ni", R, t)
    vals = (R, C, K, X, ci, pi, uv, matches, labels, xy, sizes)
    d, i = np.float64, np.int32
    arrays = [
        np.require(a, dtype, requirements=["A", "C"])
        for a, dtype in zip(vals, (d, d, d, d, i, i, d, np.float32, i, d, i))
    ]
    nmax = len(xy)
    newX = np.empty((nmax // 2, 3))
    newci, newpi = np.empty((2, nmax), i)
    newuv = np.empty((nmax, 2))
    info = np.empty(3, i)
    rc = _complete(
        n,
        cap,
        len(X),
        len(ci),
        len(matches),
        nat,
        threads,
        w,
        h,
        fw,
        fh,
        cell,
        angle,
        err,
        maxrange,
        ratio,
        *(a.ctypes.data for a in (*arrays, newX, newci, newpi, newuv, info)),
    )
    if rc:
        raise RuntimeError(f"SIFT completion failed with code {rc}")
    added, count, labeled = map(int, info)
    out = dict(
        model,
        X=np.concatenate((X, newX[:added])),
        ci=np.concatenate((ci, newci[:count])),
        pi=np.concatenate((pi, newpi[:count])),
        uv=np.concatenate((uv, newuv[:count])),
    )
    if stats is not None:
        stats["sift_completion"] = dict(
            s=perf_counter() - start,
            added=added,
            observations=count,
            from_tracks=labeled,
            from_pairs=added - labeled,
        )
    return out


_acc = load("support").accumulate_support
_acc.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 12
_acc.restype = ct.c_int


def support(model, K):
    """Accumulate double-precision range, residual and ray statistics in one pass."""
    X, R, t, ci, pi, uv = (model[k] for k in ("X", "R", "t", "ci", "pi", "uv"))
    n, m, k = len(R), len(X), len(ci)
    if (
        R.shape != (n, 3, 3)
        or t.shape != (n, 3)
        or X.shape != (m, 3)
        or K.shape != (3, 3)
        or ci.shape != (k,)
        or pi.shape != (k,)
        or uv.shape != (k, 2)
    ):
        raise ValueError("Incompatible SfM arrays")
    if (
        max(n, m, k) >= 2**31
        or ci.dtype != np.int32
        or pi.dtype != np.int32
        or any(a.dtype != np.float64 for a in (X, R, t, K, uv))
    ):
        raise TypeError("Expected float64 model and int32 observations")
    C = -np.einsum("nji,nj->ni", R, t)
    args = [np.require(v, requirements=["C", "A"]) for v in (X, R, C, K, ci, pi, uv)]
    valid, keep = np.empty(k, bool), np.empty(m, bool)
    mean, spread, noise2 = np.empty((3, m), np.float64)
    rc = _acc(
        n, m, k, *(v.ctypes.data for v in (*args, valid, keep, mean, spread, noise2))
    )
    if rc == 1:
        raise IndexError("Invalid camera or point ID")
    if rc:
        raise MemoryError("Cannot allocate landmark accumulators")
    if keep.any():
        scale = np.median(mean[keep])
        keep &= 4 * mean**2 * noise2 <= scale**2 * spread
    variance = mean**2 * noise2 / np.maximum(spread, 1e-18)
    return keep, valid, variance


def _compact(model, keep, valid, stats):
    """Filter tracks and compact their point indices. Poses and accepted XYZs are unchanged."""
    index = model["pi"]
    observations = valid & keep[index]
    remap = np.cumsum(keep, dtype=index.dtype) - 1
    result = dict(model, X=model["X"][keep])
    result.update(
        ci=model["ci"][observations],
        pi=remap[index[observations]],
        uv=model["uv"][observations],
    )
    if stats is not None:
        stats["cloud"] = dict(
            before=len(keep),
            after=len(result["X"]),
            dropped=int((~keep).sum()),
            observations=len(result["pi"]),
        )
    return result


def color(m, host):
    # Each retained point has at least two measurements. Sample one of the supporting pixels.
    c, q = m["ci"], m["pi"]
    rows = np.empty(len(m["X"]), np.int32)
    rows[q] = np.arange(len(c), dtype=np.int32)
    h, w = host.shape[1:3]
    x, y = np.rint(m["uv"][rows]).astype(np.int32).T
    return host.numpy()[c[rows], y.clip(0, h - 1), x.clip(0, w - 1), ::-1].copy()
