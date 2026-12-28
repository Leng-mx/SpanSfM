import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter

import cv2 as cv
import numpy as np

from ._native import load
from .adjust import refine
from .tracks import _pack, _ptr, _push, native, prune, tracks

_lib = load("expand")
_lib.hypotheses.argtypes = [ct.c_int] + [ct.c_void_p] * 5
_lib.hypotheses.restype = ct.c_int


_lib.warm.argtypes = (
    [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 7 + [ct.c_int] * 2 + [ct.c_void_p] * 4
)
_lib.warm.restype = ct.c_int
_resect = ct.cast(native.resect, ct.c_void_p)
_pool = ThreadPoolExecutor(8)
_seed_lock = Lock()


def _seed(visible, obs, K, counts, seed_workers=1):
    # Search for a well-supported starting baseline, allowing skipped frames.
    n = len(visible)
    lookup = visible >= 0
    a, b = np.triu_indices(n, 1)
    order = np.argsort(-(counts[a, b] * np.minimum(1, (b - a) / 3) ** 0.45))

    def candidate(pair_id):
        i, j = a[pair_id], b[pair_id]
        common = lookup[i] & lookup[j]
        if common.sum() < 12:
            return None
        u, v = obs[visible[i, common]], obs[visible[j, common]]
        E, mask = cv.findEssentialMat(
            u, v, K, method=cv.USAC_MAGSAC, prob=0.999, threshold=1.35, maxIters=900
        )
        if E is None or E.shape != (3, 3):
            return None
        k, A, t, ok, Q = cv.recoverPose(E, u, v, K, distanceThresh=250.0, mask=mask)
        if k < 12:
            return None
        depth = Q[2, ok[:, 0] != 0] / Q[3, ok[:, 0] != 0]
        score = k * min(1.0, 12 / np.median(depth))
        return score, len(u), i, j, A, t.ravel()

    def select(results):
        best = None
        for result in results:
            if result is None:
                continue
            score, support, i, j, A, t = result
            if best is None or best[0] < score:
                best = (score, i, j, A, t)
            if score >= 0.75 * support:
                break
        return best

    # Reuse thread capacity only. Each score is recomputed from this batch.
    with _seed_lock:
        results = list(_pool.map(candidate, order[:8]))
    best = select(results)
    if best is None:
        raise ValueError("No seed with sufficient parallax")
    return best[1:]


def _pose_sample(pts, pixels, K):
    """Select a sample natively. Verify with AP3P, then refit to the consensus set."""
    choices = np.empty((48, 4), np.int32)
    votes = np.empty(48, np.int32)
    have = _lib.hypotheses(len(pts), *_ptr(pts, pixels, K, choices, votes))
    if have:
        k = votes.argmax()
        if votes[k] >= 5:
            idx = choices[k]
            x = pts.astype(np.float32)
            y = pixels.astype(np.float32)
            ok, r, t = cv.solvePnP(x[idx], y[idx], K, None, flags=cv.SOLVEPNP_AP3P)
            if ok:
                v = cv.projectPoints(x, r, t, K, None)[0][:, 0] - y
                sel = np.flatnonzero(np.einsum("ij,ij->i", v, v) <= 16.0)
                if len(sel) == votes[k]:
                    if len(sel) < max(7, 0.18 * len(pts)):
                        return False, None, None, None
                    ok, r, t = cv.solvePnP(
                        x[sel].astype(float),
                        y[sel].astype(float),
                        K,
                        None,
                        flags=cv.SOLVEPNP_EPNP,
                    )
                    if ok:
                        return ok, r, t, sel
    return cv.solvePnPRansac(
        pts,
        pixels,
        K,
        None,
        iterationsCount=48,
        reprojectionError=4.0,
        confidence=0.995,
        flags=cv.SOLVEPNP_AP3P,
    )


def _view(i, ids, co, reg, K, work):
    inputs, outputs, A, b, points, img = work
    cov = co[i] * reg
    j, k = np.argsort(-cov)[:2]
    if _lib.warm(
        _resect,
        len(ids),
        ids.ctypes.data,
        inputs[0] + i * inputs[1],
        *inputs[2:],
        j if cov[j] else -1,
        k if cov[k] else -1,
        *outputs,
    ):
        return A, b
    pts = points[: len(ids)]
    pixels = img[: len(ids)]
    good, r, b, inl = _pose_sample(pts, pixels, K)
    if not good or len(inl) < max(7, len(ids) * 0.18):
        return None
    sel = inl.ravel()
    r, b = cv.solvePnPRefineLM(
        pts[sel], pixels[sel], K, None, r, b, criteria=(3, 3, 1e-6)
    )
    A = cv.Rodrigues(r)[0]
    if np.median(pts[sel] @ A[2] + b[2, 0]) > 0:
        return A, b.ravel()


def complete(opts, stats, R, t, X, ci, pi, uv, K, track_ids, c, p):
    f, xy, sizes, flat, S = opts.bank
    n, cap = sizes.size, opts.limit
    support = np.bincount(ci, minlength=n)
    missing = np.flatnonzero(support < opts.recheck)
    if not len(missing) or len(missing) > 0.55 * n:
        return ci, pi, uv
    # Index only verified observations of the optimized three-view map.
    lookup = np.full((n, p.max() + 1), -1, np.int32)
    lookup[c, p] = flat
    db = np.full(n * cap, -1, np.int32)
    db[lookup[ci, track_ids[pi]]] = pi
    top = min(40, n - 1)
    scores = S[missing].copy()
    near = np.abs(missing[:, None] - np.arange(n)[None, :])
    scores[near <= 5] += 100
    scores[:, support < max(12, opts.recheck // 2)] = -1
    scores[near == 0] = -1
    order = np.argsort(-scores, axis=1, kind="stable")[:, :top]
    links = np.column_stack((np.repeat(missing, top), order.ravel())).astype(np.int32)
    edges, counts = opts.cuda_matcher.match(links, 0.956)

    def estimate(j):
        i = missing[j]
        e = np.concatenate(
            [
                edges[pair_id, : counts[pair_id]]
                for pair_id in range(j * top, (j + 1) * top)
                if links[pair_id, 1] != i
            ]
        )
        a = e[:, 0].astype(int)
        b = db[e[:, 1].astype(int)]
        ok = b >= 0
        if ok.sum() < 8:
            return None
        # Strong matches to the same landmark in several distinct images vote
        # together. Enforce one keypoint and one landmark per image.
        keys, inv, mult = np.unique(
            a[ok] * len(X) + b[ok], return_inverse=True, return_counts=True
        )
        best = np.ones(len(keys))
        np.minimum.at(best, inv, e[ok, 2])
        priority = best - 0.08 * np.minimum(4, mult - 1)
        sel = keys[np.argsort(priority)]
        loc, pt = np.divmod(sel, len(X))
        keep = np.intersect1d(
            np.unique(loc, return_index=True)[1], np.unique(pt, return_index=True)[1]
        )
        if len(keep) < 7:
            return None
        vv = xy[loc[keep]]
        ids = pt[keep]
        xyz = X[ids]

        def test(A, b):
            q = xyz @ A.T + b
            d = q[:, :2] / np.maximum(q[:, 2:], 1e-10) * np.diag(K)[:2] + K[:2, 2] - vv
            e2 = np.sum(d * d, axis=1)
            return np.flatnonzero((q[:, 2] > 0) & (e2 < 2.75**2))

        best = None
        if np.isfinite(t[i, 0]):
            keep = test(R[i], t[i])
            if len(keep) > max(7, support[i]):
                best = R[i], t[i], keep
        for size in [25, 75]:
            stop = min(size, len(xyz))
            ok, r, b, inl = cv.solvePnPRansac(
                xyz[:stop],
                vv[:stop],
                K,
                None,
                iterationsCount=180,
                reprojectionError=4.0,
                confidence=0.995,
                flags=cv.SOLVEPNP_AP3P,
            )
            if ok and len(inl) >= 6:
                A = cv.Rodrigues(r)[0]
                keep = test(A, b.ravel())
                if len(keep) >= 6:
                    r, b = cv.solvePnPRefineLM(
                        xyz[keep], vv[keep], K, None, r, b, criteria=(3, 8, 1e-6)
                    )
                    A = cv.Rodrigues(r)[0]
                    keep = test(A, b.ravel())
                    if len(keep) >= max(7, support[i]) and (
                        best is None or len(keep) > len(best[2])
                    ):
                        best = A, b.ravel(), keep
            if size >= len(xyz) or (best is not None and len(best[2]) >= 25):
                break
        if best is None:
            return None
        A, b, keep = best
        return i, A, b, ids[keep], vv[keep]

    with ThreadPoolExecutor(min(12, opts.threads)) as pool:
        new = [d for d in pool.map(estimate, range(len(missing))) if d is not None]
    if not new:
        return ci, pi, uv
    fixed = np.zeros(n, bool)
    for i, A, b, ids, vv in new:
        fixed[i] = True
        R[i], t[i] = A, b
    keep = ~fixed[ci]
    stats["recovered"] = int(np.sum(fixed & (support == 0)))
    stats["rechecked"] = len(new)
    return (
        np.concatenate([ci[keep]] + [np.full(len(q[3]), q[0]) for q in new]),
        np.concatenate([pi[keep]] + [q[3] for q in new]),
        np.concatenate([uv[keep]] + [q[4] for q in new]),
    )


gate = load("gate").observable
gate.argtypes = [ct.c_int] + [ct.c_void_p] * 5 + [ct.c_double]
gate.restype = ct.c_int


def supported(result, work, n, K, width):
    R, t = result
    return gate(n, *_ptr(R, t, K, work[-2], work[-1]), width)


def fit(R, t, X, c, q, uv, K, iters):
    # Eliminate the entire track, including observations that bridge weak cuts.
    return refine(R, t, X, c, q, uv, K, iters, 0.7)


def solve(n, m, c, p, uv, K, cfg, stats):
    start = perf_counter()
    c, p = [np.ascontiguousarray(a, np.int32) for a in (c, p)]
    index = np.full((n, m), -1, np.int32)
    index[c, p] = np.arange(len(c))
    # Sparse camera -> track rows in original sorted id order.
    head = np.empty(n + 1, np.int32)
    visible = np.empty(len(p), np.int64)
    tracks.build_rows(n, len(c), *_ptr(c, p, head, visible))
    rays = np.column_stack(((uv - K[:2, 2]) / np.diag(K)[:2], np.ones(len(c))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    R = np.full((n, 3, 3), np.nan)
    t = np.full((n, 3), np.nan)
    X = np.zeros((m, 3))
    info = np.zeros(m)
    reg = np.zeros(n, bool)
    counts = np.zeros(n)
    co = np.zeros((n, n), np.int32)
    remap = np.full(n, -1, np.int32)
    f = native.init(
        n, m, len(c), *_ptr(c, p, rays, X, info, counts), K[0, 0], co.ctypes.data
    )

    uv = np.ascontiguousarray(uv, np.float64)
    inputs = (index.ctypes.data, index.strides[0], *_ptr(X, uv, K, R, t))
    arrays = (np.empty((3, 3)), np.empty(3), np.empty((100, 3)), np.empty((100, 2)))
    work = (inputs, _ptr(*arrays), *arrays)
    rp, tp = inputs[-2:]

    def push(i):
        native.push(f, int(i), rp + 72 * int(i), tp + 24 * int(i))

    def compact(gate):
        ids = np.flatnonzero(reg)
        remap[ids] = np.arange(len(ids))
        return ids, _pack(R, t, X, c, p, uv, K, gate, remap, info)

    try:
        a, b, rot, pos = _seed(index, uv, K, co, cfg.seed_workers)
        co += co.T.copy()
        stats.update(seed=(int(a), int(b)), pivots=[], pivot_s=0.0)
        order = [a, b]
        R[a] = np.eye(3)
        t[a] = 0
        R[b], t[b] = rot, pos
        reg[order] = True
        push(a)
        push(b)
        prev = 0
        skip = np.zeros(n)
        strict = True
        stats["deferred"] = 0
        while len(order) < n:
            i = np.argmax(np.where(reg | (counts < skip), -1.0, counts))
            if reg[i] or counts[i] < skip[i] or counts[i] < 3:
                if strict:
                    strict = False
                    skip.fill(0)
                    continue
                break
            if len(order) - prev > max(35, n // 5) and len(order) < n * 0.90:
                prev = len(order)
                moment = perf_counter()
                cams, (used, xx, cc, pp, vv) = compact(7.0)
                if len(used) >= 50:
                    R[cams], t[cams], xx = fit(
                        R[cams], t[cams], xx, cc, pp, vv, K, cfg.piters
                    )
                    native.reset(f)
                    X.fill(0)
                    info.fill(0)
                    counts.fill(0)
                    prior = np.asarray(order, np.int32)
                    tracks.replay(_push, f, len(order), *_ptr(prior, R, t))
                    X[used] = xx
                    stats["pivots"].append(prev)
                skip.fill(0)
                stats["pivot_s"] += perf_counter() - moment
                continue
            skip[i] = max(counts[i] * 1.3, counts[i] + 1.5)
            ids = visible[head[i] : head[i + 1]]
            ids = ids[info[ids] > 0]
            if len(ids) < 8:
                continue
            if len(ids) > 100:
                ids = ids[np.argpartition(-info[ids], 99)[:100]]
            result = _view(int(i), ids, co, reg, K, work)
            if result is not None:
                if strict and not supported(result, work, len(ids), K, cfg.w):
                    stats["deferred"] += 1
                    continue
                R[i], t[i] = result
                order.append(i)
                reg[i] = True
                push(i)
        stats["grow"] = perf_counter() - start
        start = perf_counter()
        cams, (used, xx, cc, pp, vv) = compact(10.0)
    finally:
        native.release(f)
    if len(xx) < 10:
        raise ValueError("Insufficient tracks for bundle adjustment")
    A, z, xx = fit(R[cams], t[cams], xx, cc, pp, vv, K, cfg.iters)
    sel, X, cc, pp, vv = _pack(A, z, xx, cc, pp, vv, K, 2.75)
    R[cams] = A
    t[cams] = z
    cc = cams[cc]
    stats["ba"] = perf_counter() - start
    start = perf_counter()
    if cfg.recheck:
        cc, pp, vv = complete(cfg, stats, R, t, X, cc, pp, vv, K, used[sel], c, p)
    support = np.bincount(cc, minlength=n)
    unstable = np.zeros(n, bool)
    for i in np.flatnonzero((support >= 10) & (support < 32)):
        x = X[pp[cc == i]]
        singular = np.linalg.svd(x - x.mean(0), compute_uv=False)
        unstable[i] = singular[-1] < 0.06 * singular[1]
    if unstable.any():
        _, X, cc, pp, vv = prune(X, cc, pp, vv, ~unstable[cc])
    while True:
        bad = (np.bincount(cc, minlength=n) < 10) & np.isfinite(t[:, 0])
        if not bad.any():
            break
        R[bad] = t[bad] = np.nan
        _, X, cc, pp, vv = prune(X, cc, pp, vv, ~bad[cc])
    stats["repair"] = perf_counter() - start
    return dict(R=R, t=t, X=X, ci=cc, pi=pp, uv=vv)
