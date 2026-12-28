import cv2 as cv
import numpy as np


def proposals(rows, xy, i, R, t, K, scale, limit=16, max_ratio=0.9):
    """Triangulate the strongest donor rays and score the result against all retained observations."""
    rows = rows[rows[:, 2] < max_ratio]
    ids = rows[:, :2].astype(int)
    keys = ids[:, 0] % 1024
    idx = np.lexsort((rows[:, 2], keys))
    k = keys[idx]
    _, first, count = np.unique(k, return_index=True, return_counts=True)
    use = count >= 2
    first = first[use]
    count = np.minimum(limit, count[use])
    if not len(first):
        return None
    u, v = np.triu_indices(limit, 1)
    f, w = np.nonzero(v[None, :] < count[:, None])
    a = idx[first[f] + u[w]]
    b = idx[first[f] + v[w]]
    key = keys[a]
    cam = ids[:, 1] // 1024
    C = -np.einsum("nji,nj->ni", R, t)
    P = C[cam]
    obs = (xy[ids[:, 1]] + 0.5) * scale - 0.5
    d = np.c_[(obs - K[:2, 2]) / K.diagonal()[:2], np.ones(len(obs))]
    ray = np.einsum("nji,nj->ni", R[cam], d)
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    r1 = ray[a]
    r2 = ray[b]
    delta = P[b] - P[a]
    dot = (r1 * r2).sum(axis=1)
    den = (1 - dot * dot).clip(min=1e-10)
    x = (delta * r1).sum(axis=1)
    y = (delta * r2).sum(axis=1)
    z1 = (x - dot * y) / den
    z2 = (dot * x - y) / den
    p1 = P[a] + r1 * z1[:, None]
    p2 = P[b] + r2 * z2[:, None]
    X = 0.5 * (p1 + p2)

    def err(X, a):
        z = np.einsum("nij,nj->ni", R[cam[a]], X) + t[cam[a]]
        z = z[:, :2] / z[:, 2:]
        return np.linalg.norm(z * K.diagonal()[:2] + K[:2, 2] - obs[a], axis=1)

    e = np.maximum(err(X, a), err(X, b))
    ok = (e < 5) & (den > 0.001) & (z1 > 0) & (z2 > 0)
    weight = (
        (1 - rows[a, 2])
        * (1 - rows[b, 2])
        * (den.clip(max=0.2) ** 0.2)
        / (1 + (e / 2) ** 2)
    )
    p = np.flatnonzero(ok)
    if not len(p):
        return None
    # Confirm with additional observations of this target feature.
    use = np.arange(limit)[None, :] < count[f[p], None]
    ff, ww = np.nonzero(use)
    q = idx[first[f[p][ff]] + ww]
    errors = err(X[p][ff], q)
    vote = np.bincount(ff, weights=(1 - rows[q, 2]) / (1 + (errors / 3) ** 2))
    hits = np.bincount(ff, weights=(errors < 5))
    score = weight[p] ** 0.5 * vote
    best = np.lexsort((-score, key[p]))
    winner = best[np.unique(key[p][best], return_index=True)[1]]
    sel = p[winner]
    uv = (xy[key[sel] + 1024 * i] + 0.5) * scale - 0.5
    return X[sel], uv, score[winner], hits[winner], key[sel]


def fit(cand, K, error=8, iterations=512):
    """Progressive PnP RANSAC, expanding the descriptor-ranked sample pool each round."""
    if cand is None or len(cand[0]) < 5:
        return
    X, uv, S, _, _ = cand
    order = np.argsort(-S)
    best = None
    score = 0
    for n in np.unique(np.minimum(len(X), [12, 32, len(X)])):
        k = order[:n]
        ok, r, b, _g = cv.solvePnPRansac(
            X[k],
            uv[k],
            K,
            None,
            iterationsCount=iterations,
            reprojectionError=error,
            confidence=0.999,
            flags=cv.SOLVEPNP_AP3P,
        )
        if not ok:
            continue
        for _ in range(2):
            U = cv.projectPoints(X, r, b, K, None)[0][:, 0]
            mask = (np.linalg.norm(U - uv, axis=1) < error) & (
                X @ cv.Rodrigues(r)[0][2] + b[2, 0] > 0
            )
            if mask.sum() < 5:
                break
            r, b = cv.solvePnPRefineLM(X[mask], uv[mask], K, None, r, b)
        if mask.sum() > score:
            score = mask.sum()
            best = r, b, mask, np.linalg.norm(U - uv, axis=1)
    return best
