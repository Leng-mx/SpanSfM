"""Bounded deterministic P3P fallback when randomized hypotheses lack support."""

from itertools import combinations

import cv2 as cv
import numpy as np


def exhaustive(cand, K, error=8.0):
    if cand is None or len(cand[0]) < 8:
        return None
    X, uv, scores, hits, _ = cand
    # At most 220 triples. Exclude duplicate scales and nearly collinear samples.
    key = np.argsort(-scores)[:12]
    unique = np.unique(np.rint(uv[key]).astype(int), return_index=True, axis=0)[1]
    triples = np.asarray(list(combinations(key[np.sort(unique)], 3)), int)
    if not len(triples):
        return None
    a, b, c = uv[triples].transpose(1, 0, 2)
    u, v = b - a, c - a
    area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    rotations, offsets = [], []
    for k in triples[area > 1000]:
        count, r, b = cv.solveP3P(X[k], uv[k], K, None, flags=cv.SOLVEPNP_AP3P)
        if count:
            rotations.extend(r)
            offsets.extend(b)
    if not rotations:
        return None
    # Score against every triangulated feature using truncated reprojection loss.
    # Cap the influence of high-multiplicity tracks to avoid repeated patterns.
    Q = np.stack([cv.Rodrigues(r)[0] for r in rotations])
    t = np.asarray(offsets).reshape(-1, 3)
    best, score = None, 0.0
    for off in range(0, len(Q), 96):
        Z = Q[off : off + 96] @ X.T + t[off : off + 96, :, None]
        depth = Z[:, 2, :]
        dx = K[0, 0] * Z[:, 0, :] - (uv[:, 0] - K[0, 2]) * depth
        dy = K[1, 1] * Z[:, 1, :] - (uv[:, 1] - K[1, 2]) * depth
        support = np.maximum(0.0, 1 - (dx**2 + dy**2) / (error**2 * depth**2 + 1e-16))
        weights = (support * (depth > 0)) @ (1 + np.minimum(1.0, hits / 10))
        weights[~np.isfinite(weights)] = 0.0
        k = int(weights.argmax())
        if weights[k] > score:
            score, best = weights[k], off + k
    if best is None:
        return None
    r, b = rotations[best], offsets[best]
    for _ in range(4):
        U = cv.projectPoints(X, r, b, K, None)[0][:, 0]
        err = np.linalg.norm(U - uv, axis=1)
        mask = (err < error) & (X @ cv.Rodrigues(r)[0][2] + b[2, 0] > 0)
        if mask.sum() < 5:
            return None
        r, b = cv.solvePnPRefineLM(X[mask], uv[mask], K, None, r, b)
    return r, b, mask, err
