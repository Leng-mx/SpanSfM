import cv2 as cv
import numpy as np


def refine(rows, xy, i, R, t, K, scale, Q, b):
    """Robust point-to-epipolar-line least squares on the missing camera only."""
    # Known camera j as world ray d and center C, target camera estimated R,T.
    rows = rows[rows[:, 2] < 0.88]
    j = rows[:, 1].astype(int) // 1024
    uv = (xy[rows[:, :2].astype(int)] + 0.5) * scale - 0.5
    eta = (uv - K[:2, 2]) / K.diagonal()[:2]
    key = rows[:, 0].astype(int) % 1024
    rays = np.ones((len(rows), 2, 3))
    rays[:, :, :2] = eta
    a = rays[:, 0]
    d = np.einsum("nji,nj->ni", R[j], rays[:, 1])
    C = -np.einsum("nji,nj->ni", R[j], t[j])
    W = (1 - rows[:, 2]) ** 2
    f = K[0, 0]

    def dot(u, v):
        return np.einsum("ni,ni->n", u, v)

    def calc(Q, b):
        y = C @ Q.T + b
        u = d @ Q.T
        # y + alpha*u = beta*a, both alpha & beta should be positive
        dd = dot(u, u)
        aa = dot(a, a)
        da = dot(a, u)
        yd = dot(y, u)
        ya = dot(y, a)
        valid = ((ya * da - yd * aa) > 0) & ((ya * dd - yd * da) > 0)
        h = np.cross(y, u)
        den2 = dot(h[:, :2], h[:, :2]).clip(min=1e-16)
        r = dot(a, h) / np.sqrt(den2) * f
        ray = a - (dot(a, h) / den2)[:, None] * h * [1, 1, 0]
        # A left pose increment moves h by omega cross h + delta cross u.
        J = (
            np.column_stack((np.cross(h, ray), np.cross(u, ray)))
            * (f / np.sqrt(den2))[:, None]
        )
        return r, J, valid

    for tau in [8, 5, 4, 3, 2, 2, 2, 2, 2, 2]:
        r, J, valid = calc(Q, b)
        w = valid * W / (1 + (r / tau) ** 2) ** 1.5
        weight = np.bincount(key, w)
        w /= np.maximum(weight[key], 0.3)
        JTw = J.T * w
        v = np.linalg.solve(JTw @ J + 1e-5 * np.eye(6), -JTw @ r)
        q = cv.Rodrigues(v[:3])[0]
        Q = q @ Q
        b = q @ b + v[3:]
    r, J, valid = calc(Q, b)
    good = valid & (abs(r) < 3) & (rows[:, 2] < 0.77)
    n = np.bincount(key[good])
    if not good.any():
        return Q, b, {"inliers2": 0, "ids": 0, "sources": 0, "median": None}
    return (
        Q,
        b,
        {
            "inliers2": int(good.sum()),
            "ids": int((n > 1).sum()),
            "sources": len(np.unique(j[good])),
            "median": round(float(np.median(abs(r[good]))), 2),
        },
    )
