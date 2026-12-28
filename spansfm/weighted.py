"""CUDA Schur solver with optional observation weights for patch tracks."""

import ctypes as ct

import numpy as np

from ._native import load
from .adjust import _lib

solver = load("lever")
solver.ba_error.restype = ct.c_char_p
step = solver.ba_refine_weighted
step.argtypes = _lib.ba_refine.argtypes + [
    ct.c_double,
    np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED")),
]
step.restype = ct.c_int


def refine(d, K, weights, iterations, delta):
    R, t, X = (
        np.array(d[k], dtype=np.float64, order="C", copy=True) for k in ("R", "t", "X")
    )
    c, p = (np.ascontiguousarray(d[k], dtype=np.int32) for k in ("ci", "pi"))
    uv, K = (np.ascontiguousarray(a, dtype=np.float64) for a in (d["uv"], K))
    w = np.ascontiguousarray(weights, dtype=np.float32)
    if not (
        len(R) >= 2
        and R.shape == (len(t), 3, 3)
        and t.shape == (len(R), 3)
        and X.shape == (len(X), 3)
        and c.shape == p.shape == w.shape == (len(c),)
        and uv.shape == (len(c), 2)
        and K.shape == (3, 3)
        and delta > 0
        and iterations > 0
        and np.all(w > 0)
        and all(np.isfinite(a).all() for a in (R, t, X, uv, K, w))
    ):
        raise ValueError("Invalid observations for weighted BA")
    status = step(
        len(R), len(X), len(c), R, t, X, c, p, uv, K, iterations, delta, 1e-6, w
    )
    if status:
        raise ValueError("invalid index" if status == 1 else solver.ba_error().decode())
    return dict(d, R=R, t=t, X=X)


lib = load("confidence")
i, p, d = ct.c_int, ct.c_void_p, ct.c_double
lib.confidence.argtypes = [i] * 4 + [p] * 8 + [d] * 4 + [p]
lib.cauchy.argtypes = [i] + [p] * 7 + [d, p]
lib.confidence.restype = lib.cauchy.restype = None


def fit(data, K, n0, depth, trust, tail, delta, kernel, iters):
    for k in ("ci", "pi", "uv", "X", "R", "t"):
        data[k] = np.ascontiguousarray(
            data[k], dtype=np.int32 if k in ("ci", "pi") else np.float64
        )
    K = np.ascontiguousarray(K, dtype=np.float64)
    c, q, uv, R, t = (data[k] for k in ("ci", "pi", "uv", "R", "t"))
    C = -np.einsum("nji,nj->ni", R, t)
    C = np.ascontiguousarray(C - C.mean(0))
    radius = np.linalg.norm(C, axis=1).mean()
    n = len(c)
    assert (
        c.shape == q.shape == (n,)
        and uv.shape == (n, 2)
        and 0 <= c.min() <= c.max() < len(C)
    )
    assert (
        0 <= q.min() <= q.max() < len(data["X"])
        and data["X"].shape[1] == 3
        and R.shape == (len(t), 3, 3)
    )
    w = np.empty(n, np.float32)

    def pointers(stage):
        return [
            a.ctypes.data for a in (c, q, uv, stage["X"], stage["R"], stage["t"], K)
        ]

    lib.confidence(
        len(C),
        len(data["X"]),
        n,
        n0,
        *pointers(data),
        C.ctypes.data,
        radius,
        depth,
        trust,
        tail,
        w.ctypes.data,
    )
    if kernel:
        data = refine(data, K, w, 3, delta)
        lib.cauchy(n, *pointers(data), kernel, w.ctypes.data)
    return refine(data, K, w, iters, delta)
