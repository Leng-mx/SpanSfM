"""Bindings to calibrated CUDA Schur bundle adjustment. Build with build.sh."""

import ctypes as ct

import numpy as np

from ._native import load

_lib = load("obs")
_f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
_lib.ba_refine.argtypes = (
    [ct.c_int] * 3 + [_f64] * 3 + [_i32] * 2 + [_f64] * 2 + [ct.c_int, ct.c_double]
)
_lib.ba_refine.restype = ct.c_int
_lib.ba_error.restype = ct.c_char_p


def refine(R, t, X, ci, pi, uv, K, iterations=6, huber=2.0):
    """Return world-to-camera rotations, translations and points, all float64.

    ci / pi are integer observation indices. uv contains image pixels and K
    is a shared zero-skew pinhole calibration. Pose 0 and the initial RMS
    camera baseline define the reference frame. Inputs are never mutated.
    Each track should have at most one observation per camera. The backend
    uses the first visible CUDA device and a nonblocking stream per solve.
    """
    R, t, X = (np.array(x, dtype=np.float64, order="C", copy=True) for x in (R, t, X))
    ci, pi = (np.ascontiguousarray(x, dtype=np.int32) for x in (ci, pi))
    uv, K = (np.ascontiguousarray(x, dtype=np.float64) for x in (uv, K))
    n, m, obs_count = len(R), len(X), len(ci)
    if (
        n < 2
        or R.shape != (n, 3, 3)
        or t.shape != (n, 3)
        or X.shape != (m, 3)
        or ci.shape != (obs_count,)
        or pi.shape != (obs_count,)
        or uv.shape != (obs_count, 2)
        or K.shape != (3, 3)
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or K[0, 1] != 0
        or not np.isfinite(huber)
        or huber <= 0
        or iterations < 0
    ):
        raise ValueError(
            "Invalid camera, structure or observation arrays, or solver settings"
        )
    if not all(np.isfinite(a).all() for a in (R, t, X, uv, K)):
        raise ValueError("BA inputs must be finite")
    if iterations and obs_count:
        code = _lib.ba_refine(
            n, m, obs_count, R, t, X, ci, pi, uv, K, int(iterations), huber
        )
        if code == 1:
            raise IndexError("Observation index outside camera or point array")
        if code:
            raise RuntimeError("CUDA BA failed: " + _lib.ba_error().decode())
    return R, t, X


def _warm_refine(R, t, X, c, p, uv, K, iters, delta):

    call = _lib.ba_refine_warm
    call.argtypes = _lib.ba_refine.argtypes + [ct.c_double]
    call.restype = ct.c_int
    R, t, X = (np.array(a, dtype=np.float64, order="C", copy=True) for a in (R, t, X))
    uv, K = (np.ascontiguousarray(a, dtype=np.float64) for a in (uv, K))
    c, p = (np.ascontiguousarray(a, dtype=np.int32) for a in (c, p))
    if not all(np.isfinite(a).all() for a in (R, t, X, uv, K)):
        raise ValueError("Non-finite observations in optical-flow refinement")
    code = call(len(R), len(X), len(c), R, t, X, c, p, uv, K, iters, delta, 1e-6)
    if code:
        raise RuntimeError(
            "Warm BA failed: "
            + ("bad observation" if code == 1 else _lib.ba_error().decode())
        )
    return R, t, X


def ba(m, K, iters=12, delta=0.7, warm=False):
    R, t, X, c, p, uv = [m[k] for k in ["R", "t", "X", "ci", "pi", "uv"]]
    ids = np.flatnonzero(np.isfinite(t[:, 0]))
    fit = _warm_refine if warm else refine
    if len(ids) == len(t):
        A, b, Y = fit(R, t, X, c, p, uv, K, iters, delta)
        return dict(m, R=A, t=b, X=Y)
    remap = np.full(len(t), -1, np.int32)
    remap[ids] = np.arange(len(ids))
    A, b, Y = fit(R[ids], t[ids], X, remap[c], p, uv, K, iters, delta)
    R = R.copy()
    t = t.copy()
    R[ids] = A
    t[ids] = b
    return dict(m, R=R, t=t, X=Y)
