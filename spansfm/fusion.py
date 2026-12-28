"""Fuse independently selected plane-sweep depths in their original image coordinates."""

import ctypes as ct

import numpy as np
import torch
from scipy.spatial.distance import cdist

from ._native import load

calc = load("votes").estimate
calc.argtypes = (
    [ct.c_int] * 4 + [ct.c_void_p] * 5 + [ct.c_float] * 3 + [ct.c_void_p] * 3
)
calc.restype = ct.c_int


def matrices(K, shape, R, t, R0, t0):
    n, h, w, _ = shape
    K = K.copy()
    K[:2, 2] += 0.5
    K[:2] *= np.array([w, h])[:, None] / (2 * K[:2, 2:3])
    C = -np.einsum("nji,nj->ni", R, t)
    back = np.concatenate(
        [R.transpose(0, 2, 1) @ np.linalg.inv(K), C[:, :, None]], axis=2
    )
    pre = np.concatenate([R0, t0[:, :, None]], axis=2)
    forward = K @ np.concatenate([R, t[:, :, None]], axis=2)
    return C, back, pre, forward


def select(C, R, radius, neighbors, k):
    x = C / radius
    a = cdist(x, x)
    b = cdist(x + R[:, 2], x + R[:, 2])
    cost = np.abs(a - 0.18) + 0.6 * b
    cost[a < 0.045] = 1e6
    np.fill_diagonal(cost, np.inf)
    cost[np.arange(len(x))[:, None], neighbors] = np.inf
    return np.ascontiguousarray(
        np.argpartition(cost, k - 1, axis=1)[:, :k], dtype=np.int32
    )


def estimate(grid, K, R, t, R0, t0, radius, neighbors, k=32, tol=0.04, threshold=0.4):
    n, h, w, _ = grid.shape
    k = min(k, n - 1 - neighbors.shape[1])
    C, back, pre, forward = matrices(K, grid.shape, R, t, R0, t0)
    nn = select(C, R, radius, neighbors, k)
    params = [
        torch.as_tensor(
            np.ascontiguousarray(v, dtype=np.int32 if i == 0 else np.float32),
            device="cuda",
        )
        for i, v in enumerate([nn, pre, back, forward])
    ]
    z = torch.empty((n, h, w, 2), device="cuda")
    out = torch.zeros_like(grid)
    rc = calc(
        n,
        w,
        h,
        k,
        grid.data_ptr(),
        *(v.data_ptr() for v in params),
        float(radius),
        tol,
        threshold,
        z.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"Error {rc}")
    return out, params[2], nn


choose = load("votes").choose
choose.argtypes = (
    [ct.c_int] * 3
    + [ct.c_float] * 4
    + [ct.c_void_p] * 5
    + [ct.c_int]
    + [ct.c_void_p] * 3
)
choose.restype = ct.c_int


def sample(
    grid, o, back, R, t, radius, cell=0.014, threshold=2.75, penalty=0.55, angular=1.0
):
    n, h, w, _ = grid.shape
    bins = 1 << 21
    origin = torch.as_tensor(
        np.column_stack([R[0], t[0]]), dtype=torch.float32, device="cuda"
    )
    table = torch.zeros(bins, dtype=torch.int64, device="cuda")
    output = torch.empty((bins, 8), dtype=torch.float32, device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    err = choose(
        n * h * w,
        w,
        h,
        1 / (radius * cell),
        threshold,
        penalty,
        angular,
        *(a.data_ptr() for a in (grid, o, back, origin, table)),
        bins,
        output.data_ptr(),
        count.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(err)
    return output[: int(count.item())].cpu().numpy()
