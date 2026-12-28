import ctypes as ct

import numpy as np
import torch
from scipy.spatial.distance import cdist

from ._native import load
from .adjust import ba
from .weighted import fit


def geometry(model, K, neighbors):
    R, t = model["R"], model["t"]
    valid = np.isfinite(t).all(1)
    C = -np.einsum("nji,nj->ni", R, t)
    radius = np.linalg.norm(C[valid] - C[valid].mean(0), axis=1).mean()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Degenerate camera trajectory")
    pos = C / radius
    dist = cdist(pos, pos)
    forward = pos + R[:, 2]
    delta = cdist(forward, forward)
    # Favor low viewpoint changes without duplicating the reference image.
    cost = np.abs(dist - 0.065) + 0.38 * delta
    cost[(dist < 0.018) | ~np.isfinite(cost)] = np.finfo(float).max
    np.fill_diagonal(cost, np.inf)
    # On ties preserve NumPy's full argsort choice, including masked rows.
    subset = np.argpartition(cost, min(neighbors, len(C) - 1), axis=1)[
        :, : neighbors + 1
    ]
    sorted_ids = np.take_along_axis(cost, subset, axis=1).argsort(1)
    subset = np.take_along_axis(subset, sorted_ids, axis=1)
    scores = np.take_along_axis(cost, subset, axis=1)
    nn = subset[:, :neighbors].copy()
    ties = (scores[:, 1:] == scores[:, :-1]).any(1)
    if ties.any():
        nn[ties] = cost[ties].argsort(1)[:, :neighbors]
    H = R.transpose(0, 2, 1) @ np.linalg.inv(K)
    M = K @ R[nn]
    P = np.empty((len(C), neighbors + 1, 13), np.float32)
    views = P[:, :, :12].reshape(len(C), neighbors + 1, 3, 4)
    views[:, :-1, :, :3] = M @ H[:, None]
    views[:, :-1, :, 3] = np.einsum("nkij,nkj->nki", M, C[:, None] - C[nn])
    views[:, -1, :, :3] = H
    views[:, -1, :, 3] = C
    P[:, :-1, 12] = nn
    P[:, -1, 12] = np.arange(len(C))
    P[~valid] = 0
    return P, radius, valid


def gpu(x, dtype=torch.float):
    return torch.as_tensor(x, dtype=dtype, device="cuda").contiguous()


p, i, f = ct.c_void_p, ct.c_int, ct.c_float
lib = load("track")
lib.ties.argtypes = [p, p, p, i, i, i, p, p, i, i, i, f, f, p, p]
lib.ties.restype = ct.c_char_p
local = load("local")
local.ties.argtypes = lib.ties.argtypes
local.ties.restype = ct.c_char_p
affine = load("affine")
affine.ties.argtypes = lib.ties.argtypes[:8] + [p] + lib.ties.argtypes[8:]
affine.ties.restype = ct.c_char_p


def measures(
    lib,
    model,
    K,
    full,
    half,
    xyz,
    anchors,
    neighbors=10,
    prior=0.25,
    warp=1.0,
    iters=5,
    dist=1,
):
    n, _, h, w = full.shape
    if not (
        full.is_contiguous()
        and half.is_contiguous()
        and full.is_cuda
        and full.device == half.device
        and full.dtype == half.dtype == torch.uint8
        and full.shape[1] == 3
        and half.shape == (n, 3, h // 2, w // 2)
    ):
        raise ValueError("Expected contiguous full and half CUDA RGB images")
    if not (
        w % 4 == h % 4 == 0
        and neighbors >= 2
        and dist >= 1
        and n > neighbors * dist
        and n == len(model["R"])
        and np.isfinite(model["t"]).all()
    ):
        raise ValueError(
            "Insufficient registered views or invalid pyramid for guided matches"
        )
    K = K.copy()
    K[:2, 2] += 0.5
    views, _, _ = geometry(model, K, neighbors * dist)
    groups = np.ascontiguousarray(views[:, 0:-1:dist, :])
    xyz = torch.as_tensor(xyz, device=full.device, dtype=torch.float32)
    a = torch.as_tensor(anchors, device=full.device, dtype=torch.int64)
    R, t = model["R"], model["t"]
    P = torch.as_tensor(
        K @ np.concatenate([R, t[..., None]], axis=2),
        device=full.device,
        dtype=torch.float32,
    )
    sel = P[a]
    u = (sel[:, :, :3] * xyz[:, None, :]).sum(-1) + sel[:, :, 3]
    q = torch.cat(
        (u[:, :2] / u[:, 2:3], u[:, 2:3].reciprocal(), a[:, None].float()), 1
    ).contiguous()
    v = torch.as_tensor(groups, device=full.device)
    m = len(a)
    out = torch.empty((m, neighbors, 4), device=full.device, dtype=torch.float32)
    buf = sum(
        (((8 * (w >> s) + 127) // 128) * 128) * (h >> s) * ((n + 7) // 8)
        for s in [0, 1]
    )
    tmp = torch.empty(buf, dtype=torch.uint8, device=full.device)
    if not (m > 0 and groups.shape == (n, neighbors, 13)):
        raise ValueError("Invalid guided match batch")
    msg = lib.ties(
        full.data_ptr(),
        half.data_ptr(),
        tmp.data_ptr(),
        w,
        h,
        n,
        q.data_ptr(),
        v.data_ptr(),
        m,
        neighbors,
        iters,
        prior,
        warp,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if msg:
        raise RuntimeError(msg.decode())
    return xyz, a, q[:, :2] - 0.5, v[:, :, 12].int(), out


_cost = load("score").cost
_cost.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 5 + [ct.c_float, ct.c_void_p]
_cost.restype = ct.c_int


def candidates(info, st, neighbors=30, prior=0.1, iters=4, mode=0, angle=0.12):
    r, ids, anchors, _ = st
    K = info["K"].copy()
    K[:2, 2] += 0.5
    full, half = info["full"], info["half"]
    n, _, h, w = full.shape
    R = gpu(r["R"])
    t = gpu(r["t"])
    C = -(R.transpose(1, 2) @ t[:, :, None]).squeeze(2)
    P = gpu(K) @ R
    views = torch.empty((n, n, 13), device="cuda", dtype=torch.float32)
    job = views[:, :, :12].view(n, n, 3, 4)
    job[:, :, :, :3] = P[None] @ (R.transpose(1, 2) @ gpu(np.linalg.inv(K)))[:, None]
    job[:, :, :, 3] = (P[None] @ (C[:, None] - C[None, :])[:, :, :, None]).squeeze(-1)
    views[:, :, 12] = torch.arange(n, device="cuda")[None, :]
    ci, pi = gpu(r["ci"], torch.long), gpu(r["pi"], torch.long)
    xyz = gpu(r["X"])
    n0 = len(info["model"]["X"])
    ray = torch.nn.functional.normalize(xyz[pi] - C[ci], dim=1)
    avg = torch.zeros_like(xyz).index_add_(0, pi, ray)
    norm = (ray * torch.nn.functional.normalize(avg, dim=1)[pi]).sum(1)
    best = torch.full_like(xyz[:, 0], -2.0e5).scatter_reduce_(0, pi, norm, "amax")
    a = torch.full_like(best, n, dtype=torch.long).scatter_reduce_(
        0, pi, torch.where(norm == best[pi], ci, n), "amin"
    )
    a = a.clamp(max=n - 1)
    a[n0:] = anchors

    x = xyz
    ray = x - C[a]
    m = len(a)
    uv = (P[a] @ ray[:, :, None]).squeeze(2)
    q = torch.cat(
        (uv[:, :2] / uv[:, 2:3], uv[:, 2:3].reciprocal(), a[:, None].float()), 1
    ).contiguous()
    seen = torch.zeros(len(xyz), n, dtype=torch.bool, device="cuda")
    seen[pi, ci] = True

    cost = torch.empty((m, n), dtype=torch.float32, device="cuda")
    err = _cost(
        *(z.data_ptr() for z in (x, C, P, ray, uv, seen, cost)),
        n,
        m,
        h,
        w,
        mode,
        angle,
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError("cost kernel failed: %d" % err)
    v, j = cost.topk(neighbors, dim=1, largest=False, sorted=True)
    j = j.masked_fill(v >= 999, -1).int().contiguous()
    out = torch.empty((m, neighbors, 4), device="cuda")
    buf = sum(
        (((8 * (w >> s) + 127) // 128) * 128) * (h >> s) * ((n + 7) // 8)
        for s in (0, 1)
    )
    tmp = torch.empty(buf, dtype=torch.uint8, device="cuda")
    err = affine.ties(
        full.data_ptr(),
        half.data_ptr(),
        tmp.data_ptr(),
        w,
        h,
        n,
        q.data_ptr(),
        views.data_ptr(),
        j.data_ptr(),
        m,
        neighbors,
        iters,
        prior,
        1.0,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(err.decode())
    return x, a, q[:, :2] - 0.5, j, out


def append_tracks(model, pack, corr, quality):
    """Keep points seen by the anchor and at least two other cameras."""
    xyz, anchors, uv, views, out = pack
    mask = (out[:, :, 2] > corr) & (out[:, :, 3] > quality)
    active = mask.sum(1) >= 2
    rows, cols = (mask & active[:, None]).nonzero(as_tuple=True)
    points = xyz[active].cpu().numpy()
    ids = active.int().cumsum(0) - 1
    c = torch.cat((anchors[active], views[rows, cols])).int().cpu().numpy()
    q = (
        torch.cat((torch.arange(len(points), device=xyz.device), ids[rows]))
        .int()
        .cpu()
        .numpy()
    )
    coords = torch.cat((uv[active], out[rows, cols, :2])).cpu().numpy()
    return dict(
        model,
        ci=np.r_[model["ci"], c],
        pi=np.r_[model["pi"], q + len(model["X"])],
        uv=np.vstack([model["uv"], coords]),
        X=np.vstack([model["X"], points]),
    ), anchors[active]


def guided_refine(model, K, full, half, xyz, anchors, stats, profile):
    """Optimize reliable patches first, then expand to wider baselines."""
    first = measures(
        local if profile["local"] else lib,
        model,
        K,
        full,
        half,
        xyz[::3],
        anchors[::3],
        neighbors=min(10, len(model["R"]) - 1),
        prior=profile["prior"],
        iters=10,
    )
    x, a, u, v, o = first
    joined, basis = append_tracks(model, (x, a, u, v[a], o), profile["corr"], 0.4)
    stats["guided_tracks"] = len(basis)
    stats["guided_obs"] = len(joined["ci"])
    if len(basis) < 10:
        raise ValueError("Too few reliable patch matches")
    state = fit(
        joined,
        K,
        len(model["ci"]),
        profile["depth_power"],
        profile["trust"],
        profile["tail"],
        0.23,
        profile["kernel"],
        5,
    )
    info = dict(K=K, full=full, half=half, model=model)
    pack = candidates(info, (state, None, basis, None), **profile["search"])
    tracks, _ = append_tracks(state, pack, 0.80, 0.08)
    stats.update(
        extra_tracks=len(tracks["X"]) - len(state["X"]),
        extra_observations=len(tracks["ci"]) - len(state["ci"]),
    )
    return ba(tracks, K, iters=7, delta=0.4, warm=True)
