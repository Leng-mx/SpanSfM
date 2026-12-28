import numpy as np
import torch

from .images import lib
from .patches import geometry, guided_refine


def update(m, K, pyramid, recipe, st):
    opt = dict(stride=12, steps=64, clip=(0.043, 2.5), count=130000)
    ids = np.flatnonzero(np.isfinite(m["t"]).all(1))
    if len(ids) != len(m["R"]):
        select = torch.as_tensor(ids, device="cuda")
        imgs = [x.index_select(0, select) for x in pyramid]
        compact = dict(
            m,
            R=m["R"][ids],
            t=m["t"][ids],
            ci=np.searchsorted(ids, m["ci"]).astype(np.int32),
        )
    else:
        compact = m
        imgs = pyramid
    full, low, half = imgs
    n, _, h, w = low.shape
    kh, kw = full.shape[-2:]
    k = opt.get("neighbors", 3)
    gx, gy = round(kw / opt["stride"]), round(kh / opt["stride"])
    scaled = K.copy()
    scaled[:2, 2] += 0.5
    scaled[:2] *= np.array([w / kw, h / kh])[:, None]
    if n < 7 or min(gx, gy) < 2:
        raise ValueError("Need at least 7 registered cameras and nonempty depth grids")
    if recipe["search"]["neighbors"] > n:
        recipe = dict(recipe, search=dict(recipe["search"], neighbors=n))
    views, radius, valid = geometry(compact, scaled, k)
    if not valid.all():
        raise ValueError("Too few registered cameras for multiview refinement")
    cams = torch.from_numpy(views).cuda()
    gray = torch.empty(((n + 1) // 2, h, (2 * w + 31) // 32 * 32), device="cuda")
    grid = torch.empty((n, gy, gx, 4), device="cuda")
    lo, hi = opt["clip"]
    msg = lib.plane_sweep(
        low.data_ptr(),
        gray.data_ptr(),
        cams.data_ptr(),
        w,
        h,
        n,
        gx,
        gy,
        k,
        hi / radius,
        lo / radius,
        opt["steps"],
        grid.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if msg:
        raise RuntimeError(msg.decode())
    del gray
    top, idx = (
        grid[..., 3]
        .flatten(1)
        .topk(min(gx * gy, opt["count"] // n), dim=1, sorted=False)
    )
    vi = torch.arange(n, device="cuda")[:, None]
    si = idx + vi * (gx * gy)
    xyz = grid.view(-1, 4)[si, :3]
    keep = top > 0.4
    selected = vi.expand_as(keep)[keep]
    tracks = guided_refine(compact, K, full, half, xyz[keep], selected, st, recipe)
    R, t = tracks["R"], tracks["t"]
    finalR = m["R"].copy()
    finalt = m["t"].copy()
    finalR[ids], finalt[ids] = R, t
    updated = dict(
        R=finalR,
        t=finalt,
        ci=ids[tracks["ci"]].astype(np.int32),
        pi=tracks["pi"],
        uv=tracks["uv"],
        X=tracks["X"],
    )
    st.update(grid_sites=n * gx * gy, guided_seeds=len(selected))
    return (
        updated,
        (
            grid,
            K,
            R,
            t,
            compact["R"],
            compact["t"],
            radius,
            views[:, :-1, 12].astype(np.int32),
        ),
        ids,
    )
