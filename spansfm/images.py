"""Batched, two-layer CUDA SIFT. See build.sh. No cross-call image or feature cache."""

import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import local
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from ._native import load

_ctx = local()
_lib = load("detect")
_P = ct.c_void_p
_lib.sift_batch.argtypes = [_P] + [ct.c_int] * 5 + [_P] * 5
_lib.sift_batch.restype = ct.c_char_p
_WEIGHTS = np.zeros((5, 24), np.float32)
for i, radius in enumerate((5, 7, 9, 13, 18)):
    sigma = (
        np.sqrt(np.float32(1.6) * np.float32(1.6) - np.float32(1))
        if i == 0
        else 1.6 * 2 ** ((i - 1) * 0.5)
    )
    _WEIGHTS[i, : radius + 1] = cv.getGaussianKernel(radius * 2 + 1, sigma, cv.CV_32F)[
        radius:, 0
    ]


def _batch(gray, limit, stats, *, backend=_lib):
    n, h, w = gray.shape
    sizes = np.zeros(n, np.int32)
    keys = np.zeros((n, limit, 6), np.float32)
    descriptors = np.empty((n, limit, 128), np.uint8)
    need = ct.c_size_t()
    cap = max(2048, 4 * limit)
    while True:
        err = backend.sift_batch(
            gray.ctypes.data,
            n,
            w,
            h,
            limit,
            cap,
            _WEIGHTS.ctypes.data,
            sizes.ctypes.data,
            keys.ctypes.data,
            descriptors.ctypes.data,
            ct.byref(need),
        )
        if err == b"capacity" and cap < 32768:
            cap *= 2
            continue
        if err:
            raise RuntimeError(f"SIFT CUDA failed: {err.decode()}")
        break
    if stats is not None:
        stats["sift_workspace_bytes"] = max(
            stats.get("sift_workspace_bytes", 0), need.value
        )
    xy = keys[:, :, :2].astype(np.float64)
    xy *= np.exp2(np.floor(keys[:, :, 5:6] / 5) - 1)
    return xy, sizes, descriptors


Callback = ct.CFUNCTYPE(None, ct.c_int)
native = load("queue").stream
native.argtypes = (
    [ct.c_void_p]
    + [ct.c_int] * 4
    + [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, Callback]
)
native.restype = ct.c_int

_pool = ThreadPoolExecutor(max_workers=1)

p, i, f = ct.c_void_p, ct.c_int, ct.c_float
lib = load("sweep")
lib.plane_sweep.argtypes = [p, p, p, i, i, i, i, i, i, f, f, i, p, p]
lib.plane_sweep.restype = ct.c_char_p

lib.shrink_level.argtypes = [p, p, i, i, i, i, p]
lib.shrink_level.restype = ct.c_char_p


def shrink(full, scale):
    """Antialiased integer-ratio RGB downsampling, one kernel per level."""
    n, c, h, w = full.shape
    s = int(scale)
    if not (
        s == scale
        and s in (2, 4)
        and full.is_contiguous()
        and full.dtype == torch.uint8
        and full.is_cuda
        and w % s == h % s == 0
    ):
        raise ValueError(
            "Expected CUDA NCHW uint8 RGB with dimensions divisible by 2 or 4"
        )
    out = torch.empty((n, c, h // s, w // s), device=full.device, dtype=full.dtype)
    msg = lib.shrink_level(
        full.data_ptr(),
        out.data_ptr(),
        w,
        h,
        n * c,
        s,
        torch.cuda.current_stream().cuda_stream,
    )
    if msg:
        raise RuntimeError(msg.decode())
    return out


def pinned_batch(n, h, w):
    size = n * h * w * 3
    if getattr(_ctx, "buffer", None) is None or _ctx.buffer.numel() < size:
        _ctx.buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    return _ctx.buffer[:size].view(n, h, w, 3)


def pad_pyramid(images):
    """Replicate trailing edges, including batches too large for 32-bit CUDA pad."""
    n, c, h, w = images.shape
    bottom, right = -h % 4, -w % 4
    if bottom == right == 0:
        return images
    if n * c * (h + bottom) * (w + right) < 2**31:
        return torch.nn.functional.pad(images, (0, right, 0, bottom), mode="replicate")
    out = images.new_empty((n, c, h + bottom, w + right))
    out[:, :, :h, :w].copy_(images)
    if right:
        out[:, :, :h, w:].copy_(images[:, :, :, -1:])
    if bottom:
        out[:, :, h:, :].copy_(out[:, :, h - 1 : h, :])
    return out


def read_pyramid(
    folder, meta, workers=38, stats=None, chunk=38, scales=(4, 2), width=448
):
    """Return manifest-ordered images, features and levels ready on the current CUDA stream.

    The geometry pyramid starts with full RGB,
    followed by the existing antialiased downsampler at the requested scales.
    """
    names = meta["files"]
    if (
        not names
        or len(set(names)) != len(names)
        or any(Path(n).name != n for n in names)
    ):
        raise ValueError("Expected a list of distinct image filenames")
    h, w = meta["height"], meta["width"]
    K = np.asarray(meta["K"], np.float64)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], (0, 0, 1))
        or abs(K[0, 1]) + abs(K[1, 0]) > 1e-9
        or not np.allclose(K[:2, 2], [(w - 1) / 2, (h - 1) / 2], atol=1e-5, rtol=0)
    ):
        raise ValueError("Expected centered pinhole intrinsics")
    if workers < 1 or not (0 < w <= 16384 and 0 < h <= 16384):
        raise ValueError("Invalid thread count or image dimensions")
    host = pinned_batch(len(names), h, w)

    n = len(names)
    target_h = round(640 * h / w)
    opt = SimpleNamespace(h=target_h, w=640, width=width, limit=1024, threads=24)
    ow = opt.width
    oh = (opt.h + 1) // 2 if ow == (opt.w + 1) // 2 else round(ow * opt.h / opt.w)
    if (
        chunk < 1
        or min(ow, oh) < 16
        or max(ow, oh) > 1280
        or not 1 <= opt.limit <= 1024
    ):
        raise ValueError("Invalid batch or SIFT dimensions")
    chunk = min(chunk, 64, max(1, 7000000 // (ow * oh)))
    gray = np.empty((n, oh, ow), np.uint8)
    images = host.numpy()
    paths = (ct.c_char_p * n)(*(os.fsencode(folder / "images" / x) for x in names))

    # The decoder overwrites every pixel in the reusable pinned buffer.
    device = torch.cuda.current_device()
    if not hasattr(_ctx, "streams"):
        _ctx.streams = {}
    if device not in _ctx.streams:
        _ctx.streams[device] = torch.cuda.Stream()
    side = _ctx.streams[device]
    # A lagging JPEG may hold up at most three neighbors. The native producer
    # signals only when a whole contiguous group has finished writing.
    group = min(4, chunk)
    events = SimpleQueue()
    signal = Callback(events.put)

    task = _pool.submit(
        native,
        paths,
        n,
        w,
        h,
        min(workers, n),
        host.data_ptr(),
        ow,
        oh,
        gray.ctypes.data,
        group,
        signal,
    )
    out = [None] * n
    pending = []
    try:
        with torch.cuda.stream(side):
            full = torch.empty((n, 3, h, w), dtype=torch.uint8, device="cuda")
        done = 0
        while done < n:
            try:
                i = events.get(timeout=0.1)
            except Empty:
                if task.done():
                    task.result()
                    if events.empty():
                        raise RuntimeError("Missing decoder signal")
                continue
            a = i * group
            b = min(a + group, n)
            pending.extend(range(a, b))
            done += b - a
            with torch.cuda.stream(side):
                rgb = host[a:b].to("cuda", non_blocking=True)
                full[a:b].copy_(rgb.permute(0, 3, 1, 2).flip(1))
                del rgb
                if done == n:
                    # Preserve the sensor origin and all native image pixels. Only
                    # the integer-stride geometry kernels see the trailing border.
                    geom = pad_pyramid(full)
                    geometry = [geom] + [shrink(geom, scale) for scale in scales]
            # SIFT sees independent images in completion order. Scatter back to
            # fixed manifest slots before matching, including the last partial batch.
            while len(pending) >= chunk or (done == n and pending):
                ids, pending = pending[:chunk], pending[chunk:]
                xy, sizes, desc = _batch(gray[ids], opt.limit, stats, backend=_lib)
                xy = (xy + 0.5) * [opt.w / ow, opt.h / oh] - 0.5
                for j, u, k, d in zip(ids, xy, sizes, desc):
                    out[j] = (images[j], u[:k], d[:k])
    finally:
        err = task.result()
    if err:
        raise ValueError(names[err - 1])
    # Make new tensors safe to use and release from the caller's stream.
    consumer = torch.cuda.current_stream()
    consumer.wait_stream(side)
    for level in geometry:
        level.record_stream(consumer)
    return names, K, host, out, geometry
