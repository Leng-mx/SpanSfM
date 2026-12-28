"""Run a stock COLMAP incremental or global mapper, with known shared intrinsics."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pycolmap as pc
from common import metadata, readonly, validate, write_json


def options(method, seed, threads, cid):
    if method == "colmap":
        cfg = pc.IncrementalPipelineOptions()
        cfg.ba_refine_focal_length = False
        cfg.ba_refine_principal_point = False
        cfg.ba_refine_extra_params = False
        cfg.mapper.abs_pose_refine_focal_length = False
        cfg.mapper.abs_pose_refine_extra_params = False
        cfg.constant_cameras = {cid}
        cfg.mapper.constant_cameras = {cid}
        cfg.use_prior_position = False
        cfg.ba_use_gpu = False
        fn = pc.incremental_mapping
    else:
        cfg = pc.GlobalPipelineOptions()
        ba = cfg.mapper.bundle_adjustment
        ba.refine_focal_length = False
        ba.refine_principal_point = False
        ba.refine_extra_params = False
        ba.ceres.use_gpu = False
        cfg.mapper.global_positioning.use_gpu = False
        fn = pc.global_mapping
    cfg.num_threads = threads
    cfg.random_seed = seed
    return fn, cfg


def cloud(model, names, K):
    ids = {name: i for i, name in enumerate(names)}
    R = np.full((len(names), 3, 3), np.nan)
    t = np.full((len(names), 3), np.nan)
    for i in model.reg_image_ids():
        image = model.images[i]
        j = ids[image.name]
        pose = image.cam_from_world()
        R[j] = pose.rotation.matrix()
        t[j] = pose.translation
    if np.isfinite(t).all(axis=1).sum() != model.num_reg_images():
        raise RuntimeError("Invalid pose or duplicate registered image")
    X = np.empty((model.num_points3D(), 3))
    rgb = np.empty_like(X, dtype=np.uint8)
    for j, point in enumerate(model.points3D.values()):
        X[j] = point.xyz
        rgb[j] = point.color
    if not np.isfinite(X).all():
        raise RuntimeError("Invalid reconstructed points")
    return {"files": names, "K": K, "R": R, "t": t, "X": X, "rgb": rgb}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=("colmap", "glomap"))
    ap.add_argument("database", type=Path)
    ap.add_argument("images", type=Path, help="Path to images/ with sibling input.json")
    ap.add_argument("output", type=Path, help="Fresh output directory")
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("threads must be positive")
    if pc.__version__ != "4.2.1":
        raise RuntimeError("Expected official PyCOLMAP 4.2.1")
    pc.set_random_seed(args.seed)
    names, K, width, height, params = metadata(args.images.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with TemporaryDirectory(dir=args.output) as scratch:
        db_path = Path(scratch) / "database.db"
        # Isolate SQLite WAL, schema migrations and mapper side effects. The
        # shared file is only ever opened in read-only mode.
        with (
            closing(readonly(args.database)) as shared,
            closing(sqlite3.connect(db_path)) as private,
        ):
            cid = validate(shared, names, width, height, params)
            validated = perf_counter()
            shared.backup(private)
        copied = perf_counter()
        fn, cfg = options(args.method, args.seed, args.threads, cid)
        write_json(args.output / "options.json", cfg.todict())
        ready = perf_counter()
        models = fn(db_path, args.images, args.output / "sparse", options=cfg)
        finished = perf_counter()
    info = {
        "method": args.method,
        "pycolmap": pc.__version__,
        "ceres": pc.__ceres_version__,
        "mapper": fn.__name__,
        "device": "CPU",
        "threads": args.threads,
        "seed": args.seed,
        "images": len(names),
        "n": len(names),
        "fixed_intrinsics": True,
        "params": params.tolist(),
        "validation_s": validated - start,
        "snapshot_s": copied - validated,
        "setup_s": ready - copied,
        "mapper_s": finished - ready,
        "sfm_from_db_s": finished - ready,
        "models": {
            int(i): {"registered": m.num_reg_images(), "points": m.num_points3D()}
            for i, m in models.items()
        },
    }
    if not models:
        info.update(status="no_reconstruction", registered=0, sparse=0)
        write_json(args.output / "stats.json", info)
        raise RuntimeError("No reconstruction. See log and stats.json.")
    for m in models.values():
        for cam in m.cameras.values():
            if cam.camera_id != cid or cam.model != pc.CameraModelId.PINHOLE:
                raise RuntimeError("Unexpected output camera")
            np.testing.assert_allclose(cam.params, params, atol=1.0e-8, rtol=0)
    # Keep disconnected components separate. The primary reconstruction is the
    # largest by registered images; X and poses never mix coordinate frames.
    best = max(
        models, key=lambda i: (models[i].num_reg_images(), models[i].num_points3D(), -i)
    )
    selected = models[best]
    exporting = perf_counter()
    np.savez(args.output / "cloud.npz", **cloud(selected, names, K))
    saved = perf_counter()
    info.update(
        status="ok",
        model_id=int(best),
        registered=selected.num_reg_images(),
        sparse=selected.num_points3D(),
        export_npz_s=saved - exporting,
        postcheck_and_cleanup_s=exporting - finished,
        wall_s=saved - start,
    )
    write_json(args.output / "stats.json", info)
    print("Mapping", info)


if __name__ == "__main__":
    main()
