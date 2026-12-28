"""Run calibrated InstantSfM on the same verified database as the CPU mappers."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from common import metadata, write_json


def settings(feature_type, seed):
    from instantsfm.controllers.config import Config

    cfg = Config(feature_type)
    cfg.RUNTIME_OPTIONS.update(
        random_seed=seed,
        multi_camera_rig=False,
        use_semantic_filtering=False,
        use_depths=False,
    )
    cfg.OPTIONS.update(skip_view_graph_calibration=True)
    cfg.BUNDLE_ADJUSTER_OPTIONS.update(optimize_intrinsics=False)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Verified front/database.db")
    parser.add_argument("images", type=Path, help="Images with sibling input.json")
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        not args.database.is_file()
        or not args.database.with_name("features.json").is_file()
    ):
        parser.error("Run features.py first")

    import torch
    from instantsfm.controllers.data_reader import ReadColmapDatabase
    from instantsfm.controllers.global_mapper import SolveGlobalMapper
    from instantsfm.controllers.reconstruction_writer import WriteGlomapReconstruction

    names, K, _, _, _ = metadata(args.images.parent)
    expected = K.copy()
    expected[:2, 2] += 0.5
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.init()
    torch.cuda.synchronize()
    start = perf_counter()
    graph, cameras, images, kind, multi = ReadColmapDatabase(str(args.database))
    if (
        multi
        or kind != "colmap"
        or len(cameras) != 1
        or sorted(images.filenames) != names
    ):
        raise ValueError(
            "Expected one calibrated camera and the same image set in filename order"
        )
    before = cameras[0].get_K().copy()
    np.testing.assert_allclose(before, expected, atol=1e-5)
    loaded = perf_counter()
    cameras, images, points = SolveGlobalMapper(
        graph, cameras, images, settings(kind, args.seed), visualizer=None
    )
    torch.cuda.synchronize()
    np.testing.assert_allclose(cameras[0].get_K(), before, atol=1e-4, rtol=0)
    solved = perf_counter()
    WriteGlomapReconstruction(
        str(args.output / "sparse"), cameras, images, points, str(args.images)
    )
    torch.cuda.synchronize()
    exported = perf_counter()

    order = np.argsort(images.filenames)
    if np.asarray(images.filenames)[order].tolist() != names:
        raise ValueError("Unexpected image names after mapping")
    poses = images.world2cams[order].copy()
    poses[~images.is_registered[order]] = np.nan
    np.savez(
        args.output / "cloud.npz",
        files=names,
        K=K,
        R=poses[:, :3, :3],
        t=poses[:, :3, 3],
        X=points.xyzs,
        rgb=points.colors,
    )
    stats = {
        "method": "instant",
        "n": len(images),
        "registered": int(images.is_registered.sum()),
        "sparse": len(points),
        "fixed_intrinsics": True,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "input_s": loaded - start,
        "solver_s": solved - loaded,
        "export_s": exported - solved,
        "sfm_from_db_s": exported - start,
    }
    write_json(args.output / "stats.json", stats)
    print("Mapping", stats)


if __name__ == "__main__":
    main()
