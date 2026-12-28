"""GPU RootSIFT, exhaustive matching and geometric verification on calibrated images."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pycolmap as pc
from common import metadata, readonly, validate, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Directory with input.json and images/")
    ap.add_argument(
        "output",
        type=Path,
        help="Fresh output directory, writes database.db and features.json",
    )
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if pc.__version__ != "4.2.1" or not pc.has_cuda or pc.get_num_cuda_devices() < 1:
        raise RuntimeError("GPU pycolmap 4.2.1 required")
    if args.threads < 1:
        ap.error("threads must be positive")
    pc.set_random_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    db = args.output / "database.db"
    start = perf_counter()
    names, _, w, h, params = metadata(args.source)
    reader = pc.ImageReaderOptions(
        camera_model="PINHOLE", camera_params=",".join(map(str, params))
    )
    extract = pc.FeatureExtractionOptions(
        use_gpu=True, gpu_index="0", num_threads=args.threads
    )
    matching = pc.FeatureMatchingOptions(
        use_gpu=True, gpu_index="0", num_threads=args.threads
    )
    pairing = pc.ExhaustivePairingOptions()
    verify = pc.TwoViewGeometryOptions()
    verify.ransac.random_seed = args.seed
    if (
        extract.sift.normalization.name != "L1_ROOT"
        or matching.skip_geometric_verification
    ):
        raise RuntimeError("Unexpected PyCOLMAP defaults")
    configured = perf_counter()
    pc.extract_features(
        db,
        args.source / "images",
        image_names=names,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extract,
        device=pc.Device.cuda,
    )
    extracted = perf_counter()
    # COLMAP can import GPS tags from JPEG EXIF. Do not retain any pose priors.
    with closing(sqlite3.connect(db)) as conn, conn:
        removed = conn.execute("DELETE FROM pose_priors").rowcount
        validate(conn, names, w, h, params)
    checked = perf_counter()
    print(
        f"Extracted {len(names)} images in {extracted - configured:.3f} s, removed {removed} EXIF priors"
    )
    pc.match_exhaustive(
        db,
        matching_options=matching,
        pairing_options=pairing,
        verification_options=verify,
        device=pc.Device.cuda,
    )
    matched = perf_counter()
    with closing(readonly(db)) as conn:
        validate(conn, names, w, h, params)
        counts = {
            tbl: conn.execute(
                f"SELECT count(*),sum(rows),sum(rows>=30) FROM {tbl}"
            ).fetchone()
            for tbl in ("keypoints", "descriptors", "matches", "two_view_geometries")
        }
        n = len(names)
        if counts["keypoints"][0] != n or counts["descriptors"] != counts["keypoints"]:
            raise RuntimeError(f"Incomplete features: {counts}")
        if (
            counts["matches"][0] != n * (n - 1) // 2
            or counts["matches"][0] != counts["two_view_geometries"][0]
        ):
            raise RuntimeError(f"Incomplete exhaustive matching: {counts}")
        cfg = dict(
            conn.execute(
                "SELECT config,count(*) FROM two_view_geometries GROUP BY config"
            )
        )
    info = {
        "pycolmap": pc.__version__,
        "device": "CUDA",
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "threads": args.threads,
        "seed": args.seed,
        "camera_model": "PINHOLE",
        "params": params.tolist(),
        "images": n,
        "width": w,
        "height": h,
        "removed_pose_priors": removed,
        "stages_s": {
            "setup": configured - start,
            "extraction": extracted - configured,
            "prior_removal_and_check": checked - extracted,
            "matching_and_verification": matched - checked,
        },
        "total_s": matched - start,
        "postcheck_s": perf_counter() - matched,
        "config": {
            k: v.todict()
            for k, v in {
                "reader": reader,
                "extract": extract,
                "match": matching,
                "pair": pairing,
                "verify": verify,
            }.items()
        },
        "counts_total_rows_ge30": counts,
        "two_view_config_counts": cfg,
    }
    write_json(args.output / "features.json", info)
    print("Frontend", info["stages_s"], "total_s", info["total_s"], counts)


if __name__ == "__main__":
    main()
