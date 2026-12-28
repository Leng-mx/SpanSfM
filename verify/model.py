"""Check saved models, including observation indices, depth support and PLY point order."""

import argparse
import json
from pathlib import Path

import numpy as np


def check(folder):
    stats = json.loads((folder / "stats.json").read_text())
    with np.load(folder / "cloud.npz", allow_pickle=False) as m:
        R, t = m["R"], m["t"]
        X, rgb = m["X"], m["rgb"]
        c, p, uv = m["ci"], m["pi"], m["uv"]
        a, v = m["depth_anchor"], m["depth_votes"]
        n = len(m["files"])
        sparse = int(m["sparse_count"])
        initial = int(m["initial_count"])
    valid = np.isfinite(t).all(1)

    def require(ok, reason):
        if not ok:
            raise ValueError(f"{folder}: {reason}")

    require(
        (n, valid.sum(), len(X)) == (stats["n"], stats["registered"], stats["points"]),
        "stats mismatch",
    )
    require(
        R.shape == (n, 3, 3)
        and t.shape == (n, 3)
        and np.array_equal(valid, np.isfinite(R).all((1, 2))),
        "inconsistent poses",
    )
    require(
        np.allclose(R[valid] @ R[valid].transpose(0, 2, 1), np.eye(3), atol=1e-6)
        and np.allclose(np.linalg.det(R[valid]), 1),
        "invalid rotation",
    )
    require(
        X.shape == rgb.shape == (len(X), 3)
        and np.isfinite(X).all()
        and rgb.dtype == np.uint8,
        "invalid XYZ or RGB",
    )
    require(
        0 <= initial <= sparse <= len(X) and len(v) == len(X) - sparse,
        "inconsistent point ranges",
    )
    require(
        uv.shape == (len(c), 2) and len(c) == len(p) and np.isfinite(uv).all(),
        "invalid observations",
    )
    require(
        np.all((0 <= c) & (c < n)) and valid[c].all(),
        "observation references invalid view",
    )
    require(
        np.all((0 <= p) & (p < sparse))
        and np.all(np.bincount(p, minlength=sparse) >= 2),
        "missing track or invalid point",
    )
    require(
        v.shape == (len(a), 4) and a.shape == (len(v), 2) and np.isfinite(v).all(),
        "invalid depth votes",
    )
    require(
        np.all((0 <= a[:, 0]) & (a[:, 0] < n)) and valid[a[:, 0]].all(),
        "invalid depth anchor",
    )
    if len(v):
        require(
            np.all(
                (0 <= a[:, 1]) & (a[:, 1] < np.prod(stats["details"]["grid_shape"]))
            ),
            "invalid depth cell",
        )
        support, conflict, angular, score = v.T
        require(
            np.all(
                (support - 0.5 * conflict >= 2.3 - 1e-5)
                & (angular >= 0.75)
                & (score >= 0.5)
            ),
            "unsupported depth point",
        )
    with (folder / "cloud.ply").open("rb") as stream:
        for _ in range(24):
            if stream.readline() == b"end_header\n":
                break
        else:
            raise ValueError(f"{folder}: PLY header missing")
        data = np.fromfile(stream, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    require(
        np.array_equal(data["xyz"], X.astype(np.float32))
        and np.array_equal(data["rgb"], rgb),
        "PLY and NPZ disagree",
    )
    print(
        f"{folder.name:25} {valid.sum()}/{n} cameras   {sparse:,} sparse + {len(v):,} depth points"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", nargs="+", type=Path, help="One or more folders containing cloud.npz"
    )
    for path in parser.parse_args().folders:
        check(path)
