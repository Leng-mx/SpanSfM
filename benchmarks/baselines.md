# ScanNet++ DSLR comparison

[Pose and time CSV](results/baselines.csv) · [Geometry CSV](results/baselines-geometry.csv) · [Timing protocol](#timing-protocol)

All four methods receive the same 2,673 undistorted photographs at 1752 × 1168 and fixed pinhole calibration. The five scenes were used during SpanSfM development. We pool camera counts and average each metric equally over scenes.

## Relative poses

| Method | Cameras | AUC 1° | 3° | 5° | 10° |
|---|---:|---:|---:|---:|---:|
| COLMAP | 2,673/2,673 | 79.24 | 92.40 | 95.36 | 97.65 |
| GLOMAP | 2,673/2,673 | 76.39 | 89.81 | 92.95 | 95.48 |
| InstantSfM | 2,668/2,673 | 73.47 | 89.61 | 93.37 | 96.38 |
| SpanSfM | 2,673/2,673 | 71.99 | 89.39 | 93.45 | 96.66 |

AUC (%) uses every unordered pair and the larger of rotation and translation-direction errors. Missing cameras score zero on affected pairs. The reference poses come from the DSLR calibration pipeline.

## Point clouds

| Point set | Points | To mesh | From mesh | CD | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COLMAP · sparse | 90,797 | 8.65 | 8.28 | 16.93 | 85.01% | 55.26% | 66.56% |
| GLOMAP · sparse | 76,672 | 14.72 | 35.78 | 50.50 | 71.60% | 40.76% | 51.70% |
| InstantSfM · sparse | 64,078 | 4.84 | 11.27 | 16.10 | 90.52% | 47.65% | 62.09% |
| SpanSfM · sparse | 34,016 | 4.60 | 13.51 | 18.12 | 87.45% | 39.04% | 53.66% |
| SpanSfM · full | 135,001 | 2.86 | 8.03 | 10.88 | 90.97% | 60.06% | 72.24% |

We fit a similarity transform to registered camera centres and use every point and every laser mesh vertex. Chamfer distance (CD) adds the two mean nearest-neighbour distances. Distances are in centimetres. Precision, recall and F1 use a 5 cm threshold. SpanSfM’s full output includes its sparse tracks plus depth samples from the same run. Point counts differ across methods.

![Five aligned reconstructions per scene, colored by distance to the laser scan](../docs/images/scan-comparison.webp)

Teal points lie within 5 cm of a scan vertex. Orange points lie farther away. Each row shares a viewpoint and scale except for the labeled 200× detail. Magnification affects only the display. Colors and scores use the original alignment.

In the amber bathroom, GLOMAP registered 430/430 cameras. The median camera error after alignment was 0.662 m and F1 was 0.00%. The fit retains outlying cameras and the averages include this scene.

### F1 by scene at 5 cm

| Scene | COLMAP | GLOMAP | InstantSfM | SpanSfM tracks | SpanSfM full |
|---|---:|---:|---:|---:|---:|
| Workshop | 57.58% | 56.20% | 53.30% | 38.88% | 68.06% |
| Bedroom | 64.29% | 61.89% | 60.18% | 55.54% | 69.00% |
| White bathroom | 77.00% | 76.17% | 72.96% | 64.55% | 79.82% |
| Amber bathroom | 68.08% | 0.00% | 62.06% | 52.78% | 64.71% |
| Kitchen | 65.88% | 64.22% | 61.94% | 56.55% | 79.62% |

## Timing protocol

| Seconds per scene | Extract | Match | Setup & checks | Map & output | Total |
|---|---:|---:|---:|---:|---:|
| COLMAP | 15.001 | 632.380 | 0.096 | 1,749.392 | 2,396.869 |
| GLOMAP | 15.001 | 632.380 | 0.096 | 731.104 | 1,378.581 |
| InstantSfM | 15.001 | 632.380 | 0.096 | 868.166 | 1,515.643 |
| SpanSfM | 1.387 | 0.201 | included | 2.870 | 4.458 |

COLMAP, GLOMAP and InstantSfM share one exhaustive CUDA RootSIFT pass per scene. Each total charges that pass once. Their mapping clocks include native model export. SpanSfM selects pairs, extracts at 448 or 640 pixels wide and stops at a synchronized in-memory cloud. Its setup is included in extraction. Sparse and full refer to the same run.

The baselines use one measured run per scene. SpanSfM uses one warmup and the median-time run of three. Runs shared the host with other jobs. The timings describe these pipelines under different loads, thread counts and output boundaries.

## Recorded configurations

- **Shared front end.** PyCOLMAP 4.2.1, 18 threads, seed 0, full-size images, exhaustive matching and geometric verification. Setup and pre-match checks are timed. Post-run validation is excluded. No pose priors were present.
- **COLMAP and GLOMAP.** PyCOLMAP incremental and global mapping on CPU, Ceres 2.2.0, eight threads, seed 0. Mapper setup, database validation, private database copies and NPZ conversion are excluded.
- **[InstantSfM](https://github.com/cre185/InstantSfM/tree/d3e599e1a42b4c5a806a84d9f383e1005d25f61b).** SolveGlobalMapper, seed 0, no view-graph calibration, intrinsic updates, depth or semantics. Track IDs use 64-bit integers for NumPy compatibility. Mapping includes database input and synchronized native export. NPZ conversion is excluded.
- **Hardware.** Intel Xeon Platinum 8362 host. Each GPU job used one A100 SXM4 80 GB. Process startup and scoring are outside the timers.

In the recorded runs, we scored the original pose and point arrays saved as NPZ. PyCOLMAP rejected inconsistent observation links in InstantSfM’s binary exports. We checked the exported camera and XYZ fields independently against those arrays. Neither metric uses observation links.

## Reproduce the tables

[Run the three baselines](reference/README.md) · [Render the comparisons](README.md#rebuild-the-tables-and-figures)

Run `python benchmarks/baselines.py` from the repository root to rebuild the tables from the two supplied CSVs. Recomputing the CSVs requires the original solver outputs and timing logs, which are not distributed here.

```bash
python benchmarks/baselines.py --score data/scan runs/scan runs/reference data/scannetpp --output runs > runs/baselines.md
```

The four paths select the prepared ScanNet++ inputs, SpanSfM results, baseline results and original meshes. Each `runs/reference/<scene>/` contains `front/features.json` and a folder per method (`colmap`, `glomap`, `instant`) with `stats.json` and `cloud.npz`. Models use manifest order, `files`, shared `K`, world-to-camera `R` and `t` with NaNs for missing views, and point coordinates `X`.
