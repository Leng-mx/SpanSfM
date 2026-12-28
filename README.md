# SpanSfM

**GPU structure from motion for calibrated photographs.** SpanSfM estimates camera poses and builds a colored point cloud from overlapping photos. It triangulates feature tracks, then reuses the depth estimates from pose refinement to fill gaps between those tracks.

[Quick start](#quick-start) · [Baseline comparisons](#baseline-comparisons) · [Method](docs/method.md) · [All measurements](benchmarks/results/README.md) · [Reproduce](benchmarks/README.md)

![Garden and Kitchen reconstructions with estimated camera paths in capture order](docs/images/paths.webp)

*Garden (185 cameras) and Kitchen (279 cameras) from Mip-NeRF 360. Dots mark estimated camera centers in filename order, from blue to orange. Wireframes show selected views.*

## Quick start

[Build the CUDA kernels](docs/guide.md#build), name undistorted RGB JPEGs in capture order, and supply focal lengths in pixels. No initial poses, point cloud or learned weights are required.

```bash
python -m spansfm photos/ runs/desk --fx 1200 --fy 1198
python tools/explore.py runs/desk -o runs/desk.html
```

Open `runs/desk.html` locally. Drag to orbit the reconstruction, slide the divider to reveal the extra points, or switch to **Photo RGB** to inspect surface detail. [Inspector controls and COLMAP export](docs/guide.md#inspect)

## Baseline comparisons

### Garden and Kitchen

![Matched views of Garden and Kitchen from COLMAP, GLOMAP and SpanSfM](docs/images/views-comparison.webp)

*Garden above, Kitchen below. Each row shares one projection, crop and point size. COLMAP and GLOMAP show sparse landmarks. SpanSfM shows tracks plus depth samples. Each method supplies its own point colors.*

| Scene | Method | Cameras | AUC 1° | AUC 5° | Tracks | Depth points |
|---|---:|---:|---:|---:|---:|---:|
| Garden | COLMAP | 185/185 | 98.56 | 99.71 | 129,332 | 0 |
| Garden | GLOMAP | 185/185 | 98.72 | 99.74 | 126,790 | 0 |
| Garden | SpanSfM | 185/185 | 97.45 | 99.49 | 96,635 | 180,577 |
| Kitchen | COLMAP | 279/279 | 98.38 | 99.68 | 232,973 | 0 |
| Kitchen | GLOMAP | 279/279 | 98.51 | 99.70 | 224,150 | 0 |
| Kitchen | SpanSfM | 279/279 | 92.48 | 98.50 | 79,833 | 60,272 |

All methods used the same photos and fixed intrinsics. [Pose AUC](benchmarks/README.md#metrics) measures agreement with the dataset’s reference cameras. Higher is better. [Pose and point counts](benchmarks/results/views-comparison.csv) · [Reproduce these views](benchmarks/reference/README.md)

### ScanNet++ DSLR

We evaluated four methods on the same **2,673 photographs** with known intrinsics. These five scenes were used during development. We pool camera counts and average scores equally across scenes.

| Output | Registered | AUC 5° ↑ | Points | CD ↓ | F1 at 5 cm ↑ |
|---|---:|---:|---:|---:|---:|
| COLMAP | 2,673/2,673 | **95.36** | 90,797 | 16.93 cm | 66.56% |
| GLOMAP | 2,673/2,673 | 92.95 | 76,672 | 50.50 cm | 51.70% |
| InstantSfM | 2,668/2,673 | 93.37 | 64,078 | 16.10 cm | 62.09% |
| SpanSfM · tracks | 2,673/2,673 | 93.45 | 34,016 | 18.12 cm | 53.66% |
| SpanSfM · full | 2,673/2,673 | 93.45 | 135,001 | **10.88 cm** | **72.24%** |

COLMAP achieved the highest pose AUC. The two SpanSfM rows use the same cameras from the same run. Adding depth samples raised mean recall from **39.04% to 60.06%**. Chamfer distance (CD) sums the two mean nearest-neighbor distances between the predicted points and the laser mesh vertices.

![Point accuracy on all five ScanNet++ scenes for the three baselines and both SpanSfM outputs](docs/images/scan-comparison.webp)

*Teal points lie within 5 cm of a laser mesh vertex. Orange points lie farther away. An outlying camera caused the GLOMAP alignment to contract in the fourth row. All points and cameras remain in the scores.* [Geometry scores by scene](benchmarks/baselines.md#point-clouds)

### Time per ScanNet++ scene

| Method | Front end | Mapping | Total |
|---|---:|---:|---:|
| COLMAP | 647.477 s | 1,749.392 s | 2,396.869 s |
| GLOMAP | 647.477 s | 731.104 s | 1,378.581 s |
| InstantSfM | 647.477 s | 868.166 s | 1,515.643 s |
| SpanSfM | 1.588 s | 2.870 s | 4.458 s |

**Timing differs across pipelines.** All runs shared the host. The baselines used one exhaustive matching pass at full resolution (1,752 px) and timed through model export. COLMAP and GLOMAP ran mapping on CPU. InstantSfM used the GPU. SpanSfM selected pairs, detected features at 448 or 640 px and stopped the clock after GPU synchronization, before export. We report one run per baseline and the median of three after warmup for SpanSfM. [Extraction, matching, hardware and timing boundaries](benchmarks/baselines.md#timing-protocol)

## Does coverage improve at a fixed point count?

![F1 at 5 cm on five ScanNet++ scenes, comparing sparse tracks with two samples of the fused cloud](docs/images/coverage.svg)

Sampling the full cloud down to the sparse point count still improves mean F1 by **9.68 percentage points**. The middle column averages eight draws per scene. All three sets use the same alignment. [Point counts and distances](benchmarks/results/README.md#point-coverage) · [How fusion works](docs/method.md#reusing-the-sweep)

## Registration across 55 scenes

![Flowers and Truck reconstructions with recovered camera paths](docs/images/paths-outdoor.webp)

*Flowers, Mip-NeRF 360, and Truck, Tanks and Temples. SpanSfM registered all 173 and 251 cameras respectively.*

Across Mip-NeRF 360, ETH3D and Tanks and Temples, SpanSfM registered **10,173 of 10,305 cameras**. It registered every image in **36 of 55 scenes**. Mean time was **1.85 s** per scene on a shared A100.

| Scene | Registered | AUC 5° on registered pairs | AUC 5° on all pairs |
|---|---:|---:|---:|
| Botanical Garden | 7 / 30 | 98.23 | 4.74 |
| Exhibition Hall | 68 / 68 | 23.88 | 23.88 |

In Botanical Garden only 21 of 435 pairs survived. In Exhibition Hall every camera registered, but many relative poses were inaccurate. [All scenes and failure cases](benchmarks/results/README.md#pose-robustness) · [Individual runs](benchmarks/results/timings.csv)

[Apache 2.0](LICENSE) · [Data sources and notices](NOTICE)
