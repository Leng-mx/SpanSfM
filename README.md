# SpanSfM

**GPU structure from motion with two sources of 3D points.** From overlapping photos and known intrinsics, SpanSfM estimates camera poses and builds a colored point cloud. You can trace each landmark to its image observations and inspect the evidence behind each depth estimate.

![One view of Garden. Dark feature tracks on the left, depth additions in orange in the middle, and the full cloud in sampled RGB on the right.](docs/images/cover.webp)

*Garden, 185 photographs. Left to right, 96,635 tracked points, 180,577 depth additions in orange, and the combined cloud in photographic color. All three regions share one projection.*

[Build and run](docs/guide.md) · [Inside the reconstruction](docs/method.md) · [Measurements](benchmarks/results/README.md) · [Reproduce](benchmarks/README.md)

## Inspect your own reconstruction

After [building the kernels](docs/guide.md#build), run these commands from the repository root. Use undistorted RGB JPEGs in capture order by filename. Replace the focal lengths with those of your camera in pixels.

```bash
python -m spansfm photos/ runs/desk --fx 1200 --fy 1198
python tools/explore.py runs/desk -o runs/desk.html
```

Open `runs/desk.html` locally. Drag to rotate the cloud, slide the divider to reveal the extra points, or switch to **Photo RGB** to check surface detail. Both halves use the same camera. The [inspector](tools/explore.py) runs offline and can switch between several reconstructions.

## What changes when the cameras stay fixed?

Feature tracks locate corners reliably. Along a thin edge, many positions can look alike. SpanSfM revisits unused feature matches and checks depth estimates from the existing plane sweep against other views. It keeps the cameras fixed through both steps. [Follow one scene through the solver →](docs/method.md)

![F1 at 5 cm on five ScanNet++ scenes. Mean F1 rises from 53.66 percent for sparse tracks to 63.34 percent at matched count and 72.24 percent for the full cloud.](docs/images/coverage.svg)

Does the gain come from storing more points? On five ScanNet++ development scenes, sampling the combined cloud down to the sparse point count still improves mean F1 by **9.68 percentage points**. The middle column averages eight draws per scene. All three sets use the same alignment to laser mesh vertices. [Per-scene distances and recall](benchmarks/results/README.md#point-coverage)

## Where does registration break down?

Across 55 calibrated scenes, SpanSfM registered **10,173 of 10,305 cameras**. Only **36 of 55** scenes registered every image. Two examples show why both registration and pose accuracy matter.

| Scene | Registered | AUC at 5° on registered pairs | AUC at 5° on all pairs |
|---|---:|---:|---:|
| Botanical Garden | 7 / 30 | 98.23 | 4.74 |
| Exhibition Hall | 68 / 68 | 23.88 | 23.88 |

In Botanical Garden only 21 of 435 pairs survived. In Exhibition Hall every camera registered, but many relative poses were inaccurate. [All scenes and failure cases](benchmarks/results/README.md#pose-robustness)

The 55-scene mean was **1.85 s** from manifest read through GPU synchronization on a shared A100. We measured three runs after one warmup and scored each scene's median-time model. [Stage times](benchmarks/results/README.md#latency) · [Individual runs](benchmarks/results/timings.csv)

The [evaluation protocol](benchmarks/README.md#metrics) credits [FlashSfM](https://github.com/harryzhangzhx/FlashSfM) for the scene selection and pose metric. We supply known intrinsics and undistorted images. This difference precludes direct ranking against unknown-intrinsics runs.

[Apache 2.0](LICENSE) · [Data sources and notices](NOTICE)
