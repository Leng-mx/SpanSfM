# Novel view synthesis with InstantGS

[Excel workbook](SpanSfM-InstantGS.xlsx) · [Overall and dataset scores](summary.csv) · [65 scene results](scenes.csv) · [195 training runs](runs.csv) · [5,670 image scores](per-view.csv)

We varied the SfM input to [InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) and kept the trainer, renderer and evaluation code fixed. The scores reflect both reconstruction quality and how well the estimated cameras align with the held-out trajectory.

## Quality by dataset

[![Five SfM inputs compared on PSNR, SSIM and LPIPS for Mip-NeRF 360, Tanks and Temples, and Deep Blending.](../../../docs/images/instantgs-datasets.svg)](../../../docs/images/instantgs-datasets.svg)

*Farther right is better. Each dataset has its own axis ranges. GLOMAP leads on Mip-NeRF 360, COLMAP on Tanks and Temples, and the two SpanSfM variants split the best scores on Deep Blending.*

Each run averages all test views. We then average the three training seeds per scene and weight each scene equally. Registration counts pool training cameras. PSNR is in dB. LPIPS uses VGG16. **Bold** marks the best quality score within each group. See [timing](#timing) for the stage definitions.

### Overall results

All 13 scenes · 378 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 2,601/2,602 | **25.83** | **0.7988** | **0.2338** | 722.79 | 4.52 | 727.30 |
| GLOMAP | 2,602/2,602 | 24.60 | 0.7575 | 0.2767 | 593.72 | 4.73 | 598.45 |
| InstantSfM | 2,601/2,602 | 23.61 | 0.7280 | 0.2944 | 590.61 | 4.95 | 595.56 |
| SpanSfM · tracks | 2,590/2,602 | 24.97 | 0.7524 | 0.2505 | 1.94 | 4.14 | 6.08 |
| SpanSfM · full | 2,590/2,602 | 24.98 | 0.7538 | 0.2470 | 1.94 | 4.35 | 6.29 |

### Mip-NeRF 360 · 9 scenes · 246 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 1,694/1,694 | 26.47 | 0.7880 | 0.2242 | 737.87 | 5.01 | 742.88 |
| GLOMAP | 1,694/1,694 | **26.67** | **0.8003** | **0.2211** | 624.81 | 5.16 | 629.97 |
| InstantSfM | 1,694/1,694 | 25.95 | 0.7640 | 0.2326 | 507.13 | 5.52 | 512.65 |
| SpanSfM · tracks | 1,683/1,694 | 25.13 | 0.7224 | 0.2514 | 1.95 | 4.24 | 6.20 |
| SpanSfM · full | 1,683/1,694 | 25.16 | 0.7244 | 0.2467 | 1.95 | 4.95 | 6.90 |

### Tanks and Temples · 2 scenes · 70 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 482/482 | **23.43** | **0.8493** | **0.1785** | 806.11 | 3.95 | 810.07 |
| GLOMAP | 482/482 | 14.69 | 0.5242 | 0.4737 | 638.97 | 4.65 | 643.63 |
| InstantSfM | 482/482 | 15.21 | 0.5543 | 0.4586 | 819.89 | 4.63 | 824.51 |
| SpanSfM · tracks | 482/482 | 22.90 | 0.8279 | 0.1914 | 1.79 | 4.36 | 6.15 |
| SpanSfM · full | 482/482 | 22.87 | 0.8282 | 0.1898 | 1.79 | 3.69 | 5.47 |

On Truck, GLOMAP and InstantSfM registered all 219 training cameras but recovered inconsistent camera groups. Their PSNR fell to 7.77 and 8.99 dB, respectively. Both scores count in the two-scene average. See the [alignment check](#alignment-sensitivity).

### Deep Blending · 2 scenes · 62 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 425/426 | 25.36 | 0.7968 | 0.3325 | 571.58 | 2.85 | 574.43 |
| GLOMAP | 426/426 | 25.23 | 0.7982 | 0.3298 | 408.56 | 2.85 | 411.41 |
| InstantSfM | 425/426 | 21.50 | 0.7402 | 0.4083 | 736.95 | 2.72 | 739.67 |
| SpanSfM · tracks | 425/426 | **26.32** | **0.8118** | 0.3056 | 2.04 | 3.48 | 5.52 |
| SpanSfM · full | 425/426 | 26.30 | 0.8116 | **0.3052** | 2.04 | 2.36 | 4.39 |

The gain comes from Dr. Johnson. On Playroom, COLMAP and GLOMAP score higher than both SpanSfM inputs. See [alignment sensitivity](#alignment-sensitivity) for the effect of camera outliers.

### SpanSfM inputs

**Tracks** passes sparse landmarks to InstantGS. **Full** adds depth points from the same reconstruction. The two inputs share the same cameras and training order for each seed. The average number of initial points rises from 46,370 to 95,649. Mean LPIPS fell from 0.2505 to 0.2470, with gains in all 13 scenes. Mean PSNR rose by 0.011 dB.

## Rendered views

### Deep Blending

[![InstantGS renders of Dr. Johnson and Playroom with the same detail crops across COLMAP, GLOMAP, InstantSfM and SpanSfM.](../../../docs/images/instantgs-deep-blending-views.webp)](../../../docs/images/instantgs-deep-blending-views.webp)

*Dr. Johnson uses `IMG_6442.jpg` and Playroom uses `DSC05686.jpg`. Both are the middle held-out view in filename order, rendered with seed 0. All columns use the same 3× crop within each row. The shift visible on Dr. Johnson illustrates the effect of camera alignment.*

### Mip-NeRF 360

[![Bicycle and Kitchen. Four reconstructions rendered by InstantGS with identical crop boxes for every method.](../../../docs/images/instantgs-views.webp)](../../../docs/images/instantgs-views.webp)

*The middle held-out image in filename order, seed 0. Bicycle uses `_DSC8776.JPG` and Kitchen uses `DSCF0792.JPG`. All four columns use the same 3× crop within each row. The final column uses the full SpanSfM cloud.*

## Timing

[![Deep Blending. PSNR, SSIM and LPIPS versus SfM time per scene for five InstantGS inputs.](../../../docs/images/instantgs-deep-blending.svg)](../../../docs/images/instantgs-deep-blending.svg)

*The plot shows Deep Blending only. The two SpanSfM inputs use the same reconstruction, averaging 2.04 s per scene. [View the time and quality plot for all 13 scenes](../../../docs/images/instantgs-comparison.svg).*

### Stage times across all 13 scenes

The table reports seconds per scene on shared NVIDIA A100 GPUs. **GS incl. setup** covers input loading, initialization and the optimization loop. **Sum** adds SfM to GS including setup and excludes evaluation. The loop is counted once.

| SfM input | Features + matching | Mapping | SfM | GS loop | GS incl. setup | Sum |
|:--|--:|--:|--:|--:|--:|--:|
| COLMAP | 288.844 | 433.941 | 722.785 | 3.528 | 4.516 | 727.301 |
| GLOMAP | 288.844 | 304.878 | 593.722 | 3.550 | 4.726 | 598.448 |
| InstantSfM | 288.844 | 301.761 | 590.605 | 3.827 | 4.952 | 595.558 |
| SpanSfM · tracks | 0.639 | 1.301 | 1.940 | 2.850 | 4.144 | 6.085 |
| SpanSfM · full | 0.639 | 1.301 | 1.940 | 3.277 | 4.354 | 6.295 |

The stage measurements come from concurrent jobs with different timing boundaries. They do not establish an isolated end-to-end speedup.

- **COLMAP, GLOMAP and InstantSfM** each include the full cost of the same verified, exhaustive CUDA RootSIFT matches at the prepared resolution. We timed one reconstruction per method and scene. PyCOLMAP 4.2.1 ran incremental and global mapping on eight CPU threads. InstantSfM used the GPU. Mapping includes native output and excludes conversion to the shared array format.
- **SpanSfM** uses its native 448 or 640 px feature width and selected pairs. We reused the [training-only reconstructions](../train-only.csv) from the median run of three after warmup. Timing ends at the synchronized cloud before export. Both rows include depth fusion. The tracks row changes only the input handed to InstantGS.
- **InstantGS** timings are the median across training seeds per scene, averaged over scenes. The optimization loop uses the upstream timer. Backend timing starts before loading the reconstruction and ends after GPU synchronization, before test rendering. Neither includes interpreter startup.

## Evaluation protocol

1. **Split.** Use the [13-scene preparation instructions](../../README.md#thirteen-photo-sequences) with `--holdout`. Sort filenames within each scene and reserve indices 0, 8, 16, … before SfM. This leaves 2,602 training photos and 378 test photos. Each pipeline gets calibrated images without initial poses or a point cloud.
2. **Reconstruct.** Use fixed intrinsics throughout. The three [reference pipelines](../../reference/README.md) share one feature database per scene. InstantSfM uses the [pinned revision and track-ID compatibility patch](../../reference/README.md#instantsfm-environment). Each method trains on the cameras it registers. Center the reconstruction and scale both points and cameras to mean training-camera radius 4.
3. **Train.** Use the [InstantGS default evaluation schedule](https://github.com/jonggul2/InstantGS/blob/e2a14b9df502f1dc5222d28f2b1e26707de389a2/full_eval.py) with seeds 0, 17 and 18. The 1,000-iteration setting performs 999 updates and 3,596 camera visits. Train and Truck use `compact_box_mult=0.7` and `lambda_dssim=1`. Other scenes use 0.25 and 0.65. Image dimensions appear in [scenes.csv](scenes.csv). The seeds vary training only.
4. **Evaluate.** After training, fit one least-squares similarity transform from reference to estimated camera centers using every registered training view. Apply it to all reference test cameras. Render with the original InstantGS renderer and score the byte RGB outputs at the same resolution for every method. We retain all test images and do no per-view pose fitting.

## Alignment sensitivity

An incorrectly placed training camera can shift the entire test trajectory. In a separate seed-0 run for every method and scene, we rendered each trained model twice. Only the global alignment changed. Both fits used training cameras alone.

| SfM input | Standard PSNR | Robust PSNR | Standard SSIM | Robust SSIM | Standard LPIPS | Robust LPIPS |
|:--|--:|--:|--:|--:|--:|--:|
| COLMAP | 25.82 | 26.60 | 0.7987 | 0.8184 | 0.2338 | 0.2213 |
| GLOMAP | 24.60 | 26.09 | 0.7566 | 0.8075 | 0.2767 | 0.2397 |
| InstantSfM | 23.59 | 25.61 | 0.7273 | 0.7836 | 0.2943 | 0.2459 |
| SpanSfM · tracks | 24.97 | 25.85 | 0.7523 | 0.7900 | 0.2507 | 0.2365 |
| SpanSfM · full | 24.96 | 25.85 | 0.7535 | 0.7916 | 0.2471 | 0.2326 |

On Deep Blending, the robust fit changes the ranking. In this separate run, GLOMAP reached 30.05 dB and COLMAP 29.94 dB, compared with 29.38 dB for SpanSfM full. The main results above use every registered training center.

For the robust fit, we sampled 2,048 triples of training centers with random seed 105, skipped degenerate triples and selected the transform with the lowest median residual. We refit four times, keeping centers within three times the current median residual. On Dr. Johnson, COLMAP rose from 20.02 to 29.05 dB with the same trained model. This sensitivity check leaves the main three-seed tables unchanged.

[Per-scene alignment results](alignment-control.csv) · [Alignment averages](alignment-averages.csv)

## Reading the files

- [summary.csv](summary.csv) and [scenes.csv](scenes.csv) report training images (`n`), registered cameras (`reg`), held-out images (`test`), initial points and final Gaussian counts. The `_sd` columns give sample standard deviations over the three training seeds.
- [runs.csv](runs.csv) contains one row per optimization. The time columns map to the timing table in order. [per-view.csv](per-view.csv) identifies every test image by its basename.
- `center_rmse_pct` is the training-center alignment RMSE as a percentage of the RMS radius of the estimated trajectory. In the alignment files, `inliers` counts centers in the final robust fit and `diff_*` means robust minus standard.

[Dataset sources](../../README.md#thirteen-photo-sequences) · [Baseline implementations](../../reference/README.md) · [InstantGS by Jongyoon Kim and Jungdam Won](https://github.com/jonggul2/InstantGS)
