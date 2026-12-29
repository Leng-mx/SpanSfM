<h1 align="center"><img src="docs/images/mark.svg" width="46" alt=""> SpanSfM</h1>

<p align="center">
  <strong>GPU Structure from Motion for Calibrated Photographs</strong>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Results</a> &nbsp;·&nbsp;
  <a href="#novel-views-with-instantgs">InstantGS</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="docs/images/scenes-stills.webp">
    <picture>
      <source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset="docs/images/garden-mobile.webp">
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/garden.webp">
      <source media="(max-width: 600px)" srcset="docs/images/scenes-mobile.webp">
      <img src="docs/images/scenes.webp" width="100%" alt="Garden, Kitchen, Flowers, Bonsai, Truck and Counter. Each reconstruction is paired with a view of one feature track. Open all six stills.">
    </picture>
  </a>
</p>

**SpanSfM** recovers camera poses and a colored point cloud from overlapping photos and known intrinsics. In each scene above, gold rays connect one 3D point to the cameras that observed it.

## Quick start

[Build SpanSfM](docs/guide.md#build) on Linux with an NVIDIA GPU, the CUDA toolkit and PyTorch. No pretrained weights or initial poses are required.

<details>
<summary><strong>Ubuntu setup · CUDA 12.9</strong></summary>

```bash
git clone https://github.com/Leng-mx/SpanSfM.git
cd SpanSfM
sudo apt-get install build-essential cmake libeigen3-dev libjpeg-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
bash build.sh
```

</details>

Put undistorted RGB JPEGs in `photos/`, named in capture order. Use one resolution and a shared, centered pinhole camera. Replace the example focal lengths with yours in pixels.

```bash
python -m spansfm photos/ runs/desk --fx 1200 --fy 1198
python tools/explore.py runs/desk -o runs/desk.html
```

Open **`runs/desk.html`** in a browser. Drag to orbit the scene and move the divider to compare feature tracks with the full cloud. The viewer works offline.

[Capture guide](docs/guide.md#capture) · [Output files](docs/guide.md#reconstruct) · [COLMAP export](docs/guide.md#export-to-colmap)

## Method

**One plane sweep serves both pose refinement and point recovery.** A patch on the table rim below can be hard to match precisely along the edge, yet several views can still agree on its depth.

![Garden from one viewpoint. Sparse tracks appear on the left, added depth samples in orange in the middle, and the combined cloud in color on the right.](docs/images/cover.webp)

*Garden. Depth fusion adds 180,577 points (orange) to 96,635 sparse landmarks (dark blue). The right side shows the combined cloud in color.*

1. **Register cameras.** SpanSfM links SIFT matches into tracks and adds cameras incrementally. Bundle adjustment jointly refines camera poses and 3D landmarks.
2. **Refine poses.** A GPU plane sweep tests 64 depths per grid location. The strongest candidates guide patch matching for pose refinement. SpanSfM keeps the full grid for fusion.
3. **Fill gaps.** With poses fixed, SpanSfM triangulates unused matches and checks depth candidates against up to 24 additional views. If the depths agree across different viewing angles, it refines each point along its original viewing ray.

[Derivation](docs/method.md) · [Pipeline](spansfm/pipeline.py) · [CUDA kernel](csrc/cloud/consensus.cu)

## Benchmarks

[Evaluation protocol](benchmarks/README.md) · [All measurements](benchmarks/results/README.md) · [Baseline setup](benchmarks/reference/README.md)

### Registration across 55 scenes

![Estimated camera paths and colored point clouds for Flowers and Truck](docs/images/paths-outdoor.webp)

*Flowers (left) and Truck (right). Each dot marks a recovered camera center. Colors follow filename order.*

| Dataset | Complete | Registered | AUC @ 5° ↑ | Time / scene ↓ |
|:--|--:|--:|--:|--:|
| Mip-NeRF 360 | 7/9 | 1,935/1,940 | 96.40 | 2.17 s |
| ETH3D DSLR | 10/25 | 796/898 | 62.91 | 1.03 s |
| Tanks and Temples | 19/21 | 7,442/7,467 | 88.83 | 2.69 s |
| **All 55 scenes** | **36/55** | **10,173/10,305** | **78.29** | **1.85 s** |

A scene is complete when every view registers. Missing cameras score zero on all affected pairs. We time each scene from manifest loading through GPU synchronization on a shared A100.

[Per-scene scores](benchmarks/results/README.md#pose-robustness) · [Timings](benchmarks/results/README.md#latency)

### <a id="baseline-comparisons"></a><a id="garden-and-kitchen"></a>Mip-NeRF 360

![COLMAP, GLOMAP and SpanSfM point clouds from the same viewpoint on Garden and Kitchen](docs/images/views-comparison.webp)

*Garden (top) and Kitchen (bottom). Each row uses the same projection, crop and point size. COLMAP and GLOMAP show sparse landmarks. SpanSfM includes depth samples.*

<details>
<summary><strong>Camera accuracy and point counts</strong> · Garden and Kitchen</summary>

| Scene | Method | Cameras | AUC 1° | AUC 5° | Tracks | Depth points |
|---|---:|---:|---:|---:|---:|---:|
| Garden | COLMAP | 185/185 | 98.56 | 99.71 | 129,332 | 0 |
| Garden | GLOMAP | 185/185 | 98.72 | 99.74 | 126,790 | 0 |
| Garden | SpanSfM | 185/185 | 97.45 | 99.49 | 96,635 | 180,577 |
| Kitchen | COLMAP | 279/279 | 98.38 | 99.68 | 232,973 | 0 |
| Kitchen | GLOMAP | 279/279 | 98.51 | 99.70 | 224,150 | 0 |
| Kitchen | SpanSfM | 279/279 | 92.48 | 98.50 | 79,833 | 60,272 |

[Camera paths](docs/images/paths.webp) · [Results CSV](benchmarks/results/views-comparison.csv) · [Reproduce](benchmarks/reference/README.md#mip-nerf-360)

</details>

### Novel views with InstantGS

We trained [InstantGS](https://github.com/jonggul2/InstantGS) from each SfM reconstruction. We held out every eighth image before feature extraction and evaluated the same **378 views across 13 scenes**. Each dataset average gives equal weight to its scenes.

[![Deep Blending. PSNR, SSIM and LPIPS versus SfM time per scene for five InstantGS inputs.](docs/images/instantgs-deep-blending.svg)](docs/images/instantgs-deep-blending.svg)

*We highlight Deep Blending, where the two SpanSfM variants lead on all three metrics under [standard alignment](benchmarks/results/instantgs/README.md#evaluation-protocol). Each point averages Dr. Johnson and Playroom. The horizontal axis shows SfM time alone. LPIPS decreases upward.*

#### Deep Blending · 2 scenes · 62 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 425/426 | 25.36 | 0.7968 | 0.3325 | 571.58 | 2.85 | 574.43 |
| GLOMAP | 426/426 | 25.23 | 0.7982 | 0.3298 | 408.56 | 2.85 | 411.41 |
| InstantSfM | 425/426 | 21.50 | 0.7402 | 0.4083 | 736.95 | 2.72 | 739.67 |
| SpanSfM · tracks | 425/426 | **26.32** | **0.8118** | 0.3056 | 2.04 | 3.48 | 5.52 |
| SpanSfM · full | 425/426 | 26.30 | 0.8116 | **0.3052** | 2.04 | 2.36 | 4.39 |

SpanSfM leads on Dr. Johnson. COLMAP and GLOMAP score higher on Playroom. The ranking changes with [robust camera alignment](benchmarks/results/instantgs/README.md#alignment-sensitivity).

#### Mip-NeRF 360 · 9 scenes · 246 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 1,694/1,694 | 26.47 | 0.7880 | 0.2242 | 737.87 | 5.01 | 742.88 |
| GLOMAP | 1,694/1,694 | **26.67** | **0.8003** | **0.2211** | 624.81 | 5.16 | 629.97 |
| InstantSfM | 1,694/1,694 | 25.95 | 0.7640 | 0.2326 | 507.13 | 5.52 | 512.65 |
| SpanSfM · tracks | 1,683/1,694 | 25.13 | 0.7224 | 0.2514 | 1.95 | 4.24 | 6.20 |
| SpanSfM · full | 1,683/1,694 | 25.16 | 0.7244 | 0.2467 | 1.95 | 4.95 | 6.90 |

#### Tanks and Temples · 2 scenes · 70 test views

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 482/482 | **23.43** | **0.8493** | **0.1785** | 806.11 | 3.95 | 810.07 |
| GLOMAP | 482/482 | 14.69 | 0.5242 | 0.4737 | 638.97 | 4.65 | 643.63 |
| InstantSfM | 482/482 | 15.21 | 0.5543 | 0.4586 | 819.89 | 4.63 | 824.51 |
| SpanSfM · tracks | 482/482 | 22.90 | 0.8279 | 0.1914 | 1.79 | 4.36 | 6.15 |
| SpanSfM · full | 482/482 | 22.87 | 0.8282 | 0.1898 | 1.79 | 3.69 | 5.47 |

**Timing.** SfM includes features, matching and mapping. GS includes setup and optimization. The sum combines separately timed stages on shared A100s. The baselines use exhaustive matching. SpanSfM uses selected pairs and shares one reconstruction across both rows. [Timing protocol](benchmarks/results/instantgs/README.md#timing)

COLMAP leads on all three quality metrics across the 13 scenes. [Overall results](benchmarks/results/instantgs/README.md#overall-results) · [Dataset comparison](benchmarks/results/instantgs/README.md#quality-by-dataset) · [Per-scene CSV](benchmarks/results/instantgs/scenes.csv) · [Excel workbook](benchmarks/results/instantgs/SpanSfM-InstantGS.xlsx)

[![InstantGS renders of Dr. Johnson and Playroom with the same detail crops across COLMAP, GLOMAP, InstantSfM and SpanSfM.](docs/images/instantgs-deep-blending-views.webp)](docs/images/instantgs-deep-blending-views.webp)

*Deep Blending. Dr. Johnson (top) and Playroom (bottom). The strips enlarge the same region 3× across methods. SpanSfM uses the full cloud.*

### ScanNet++ DSLR

All four methods used the same 2,673 calibrated photos from five development scenes. Both SpanSfM rows use the same poses. We pool camera counts and average other metrics across scenes. CD denotes Chamfer distance.

| Method | Registered | AUC @ 5° ↑ | Points | CD ↓ | F1 @ 5 cm ↑ |
|:--|--:|--:|--:|--:|--:|
| COLMAP | 2,673/2,673 | **95.36** | 90,797 | 16.93 cm | 66.56% |
| GLOMAP | 2,673/2,673 | 92.95 | 76,672 | 50.50 cm | 51.70% |
| InstantSfM | 2,668/2,673 | 93.37 | 64,078 | 16.10 cm | 62.09% |
| SpanSfM · tracks | 2,673/2,673 | 93.45 | 34,016 | 18.12 cm | 53.66% |
| SpanSfM · full | 2,673/2,673 | 93.45 | 135,001 | **10.88 cm** | **72.24%** |

![Five ScanNet++ scenes aligned by camera centers. Predicted points are colored by their distance to the nearest scan vertex.](docs/images/scan-comparison.webp)

*An outlying camera shrank GLOMAP’s reconstruction of the amber bathroom during alignment. We show that cloud at 200× magnification. Colors and scores use the original alignment.*

#### Time per ScanNet++ scene

| Method | Front end | Mapping | Total |
|---|---:|---:|---:|
| COLMAP | 647.477 s | 1,749.392 s | 2,396.869 s |
| GLOMAP | 647.477 s | 731.104 s | 1,378.581 s |
| InstantSfM | 647.477 s | 868.166 s | 1,515.643 s |
| SpanSfM | 1.588 s | 2.870 s | 4.458 s |

The three baselines share exhaustive matching at 1,752 px and include model export. SpanSfM extracts features at 448 or 640 px, matches selected pairs and stops timing before export. On a shared host, we timed each baseline once per scene and took the median of three runs after warmup for SpanSfM.

[Metric definitions](benchmarks/README.md#metrics) · [Geometry scores](benchmarks/baselines.md#point-clouds) · [Timing protocol](benchmarks/baselines.md#timing-protocol)

## Acknowledgements

We thank the authors and contributors of these projects for sharing their work.

| Project | Role in our evaluation |
|:--|:--|
| [COLMAP](https://github.com/colmap/colmap) | Feature extraction, matching and incremental SfM baseline |
| [GLOMAP](https://github.com/colmap/glomap) | Global SfM baseline via PyCOLMAP |
| [InstantSfM](https://github.com/cre185/InstantSfM) | GPU-accelerated global SfM baseline |
| [InstantGS](https://github.com/jonggul2/InstantGS) | Gaussian splatting training and rendering for held-out views |

## Citation

```bibtex
@misc{spansfm2026,
  author       = {{SpanSfM contributors}},
  title        = {{SpanSfM}},
  year         = {2026},
  howpublished = {\url{https://github.com/Leng-mx/SpanSfM}},
  note         = {Computer software}
}
```

[CITATION.cff](CITATION.cff) · [Apache 2.0](LICENSE) · [Data sources and notices](NOTICE)
