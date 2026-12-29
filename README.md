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

We trained [InstantGS](https://github.com/jonggul2/InstantGS) from each SfM reconstruction and evaluated the same **378 held-out views across 13 scenes**. We withheld every eighth image before feature extraction.

[![PSNR, SSIM and LPIPS versus the sum of SfM and InstantGS times. All five inputs use the same trainer.](docs/images/instantgs-comparison.svg)](docs/images/instantgs-comparison.svg)

*Each point averages 13 scenes. Better scores appear higher, with LPIPS decreasing upward. The two SpanSfM inputs nearly overlap.*

| SfM input | Registered | PSNR ↑ | SSIM ↑ | LPIPS ↓ | SfM (s) | GS (s) | Sum (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| COLMAP | 2,601/2,602 | **25.83** | **0.7988** | **0.2338** | 722.79 | 4.52 | 727.30 |
| GLOMAP | 2,602/2,602 | 24.60 | 0.7575 | 0.2767 | 593.72 | 4.73 | 598.45 |
| InstantSfM | 2,601/2,602 | 23.61 | 0.7280 | 0.2944 | 590.61 | 4.95 | 595.56 |
| SpanSfM · tracks | 2,590/2,602 | 24.97 | 0.7524 | 0.2505 | 1.94 | 4.14 | 6.08 |
| SpanSfM · full | 2,590/2,602 | 24.98 | 0.7538 | 0.2470 | 1.94 | 4.35 | 6.29 |

**Timing.** GS includes setup and optimization. The sum combines separately timed stages on shared A100s. The baselines use exhaustive matching. SpanSfM uses selected pairs and reuses one reconstruction for both rows. [Timing protocol](benchmarks/results/instantgs/README.md#timing)

COLMAP leads on all three quality metrics overall. GLOMAP leads on Mip-NeRF 360. On Deep Blending, SpanSfM tracks has the highest PSNR and SSIM, and the full cloud has the lowest LPIPS.

[**Compare by dataset**](benchmarks/results/instantgs/README.md#quality-by-dataset) · [Alignment sensitivity](benchmarks/results/instantgs/README.md#alignment-sensitivity) · [Per-scene CSV](benchmarks/results/instantgs/scenes.csv) · [Excel workbook](benchmarks/results/instantgs/SpanSfM-InstantGS.xlsx)

[![InstantGS renders of Bicycle and Kitchen from COLMAP, GLOMAP, InstantSfM and SpanSfM. Matching detail crops show wheel spokes and the yellow loader’s linkage.](docs/images/instantgs-views.webp)](docs/images/instantgs-views.webp)

*Bicycle and Kitchen, Mip-NeRF 360. Each row shows the same target view. The strips enlarge the outlined regions 3×. SpanSfM uses the full cloud.*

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
