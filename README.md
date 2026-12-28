# SpanSfM

**GPU structure from motion for calibrated photo sequences.** Give SpanSfM overlapping photographs and a shared pinhole camera. It estimates camera poses, triangulates feature tracks and fuses depth estimates into a colored point cloud. No input poses, point cloud or learned weights are required.

[Install](#install) · [Run on your photos](#run-on-your-photos) · [Method](docs/method.md) · [Benchmarks](benchmarks/README.md) · [Per-scene results](benchmarks/results/README.md)

![Reconstructed camera paths above the Garden and Kitchen point clouds](docs/images/overview.webp)

*Garden and Kitchen, Mip-NeRF 360. Camera frustums follow input order from cyan to orange.*

## Results

### Camera poses

The 55-scene suite uses the scene lists and relative-pose AUC convention of [FlashSfM](https://github.com/harryzhangzhx/FlashSfM). **SpanSfM uses known intrinsics and undistorted images.** Camera calibration, resolution and hardware differ from the unknown-intrinsics experiments in that project. All values below come from SpanSfM runs.

| Dataset | Scenes | Registered | AUC 1° ↑ | AUC 3° ↑ | AUC 5° ↑ | Seconds / scene ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Mip-NeRF 360 | 9 | 1,935/1,940 | 88.60 | 94.84 | 96.40 | 2.17 |
| ETH3D DSLR | 25 | 796/898 | 52.80 | 60.75 | 62.91 | 1.03 |
| Tanks and Temples | 21 | 7,442/7,467 | 78.34 | 86.91 | 88.83 | 2.69 |
| **All scenes** | 55 | 10,173/10,305 | 68.41 | 76.32 | 78.29 | 1.85 |

ETH3D accounts for 102 of the 132 unregistered photos. On [Meadow](benchmarks/results/eth3d.csv), only 5 of 15 cameras registered and AUC at 5° was zero. Each missing camera scores zero on every affected pair. AUC and time are averaged over scenes. Timing starts before reading the image manifest and ends with the synchronized in-memory model. It includes JPEG decoding, feature extraction, matching, pose solving and cloud fusion. Preparation, process startup, saving and scoring are excluded.

One shared A100-SXM4-80GB, one warmup per scene, then three timed runs. We score the model from the median-time run of each scene. [Stage breakdown](benchmarks/results/README.md) · [Raw timings](benchmarks/results/timings.csv)

The separate [13-scene photo set](benchmarks/results/views.csv) covers Mip-NeRF 360, two Tanks and Temples scenes and two Deep Blending scenes. SpanSfM registered **2,974 / 2,980** cameras in **2.15 s** per scene on average. With every eighth image held out, it registered [2,590 / 2,602 training views](benchmarks/results/train-only.csv) in **1.94 s**. These are pose experiments. No view synthesis model is trained.

### Point coverage

![Sparse tracks on the left and the full reconstruction on the right for Garden and Kitchen](docs/images/fusion.webp)

*Left to right, observed feature tracks and the same reconstruction with depth fusion. Each row uses a fixed viewpoint and point size.*

On five [ScanNet++ DSLR scenes](benchmarks/results/scannetpp.csv) used during development, all **2,673** cameras registered. We aligned the cameras once per scene and held that alignment fixed across the three point sets.

| Point set | Mean points | Point → mesh ↓ | Mesh → point ↓ | F1 at 5 cm ↑ |
|---|---:|---:|---:|---:|
| Observed tracks | 34,016 | 4.60 cm | 13.51 cm | 53.66% |
| Fused, sampled to the same count | 34,016 | 2.85 cm | 10.49 cm | 63.34% |
| Full reconstruction | 135,001 | 2.86 cm | 8.03 cm | 72.24% |

Distances use nearest laser mesh vertices. The matched-count row averages eight uniform samples per scene. [Geometry measurements](benchmarks/results/geometry.csv) · [How fusion works](docs/method.md)

## Install

Use Linux, an NVIDIA GPU, the CUDA toolkit with `nvcc` and cuSolver, and a matching CUDA build of PyTorch. Build on the machine that will run the solver. The host code targets the local CPU.

```bash
sudo apt-get install build-essential cmake libeigen3-dev libjpeg-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
bash build.sh
```

Tested with Ubuntu 24.04, Python 3.13, CUDA 12.9, PyTorch 2.10, NumPy 2.4.2, SciPy 1.15.3 and OpenCV 4.13. CMake 3.22 or newer and libjpeg-turbo are required. Set `CUDA_HOME` for a non-default toolkit, or `CUDA_ARCH=80` to build for an A100 without a visible GPU.

## Run on your photos

Use at least seven undistorted, same-size RGB JPEGs. Keep the lens fixed and order filenames by capture time, for example `0001.jpg`, `0002.jpg`. The principal point is assumed to be at the image centre. Replace the example focal lengths with **pixel** values at the supplied resolution.

```bash
python tools/photos.py /path/to/jpegs data/my-scene --fx 1200 --fy 1200
python -m spansfm data/my-scene runs/my-scene
python verify/model.py runs/my-scene
```

Open `runs/my-scene/cloud.ply` in a point-cloud viewer. The [model file](docs/method.md#model-format) contains intrinsics, world-to-camera poses, tracks and depth support. `stats.json` records registration and timing. Output directories must be new.

To export a COLMAP text model alongside the input images, run

```bash
python tools/export_colmap.py runs/my-scene/cloud.npz data/my-scene/sparse/0
```

Only observed tracks are exported to COLMAP. Depth-fused points remain in the PLY and NPZ.

**Limits.** The solver is designed for overlapping sequences with parallax. Sparse, unordered photos or repeated textures can leave a partial map. Check the registration count. The RGB pyramid is resident on the first visible GPU and the decoded batch occupies pinned host memory. Larger sequences need more of both. Use `CUDA_VISIBLE_DEVICES` to select a device and process scenes serially.

## Reproduce

Follow the [dataset instructions](benchmarks/README.md) for download links, calibration, splits and evaluation. The following commands run the CPU metric tests and regenerate the figures from saved models.

```bash
python -m pip install -r benchmarks/requirements.txt
python -m unittest discover -s benchmarks -v
python tools/render.py runs/views docs/images
python tools/render.py runs docs/images --gallery
```

## Layout

| Path | Contents |
|---|---|
| [spansfm/](spansfm/) | Pipeline, camera registration, bundle adjustment, depth and track fusion |
| [csrc/](csrc/) | C++ and CUDA kernels built by CMake |
| [tools/](tools/) | Photo and dataset preparation, COLMAP export, figure rendering |
| [benchmarks/](benchmarks/) | Evaluation protocols, tests, measurements and reports |

## Acknowledgements and license

Thanks to the authors of [FlashSfM](https://github.com/harryzhangzhx/FlashSfM) for the benchmark design and to the [dataset maintainers](benchmarks/README.md) for the public data. Code is distributed under [Apache 2.0](LICENSE). Dataset and dependency terms are separate. See [NOTICE](NOTICE).
