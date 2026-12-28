# From a JPEG folder to an interactive model

[SpanSfM](../README.md) · [Model format](method.md#model-format) · [Public datasets](../benchmarks/README.md)

## Build

Use Linux and a CUDA-capable NVIDIA GPU. Install the CUDA toolkit with `nvcc` and cuSolver, then choose a compatible PyTorch build. Run the commands below from the repository root. The example uses CUDA 12.9.

```bash
sudo apt-get install build-essential cmake libeigen3-dev libjpeg-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
bash build.sh
```

Tested with Ubuntu 24.04, Python 3.13, PyTorch 2.10, NumPy 2.4.2, SciPy 1.15.3 and OpenCV 4.13. Use CMake 3.22 or later and libjpeg-turbo. Build on the target CPU. Set `CUDA_HOME` for a non-default toolkit. To build without a visible GPU, give its compute capability explicitly, for example `CUDA_ARCH=80 bash build.sh` for an A100.

## Capture

Use 7 to 4,096 overlapping RGB JPEGs at a single resolution. Walk around a stationary subject and keep the lens fixed. Pure rotation provides little depth information. Name photos in capture order with zero padding. Apply EXIF rotation and lens undistortion before supplying the images.

The model assumes a shared, centered pinhole camera. Supply `fx` and `fy` at the decoded image resolution in pixels. If both axes use the same focal length, omit `--fy`. On resizing, multiply each focal length by its corresponding dimension ratio.

## Reconstruct

```bash
python -m spansfm photos/ runs/desk --fx 1200 --fy 1198
python verify/model.py runs/desk
python tools/explore.py runs/desk -o runs/desk.html
```

Choose new output paths. The direct folder command prepares a temporary manifest and JPEG links. It leaves the photo directory untouched. No initial poses, point cloud or network weights are required.

| Output | How to use it |
|---|---|
| `cloud.ply` | View the entire cloud, including the depth points, in a PLY reader. |
| `cloud.npz` | Read the camera matrices, point ranges, observations and depth support [in NumPy](method.md#model-format). |
| `stats.json` | Check how many cameras registered, which run was selected and how long each stage took. |
| `desk.html` | Open in a WebGL browser. The generated file embeds point coordinates and RGB values. Share it only if those data can be shared. |

## Inspect

![Garden and Kitchen clouds with their estimated camera paths](images/overview.webp)

*Camera centers follow input order from dark ink to orange. Wireframes show selected cameras.*

Slide the divider to compare tracked landmarks on the left with the full cloud on the right. Use the arrow keys with the divider focused, or press Home and End for the two extremes. Drag elsewhere to orbit. Scroll or pinch to zoom.

**By source** shades track points dark and added depth samples orange. **Photo RGB** displays the observed colors. Counts refer to the entire reconstruction. The initial view crops distant points around the camera rig. Toggle **Outer points** and zoom out to inspect them, including outliers.

Pass multiple folders to compare scenes in one local file.

```bash
python tools/explore.py runs/views/garden runs/views/kitchen -o runs/two-scenes.html
```

## Export to COLMAP

For a persistent scene with linked JPEGs and a shared camera manifest, prepare the folder explicitly. Use `--copy` to copy the photos instead.

```bash
python tools/photos.py photos/ data/desk --fx 1200 --fy 1198
python -m spansfm data/desk runs/desk-export
python tools/export_colmap.py runs/desk-export/cloud.npz data/desk/sparse/0
```

The text model includes registered cameras and observed landmarks. The PLY retains depth samples without observation tracks. Export is independent of pose evaluation.

## Practical limits

The first visible GPU holds the image pyramid. The decoded batch also occupies pinned host memory. Use `CUDA_VISIBLE_DEVICES` to select a device, process scenes serially and check available memory for large inputs. The maximum accepted frame count does not guarantee that the batch fits.

When coverage is poor, inspect registration first. Unregistered cameras carry NaNs. If fewer than seven cameras register before the depth stage, SpanSfM keeps the sparse component. A scene with no viable seed or too few tracks for adjustment can fail before producing a model.

## Check the installation

```bash
python -m unittest discover -s verify -v
python -m unittest discover -s benchmarks -v
```

These tests run on the CPU. A complete reconstruction requires CUDA. See the [benchmark instructions](../benchmarks/README.md) for timing, measurements and figure regeneration.
