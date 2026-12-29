# Reproduce the measurements

[Baseline comparison](baselines.md) · [Per-scene results](results/README.md) · [Raw timings](results/timings.csv) · [Geometry](results/geometry.csv)

![Reconstructed camera paths and colored point clouds for four benchmark sequences](../docs/images/gallery.webp)

*Top, ETH3D Facade and Statue. Bottom, Tanks and Temples Lighthouse and Horse. Colors on the camera path follow filename order. Only registered views are shown.*

Run all commands from the repository root after [building SpanSfM](../docs/guide.md#build). Install evaluation dependencies with `python -m pip install -r benchmarks/requirements.txt`. Supply undistorted photos and known pinhole intrinsics. The solver gets only `<scene>/images/` and `<scene>/input.json`. Reference poses live in a separate `gt/` directory and are loaded only for scoring.

## Choose an experiment

| Experiment | Inputs | Output |
|---|---|---|
| Calibrated baselines | Five ScanNet++ scenes and [baseline runners](reference/README.md) | [Poses, geometry and stage times](baselines.md) |
| Depth fusion at equal point counts | Five [ScanNet++ DSLR](#scannet-dslr) scenes with laser meshes | F1, precision, recall and both directions of point distance |
| Camera registration | Nine Mip-NeRF 360 scenes from [the 13-scene set](#thirteen-photo-sequences), [ETH3D](#eth3d-dslr) and [Tanks and Temples](#tanks-and-temples) | Camera counts, relative pose AUC and elapsed time |
| Novel view synthesis | [InstantGS with five SfM inputs](results/instantgs/README.md) | PSNR, SSIM, LPIPS and stage times across 13 scenes |
| Held-out views | [Thirteen scenes](#thirteen-photo-sequences), all images and training subset | Two pose tables with identical scene names |

## Thirteen photo sequences

Extract [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) ([main](https://storage.googleapis.com/gresearch/refraw360/360_v2.zip), [extra scenes](https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip)) and the [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) [Tanks and Temples and Deep Blending archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) under `data/raw/`. Keep the COLMAP calibration and poses in each scene's `sparse/0/` or `sparse/` directory.

| Dataset | Scene directories under `data/raw/` | Image directory | Frames |
|---|---|---|---:|
| Mip-NeRF 360 outdoors | bicycle, flowers, garden, stump, treehill | `images_4` | 818 |
| Mip-NeRF 360 indoors | room, counter, kitchen, bonsai | `images_2` | 1,122 |
| Tanks and Temples | `tandt/train`, `tandt/truck` | `images` | 552 |
| Deep Blending | `db/drjohnson`, `db/playroom` | `images` | 488 |

```bash
python tools/prepare.py data/raw data/views
python -m spansfm data/views runs/views --batch --warmup --runs 3
python benchmarks/evaluate.py data/views runs/views --csv runs/views.csv
```

Use an empty output path for each run. Add `--scenes flowers garden` to the preparation command for a subset. JPEGs are linked by default. Add `--copy` to isolate them. Images retain their original bytes and dimensions. Focal lengths are scaled on each axis from calibration dimensions to decoded image dimensions. Pixel centres start at (0, 0).

Pose evaluation uses all 2,980 frames in filename order. To reproduce the training split, exclude indices 0, 8, 16, … in every scene. This withholds 378 views for [InstantGS evaluation](results/instantgs/README.md#evaluation-protocol). Reconstruction and pose scoring use the remaining 2,602 views.

```bash
python tools/prepare.py data/raw data/train-only --holdout
python -m spansfm data/train-only runs/train-only --batch --warmup --runs 3
python benchmarks/evaluate.py data/train-only runs/train-only --csv runs/train-only.csv
```

## ScanNet++ DSLR

Obtain [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation) under the [dataset terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf). Use `<scene>/dslr/resized_undistorted_images/` and `<scene>/dslr/nerfstudio/transforms_undistorted.json`. Each scene contributes every DSLR view, including the official test split and flagged frames.

```bash
python tools/prepare.py data/scannetpp data/scan --dataset scannetpp
python -m spansfm data/scan runs/scan --batch --warmup --runs 3
python benchmarks/evaluate.py data/scan runs/scan --csv runs/scannetpp.csv
python benchmarks/geometry.py data/scan runs/scan data/scannetpp --csv runs/geometry.csv
```

The five sequences contain 2,673 views at 1752 × 1168. Figures and tables use descriptive room names. Input folders and CSVs use the ScanNet++ IDs.

| Room | ScanNet++ ID | Views |
|:--|:--|--:|
| Workshop | `00777c41d4` | 261 |
| Bedroom | `00a231a370` | 795 |
| White bathroom | `0f69aefe3d` | 831 |
| Amber bathroom | `8c3169b088` | 430 |
| Kitchen | `ff17657f71` | 356 |

The evaluation uses the same pose AUC as on the 13 sequences. The translation-direction error also applies to short baselines.

Geometry scoring also needs `<scene>/scans/mesh_aligned_0.05.ply`. [geometry.py](geometry.py) aligns the reconstruction by registered camera centres and measures nearest-neighbour distances to mesh vertices in both directions. Chamfer distance is the sum of the two mean distances, in metres. The script reports sparse tracks, the full fused cloud and eight random subsets of that cloud averaged at the sparse point count. Precision, recall and F1 use a 5 cm threshold.

![F1 at 5 cm for sparse tracks, a sample of the fused cloud with the same number of points, and the full cloud](../docs/images/coverage.svg)

[Per-scene coverage and distances](results/README.md#point-coverage) · [Depth fusion](../docs/method.md#reusing-the-sweep)

## Metrics

For each unordered image pair, use the larger of the relative rotation error and the translation-direction error, in degrees. At threshold *t*, AUC equals 100 times the mean of `max(0, 1 − error/t)`. We report thresholds of 1°, 3°, 5° and 10°. A missing camera earns zero credit on every affected pair. We assign zero AUC if fewer than four cameras register. Registration counts finite output poses. The scorer matches by filename stem and rejects unexpected or duplicate views.

We supply calibration for every scene. Only the nine Mip-NeRF 360 scenes from the 13-sequence set enter the 55-scene pose summary. Truck and Train also appear in the larger Tanks and Temples suite.

With the commands above, the solver warms up on each scene and exports the median-time reconstruction from three subsequent runs. Each CSV pairs quality and stage times from that reconstruction. It includes the decoded width and height, feature detection width, and separate counts for observed tracks and depth-fused points. Reading JPEGs and computing features are included. Dataset conversion, output serialization and evaluation are outside this timing. Average metrics across scenes with equal scene weights. Sum registered and total frames to compute overall registration.

## ETH3D DSLR

[prepare_calibrated.py](prepare_calibrated.py) uses PyCOLMAP 4.2.1 for offline conversion. It crops around each optical axis to a shared angular field of view, then resamples to a common centred pinhole grid. Rotations and translations remain unchanged. The ETH3D input covers 454 training views and 444 test views. The evaluator uses the PyCOLMAP world-to-camera matrices as loaded. Rounding in the text quaternions can move rotation determinants a few parts per million from 1.

Extract the [ETH3D DSLR](https://www.eth3d.net/datasets) undistorted [training](https://eth3d.ethz.ch/data/multi_view_training_dslr_undistorted.7z) and [test](https://eth3d.ethz.ch/data/multi_view_test_dslr_undistorted.7z) archives under `data/eth3d/`, preserving `<scene>/images/` and `<scene>/dslr_calibration_undistorted/`. The default long edge is 3,200 pixels. This calibrated crop changes the field of view compared with resizing the entire photograph. Across all 25 sequences the common crop preserves at least 98.3% of each original image area. Depth fusion needs at least seven registered cameras. When fewer register, the solver retains the sparse component and the score includes all missing cameras.

```bash
mkdir -p data/eth3d
for split in training test
do
    curl -fL -C - "https://eth3d.ethz.ch/data/multi_view_${split}_dslr_undistorted.7z" -o "data/eth3d/${split}.7z"
done
sha256sum -c <<'EOF'
0bc3e337626fb37397e6b12af36dc96a18fed6c88872f775aacd589f80e0f941  data/eth3d/training.7z
1b2260a558ca67bdf32b091c831241916edb810ff6077252bddcd06bfeaa18e6  data/eth3d/test.7z
EOF
7z x data/eth3d/training.7z -odata/eth3d
7z x data/eth3d/test.7z -odata/eth3d
python benchmarks/prepare_calibrated.py data/eth3d data/eth-ready
python -m spansfm data/eth-ready runs/eth3d --batch --warmup --runs 3
python benchmarks/evaluate.py data/eth-ready runs/eth3d --csv runs/eth3d.csv
```

## Tanks and Temples

Use the [NerfBaselines half-resolution release](https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/tree/main/tanksandtemples) with undistorted cameras. The 21 archives total about 4.16 GB. Keep each scene's `sparse/{images.bin,cameras.bin}` and `images_2/` folders together. We checked the SHA-256 hashes of all 42 camera and pose files against [FastMap's references](https://huggingface.co/datasets/whc/fastmap_sfm/tree/d8253c18abfd0fd73d95ec089d3f7ecdb0df2bf7/ground_truths). All matched.

This suite runs all 7,467 views with known calibration. Our pipeline computes features and matches directly from the JPEGs and uses no published feature database.

```bash
mkdir -p data/tnt
revision=6a638951a007c8b47eb8a0301d48b04d18e955cf
for scene in barn caterpillar church courthouse ignatius meetingroom truck \
             family francis horse lighthouse m60 panther playground train \
             auditorium ballroom courtroom museum palace temple
do
    archive="${scene}_2down.tar.gz"
    curl -fL -C - "https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/$revision/tanksandtemples/$archive" -o "data/tnt/$archive"
    tar -xzf "data/tnt/$archive" -C data/tnt
done
python benchmarks/prepare_tanks.py data/tnt data/tnt-ready
python -m spansfm data/tnt-ready runs/tnt --batch --warmup --runs 3
python benchmarks/evaluate.py data/tnt-ready runs/tnt --csv runs/tnt.csv
```

[prepare_tanks.py](prepare_tanks.py) follows [NerfBaselines](https://github.com/nerfbaselines/nerfbaselines/blob/main/nerfbaselines/datasets/tanksandtemples.py) in scaling intrinsics separately for each axis, including odd sensor dimensions. JPEGs are linked in filename order. Use `--copy` for independent copies and `--scenes tnt_trng_Truck` for a subset.

| Folder prefix | Scene suffixes | Views |
|---|---|---:|
| `tnt_trng_` | Barn, Caterpillar, Church, Courthouse, Ignatius, Meetingroom, Truck | 3,291 |
| `tnt_intrmdt_` | Family, Francis, Horse, Lighthouse, M60, Panther, Playground, Train | 2,149 |
| `tnt_advn_` | Auditorium, Ballroom, Courtroom, Museum, Palace, Temple | 2,027 |

## Rebuild the tables and figures

With all five pose CSVs and `runs/geometry.csv` in place, verify each selected run against its timing records and write `runs/timings.csv` alongside the report.

```bash
python benchmarks/report.py runs --collect runs > runs/README.md
```

The [published tables](results/README.md) and coverage chart can also be regenerated from the small CSVs alone.

```bash
python benchmarks/report.py > measurements.md
python benchmarks/baselines.py > scan-comparison.md
python benchmarks/baselines.py --views > views-comparison.md
python benchmarks/coverage_plot.py benchmarks/results/geometry.csv docs/images/coverage.svg
```

To render the cover, the example clouds and the offline inspector from your reconstructed models, use

```bash
python tools/render.py runs/views docs/images --inspector runs/inspector.html
python tools/trajectories.py runs/views docs/images
python tools/teaser.py runs/views docs/images
python tools/render.py runs docs/images --gallery
```

The figure scripts render RGB and geometric evidence from the measured point clouds. The cover uses three bands of one Garden view. The inspector opens with a tighter spatial crop and allows the outer points to be revealed. The numbers always refer to the original reconstruction.

The README carousel alternates outdoor and indoor scenes. Both panels share one moving viewpoint. The first shows the full cloud in RGB. The second uses brighter cyan for longer tracks, on a logarithmic scale from 2 to 20 observations. Gold rays connect one landmark to every camera that observed it.

Each scene needs `cloud.npz` and `stats.json` from the same run. Captions report the original point count before cropping. The landmark IDs in [teaser.py](../tools/teaser.py) refer to the published runs. For new runs, choose a visible sparse landmark in each scene and update its ID in `SCENES`.

The carousel and both comparison figures use the [Lato](https://fonts.google.com/specimen/Lato) Regular and Bold fonts. After preparing the [reference outputs](reference/README.md), render the comparisons with

```bash
python tools/compare_views.py runs/views runs/compare docs/images/views-comparison.webp
python benchmarks/compare_clouds.py data/scan runs/scan runs/reference data/scannetpp docs/images/scan-comparison.webp
```

The Kitchen matching job for COLMAP and GLOMAP stopped after 32 of 36 blocks. We resumed matching from a copy of the database and verified that all 38,781 image pairs had entries in the matches and two-view geometry tables. The two Mip-NeRF 360 examples report only camera poses and point counts. All timing comparisons use the five complete ScanNet++ runs.

The Garden and Kitchen panels align each baseline to the SpanSfM camera centres. Every reconstruction keeps its own point colours. The ScanNet++ panels use the same alignment as the point metrics and colour each predicted point by its distance to the nearest laser mesh vertex. Each row shares one camera, crop and point radius. Cropping affects only the illustrations.
