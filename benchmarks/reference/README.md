# Calibrated reference runs

These adapters use the same JPEGs, filenames and fixed PINHOLE calibration as SpanSfM. Prepare the datasets with the [benchmark instructions](../README.md) and run the commands below from the repository root in one Bash session. The solvers never read `gt/`. Use fresh output folders.

## COLMAP and GLOMAP

Install the CUDA and CPU wheels in separate environments because both expose `pycolmap`. The recorded runs used Linux, CUDA 12.9, PyCOLMAP 4.2.1 and CPU Ceres 2.2.0.

```bash
set -e
ref=benchmarks/reference
python3.12 -m venv runs/env/front
python3.12 -m venv runs/env/map
front=runs/env/front/bin/python
cpu=runs/env/map/bin/python
"$front" -m pip install pycolmap-cuda12==4.2.1
"$cpu" -m pip install pycolmap==4.2.1

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
run_reference() {
    local src=$1 out=$2 workers=$3 omp=$4 method
    "$front" "$ref/features.py" "$src" "$out/front" --threads 18 --seed 0
    for method in colmap glomap
    do
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$omp" "$cpu" "$ref/map.py" "$method" \
            "$out/front/database.db" "$src/images" "$out/$method" --threads "$workers" --seed 0
    done
}
```

The front end converts pixel centres to COLMAP coordinates by adding 0.5 to both principal point coordinates. It extracts CUDA RootSIFT, removes EXIF pose priors and verifies exhaustive matches. Each CPU mapper reads a private database copy. [GLOMAP](https://github.com/colmap/glomap) uses PyCOLMAP’s integrated global mapper. The exported NPZ contains the largest component by registered images, breaking ties by point count.

## Mip-NeRF 360

Garden uses 185 photos from `images_4` and Kitchen uses 279 from `images_2`. Both CPU mappers use 18 threads. Skip the first two commands if the all-view suite already exists. The comparison reports poses and point counts.

```bash
python tools/prepare.py data/raw data/views --scenes garden kitchen
python -m spansfm data/views runs/views --batch --warmup --runs 3
for scene in garden kitchen
do
    OMP_NUM_THREADS=18 OMP_THREAD_LIMIT=18 run_reference "data/views/$scene" "runs/compare/$scene" 18 18
done
python benchmarks/baselines.py --score-views data/views runs/views runs/compare \
    --output runs > runs/views-comparison.md
```

## InstantSfM environment

The ScanNet++ and [InstantGS](../results/instantgs/README.md) comparisons use [InstantSfM](https://github.com/cre185/InstantSfM/tree/d3e599e1a42b4c5a806a84d9f383e1005d25f61b). Install the CUDA 12.9 toolkit with `nvcc` on `PATH`, Git, a C++ compiler, Python development headers and SuiteSparse development files (`libsuitesparse-dev` on Ubuntu). The commands pin the mapper dependencies separately from its optional training and visualization tools. BAE builds against the installed PyTorch with cuDSS disabled.

```bash
python3.13 -m venv runs/env/instant
instant=runs/env/instant/bin/python
"$instant" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129
"$instant" -m pip install setuptools==78.1.1 wheel ninja packaging Cython==3.3.2 \
    numpy==2.4.2 scipy==1.15.3 opencv-python-headless==4.13.0.92 \
    pyceres==2.6 warp-lang==1.13.0 networkx==3.6.1 tqdm==4.67.1
"$instant" -m pip install --no-build-isolation scikit-sparse==0.4.15
export USE_CUDSS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$instant" -m pip install --no-build-isolation --no-deps \
    git+https://github.com/pypose/pypose.git@00c174f01cb316d0a29ac47e13310d51eb117112 \
    git+https://github.com/sair-lab/bae.git@11b0ea52866a4da8312c552aabc1f6dba62b7577

isfm="$PWD/runs/env/InstantSfM"
git clone https://github.com/cre185/InstantSfM.git "$isfm"
git -C "$isfm" checkout --detach d3e599e1a42b4c5a806a84d9f383e1005d25f61b
sed -i -e '339s/np.int32/np.int64/' -e '471s/np.int32/np.int64/' "$isfm/instantsfm/scene/defs.py"
```

The two substitutions widen the track ID arrays for NumPy compatibility at the pinned revision. The adapter calls `SolveGlobalMapper` with seed 0 and disables view-graph calibration, intrinsic optimization, semantic filtering, depth and multi-camera rigs. Use the NPZ for scoring. PyCOLMAP rejected inconsistent observation links in the native InstantSfM binaries. Their camera poses and XYZ coordinates agree with the direct arrays in the recorded runs.

## ScanNet++ DSLR

Use all DSLR frames and the full laser meshes. Skip the first two commands if the five ScanNet++ reconstructions already exist. The CPU mappers request eight threads each, with six OpenMP threads. InstantSfM uses the same verified matches.

```bash
python tools/prepare.py data/scannetpp data/scan --dataset scannetpp
python -m spansfm data/scan runs/scan --batch --warmup --runs 3
for scene in 00777c41d4 00a231a370 0f69aefe3d 8c3169b088 ff17657f71
do
    src="data/scan/$scene"
    out="runs/reference/$scene"
    run_reference "$src" "$out" 8 6
    PYTHONPATH="$isfm" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$instant" "$ref/instant.py" \
        "$out/front/database.db" "$src/images" "$out/instant" --seed 0
done
python benchmarks/baselines.py --score data/scan runs/scan runs/reference data/scannetpp \
    --output runs > runs/baselines.md
```

The examples run sequentially on one visible GPU. The recorded jobs overlapped on a shared host. Each baseline total includes `front/features.json` → `total_s` once plus the mapper’s `stats.json` → `sfm_from_db_s`, including native export. SpanSfM stops at the synchronized in-memory cloud. See the [timing boundaries and results](../baselines.md#timing-protocol).
