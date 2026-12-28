#!/usr/bin/env bash
# Pass extra CMake options directly, for example -DCMAKE_PREFIX_PATH=/opt/deps.
set -euo pipefail
cd "$(dirname "$0")"
nvcc="${CUDACXX:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
if [[ ! -x "$nvcc" ]]; then
    nvcc="$(command -v nvcc || true)"
fi
if [[ -z "$nvcc" ]]; then
    echo "Set CUDA_HOME to a CUDA toolkit with nvcc and cuSolver." >&2
    exit 2
fi
arch="${CUDA_ARCH:-}"
if [[ -z "$arch" ]]; then
    arch="$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())')"
fi
cmake -S csrc -B build -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCMAKE_CUDA_ARCHITECTURES=${arch#sm_}" "$@"
cmake --build build --parallel "${MAX_JOBS:-4}"
