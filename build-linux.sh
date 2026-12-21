#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_PATH:=/usr/local/cuda}"
if [[ -x "$CUDA_PATH/bin/nvcc" ]]; then
  export CUDAToolkit_ROOT="$CUDA_PATH" PATH="$CUDA_PATH/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo 'CUDA toolkit 12.8+ with nvcc is required.' >&2; exit 1; }
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real -DBXD_WERROR=ON
cmake --build build --target bxd bxd-host-tests bxd-muse-gpu-tests -j "${JOBS:-3}"
ctest --test-dir build --output-on-failure
python3 -B tests/test_deploy.py
if [[ ${GPU_TEST:-0} == 1 ]]; then
  build/bxd-muse-gpu-tests
  build/bxd kcheck --device 0
fi
