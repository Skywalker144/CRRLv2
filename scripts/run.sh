#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/data/tmp" CUDA_CACHE_PATH="$PWD/data/cuda-cache"
export XDG_CACHE_HOME="$PWD/data/cache" MPLCONFIGDIR="$PWD/data/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$PWD/data/cache/inductor" TRITON_CACHE_DIR="$PWD/data/cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4
mkdir -p "$TMPDIR"
if [[ ${1:-} == run || ${1:-} == experiment ]]; then
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
    if [[ ${CONDA_DEFAULT_ENV:-} != pytorch ]]; then
        # Keep the trainer in the foreground so SIGINT reaches its checkpoint handler.
        set +u
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate pytorch
        set -u
    fi
fi
if [[ ${CONDA_DEFAULT_ENV:-} == pytorch ]]; then
    exec "$CONDA_PREFIX/bin/python" -m crrlv2 "$@"
fi
exec conda run --no-capture-output -n pytorch python -m crrlv2 "$@"
