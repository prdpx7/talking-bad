#!/bin/sh
# Run a pipeline script inside its uv environment.
# faster-whisper (CTranslate2) needs CUDA 12 cuBLAS and cuDNN 9. They come from pip wheels,
# so they must be on LD_LIBRARY_PATH even when the system has a different CUDA version.
# Usage: train/dataset/run.sh label_speakers.py [args]
set -e
cd "$(dirname "$0")"
uv sync --quiet
NV=$(uv run --quiet python -c 'import nvidia.cublas, os; print(os.path.dirname(nvidia.cublas.__path__[0]))')
export LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec uv run --quiet python "$@"
