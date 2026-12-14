#!/usr/bin/env bash
set -euo pipefail

ml_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
default_python=/home/exouser/miniconda3/envs/farzana/bin/python
if [[ -n ${CONDA_PREFIX:-} && ${CONDA_DEFAULT_ENV:-} != base ]]; then
    default_python=$CONDA_PREFIX/bin/python
fi
ml_python=${ML_PYTHON:-$default_python}
if ! command -v -- "$ml_python" >/dev/null; then
    echo "Python interpreter not found: $ml_python. See $ml_dir/README.md for setup." >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
if ! "$ml_python" -c 'import matplotlib, numpy, sklearn, torch'; then
    echo "ML dependencies could not be loaded. See $ml_dir/README.md for setup." >&2
    exit 1
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
run_dir=$(mktemp -d -- "$ml_dir/runs/$stamp-XXXXXXXX")
echo "Run folder: $run_dir"
"$ml_python" -u "$ml_dir/prepare_data.py" --run-dir "$run_dir"
"$ml_python" -u "$ml_dir/train.py" --run-dir "$run_dir"
