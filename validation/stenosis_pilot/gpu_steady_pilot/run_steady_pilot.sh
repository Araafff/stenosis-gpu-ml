#!/usr/bin/env bash
set -euo pipefail
steady_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]];then steady_conda="$CONDA_EXE";elif type -P conda >/dev/null 2>&1;then steady_conda="$(type -P conda)";else steady_conda=/home/exouser/miniconda3/condabin/conda;fi
[[ -x "$steady_conda" ]] || { echo 'The existing farzana Conda environment is required; no simulation started.' >&2;exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'GNU timeout is required; no simulation started.' >&2;exit 2; }
exec "$steady_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 MPLCONFIGDIR="$steady_root/build/plot_cache" python "$steady_root/scripts/run_pipeline.py" "$@"
