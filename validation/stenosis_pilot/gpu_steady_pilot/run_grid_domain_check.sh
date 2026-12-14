#!/usr/bin/env bash
set -euo pipefail
grid_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]];then grid_conda="$CONDA_EXE";elif type -P conda >/dev/null 2>&1;then grid_conda="$(type -P conda)";else grid_conda=/home/exouser/miniconda3/condabin/conda;fi
[[ -x "$grid_conda" ]] || { echo 'Existing farzana Conda environment required; no simulation started.' >&2;exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'GNU timeout required; no simulation started.' >&2;exit 2; }
exec "$grid_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 MPLCONFIGDIR="$grid_root/build/grid_domain/plot_cache" python "$grid_root/scripts/grid_domain/run_checks.py" "$@"
