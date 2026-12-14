#!/usr/bin/env bash
set -euo pipefail
half_dt_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    half_dt_conda="$CONDA_EXE"
elif type -P conda >/dev/null 2>&1; then
    half_dt_conda="$(type -P conda)"
else
    half_dt_conda=/home/exouser/miniconda3/condabin/conda
fi
[[ -x "$half_dt_conda" ]] || { echo 'Existing farzana Conda environment required; no simulation started.' >&2; exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'GNU timeout required; no simulation started.' >&2; exit 2; }
exec "$half_dt_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 python "$half_dt_root/scripts/cy_half_dt/run_check.py" "$@"
