#!/usr/bin/env bash
set -euo pipefail
diagnostic_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    diagnostic_conda="$CONDA_EXE"
elif type -P conda >/dev/null 2>&1; then
    diagnostic_conda="$(type -P conda)"
else
    diagnostic_conda=/home/exouser/miniconda3/condabin/conda
fi
[[ -x "$diagnostic_conda" ]] || { echo 'Missing existing farzana Conda environment; no simulation started.' >&2; exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'Missing GNU timeout; no simulation started.' >&2; exit 2; }
exec "$diagnostic_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 python "$diagnostic_root/scripts/cy_oscillation/run_check.py" "$@"
