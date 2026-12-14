#!/usr/bin/env bash
set -euo pipefail
continuation_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
  continuation_conda="$CONDA_EXE"
elif type -P conda >/dev/null 2>&1; then
  continuation_conda="$(type -P conda)"
else
  continuation_conda=/home/exouser/miniconda3/condabin/conda
fi
[[ -x "$continuation_conda" ]] || { echo 'The existing farzana Conda environment is required; no case started.' >&2; exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'GNU timeout is required; no case started.' >&2; exit 2; }
exec "$continuation_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 python "$continuation_root/scripts/run_continuation.py" "$@"
