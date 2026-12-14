#!/usr/bin/env bash
set -uo pipefail
batch_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ $# == 1 ]] || { echo 'Expected master-log path.' >&2; exit 2; }
master_log=$1
{
    echo "START sequential batch case_004--case_012 at $(date -u +%FT%TZ)"
    /home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 OMP_NUM_THREADS=8 python "$batch_root/scripts/remaining/run_remaining.py"
    batch_exit=$?
    echo "END batch at $(date -u +%FT%TZ); pipeline_exit_code=$batch_exit"
    exit "$batch_exit"
} 2>&1 | tee -a "$master_log"
exit "${PIPESTATUS[0]}"
