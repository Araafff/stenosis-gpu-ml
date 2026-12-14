#!/usr/bin/env bash
set -uo pipefail
dataset_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# == 1 ]] || { echo 'Expected the console-log path.' >&2; exit 2; }
console_log=$1
{
    echo "START case_001 trial in tmux at $(date -u +%FT%TZ)"
    /home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 OMP_NUM_THREADS=8 python "$dataset_root/scripts/run_trial.py"
    trial_status=$?
    echo "END case_001 trial at $(date -u +%FT%TZ); exit=$trial_status"
    exit "$trial_status"
} 2>&1 | tee -a "$console_log"
exit "${PIPESTATUS[0]}"
