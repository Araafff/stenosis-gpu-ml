#!/usr/bin/env bash
set -uo pipefail
test_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ $# == 2 ]] || { echo 'Expected master-log and isolated output paths.' >&2; exit 2; }
master_log=$1
test_output=$2
{
    echo "START case_003 CY-only half-dt comparison $(date -u +%FT%TZ)"
    /home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 OMP_NUM_THREADS=8 python "$test_root/scripts/case003_cy_half_dt/run_test.py" --run-dir "$test_output"
    test_exit=$?
    echo "END $(date -u +%FT%TZ); pipeline_exit_code=$test_exit; output=$test_output"
    exit "$test_exit"
} 2>&1 | tee -a "$master_log"
exit "${PIPESTATUS[0]}"
