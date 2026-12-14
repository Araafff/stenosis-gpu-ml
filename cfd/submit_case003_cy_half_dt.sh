#!/usr/bin/env bash
set -euo pipefail
test_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
test_session=dataset_case003_cy_half_dt
conda_bin=/home/exouser/miniconda3/condabin/conda
for required in tmux flock; do command -v "$required" >/dev/null || { echo "Missing $required; not submitted." >&2; exit 2; }; done
[[ -x $conda_bin ]] || { echo 'Existing farzana environment required.' >&2; exit 2; }
if [[ $# == 1 && $1 == --check-only ]]; then
    exec "$conda_bin" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$test_root/scripts/case003_cy_half_dt/run_test.py" --check-only
fi
[[ $# == 0 ]] || { echo 'Usage: bash submit_case003_cy_half_dt.sh [--check-only]' >&2; exit 2; }
exec 9>"$test_root/scripts/.build/submission.lock"
flock -n 9 || { echo 'Another dataset submission is active.' >&2; exit 2; }
[[ ! -e $test_root/config/case003_cy_half_dt/submission.json ]] || { echo 'This one-test submission already exists; refusing an automatic retry. See config/case003_cy_half_dt/submission.json.' >&2; exit 2; }
if tmux has-session -t "=$test_session" 2>/dev/null; then echo 'Test tmux session already exists; duplicate refused.' >&2; exit 2; fi
exec 8>"$test_root/scripts/.build/run.lock"
flock -n 8 || { echo 'Another dataset run holds the execution lock.' >&2; exit 2; }
exec 7< /home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock
flock -n 7 || { echo 'Shared solver execution lock is in use; not submitted.' >&2; exit 2; }
"$conda_bin" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$test_root/scripts/case003_cy_half_dt/run_test.py" --check-only
test_stamp=$(date -u +%Y%m%dT%H%M%S_%NZ)
master_log="$test_root/logs/case003_cy_half_dt_${test_stamp}.master.log"
test_output="$test_root/cases/case_003/cy_half_dt_test/run_${test_stamp}"
mkdir -p "$test_root/cases/case_003/cy_half_dt_test"
mkdir "$test_output"
(set -o noclobber; : > "$master_log")
"$conda_bin" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python - "$test_root" "$test_session" "$master_log" "$test_output" <<'PY'
import json,sys
from pathlib import Path
root,session,log,output=sys.argv[1:]
record={'status':'SUBMITTING_ONE_CY_TEST','case_id':'case_003','model':'CY','session':session,'master_log':log,'output':output,'dataset_row_added':False}
with (Path(root)/'config/case003_cy_half_dt/submission.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
with (Path(output)/'result.json').open('x') as f:json.dump({'status':'SUBMITTED_PENDING_START','production_accepted':False,'dataset_row_added':False},f,indent=2);f.write('\n')
PY
printf -v test_command '%q ' bash "$test_root/scripts/case003_cy_half_dt/tmux_entry.sh" "$master_log" "$test_output"
flock -u 7
flock -u 8
# This successful tmux creation is the submission confirmation. No post-launch monitoring.
if ! tmux new-session -d -s "$test_session" -c "$test_root" "$test_command" 7<&- 8>&- 9>&-; then
    printf 'SUBMISSION FAILED; no automatic retry. Output: %s\n' "$test_output" >&2
    exit 2
fi
printf 'SUBMITTED ONE case_003 CY half-dt test\nSession: %s\nMaster log: %s\nOutput: %s\nAttach: tmux attach -t %s\nLog: tail -f %s\n' "$test_session" "$master_log" "$test_output" "$test_session" "$master_log"
