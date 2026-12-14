#!/usr/bin/env bash
set -euo pipefail
batch_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
batch_session=dataset_through40_017_040
for required in tmux flock; do
    command -v "$required" >/dev/null 2>&1 || { echo "Missing $required; no batch submitted." >&2; exit 2; }
done
[[ -x /home/exouser/miniconda3/condabin/conda ]] || { echo 'Existing farzana environment required.' >&2; exit 2; }
if [[ $# == 1 && $1 == --check-only ]]; then
    exec /home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$batch_root/scripts/through40/run_through40.py" --check-only
fi
[[ $# == 0 ]] || { echo 'Only fixed case_017--case_040 batch is authorized. Usage: bash submit_through40.sh [--check-only]' >&2; exit 2; }
exec 9>"$batch_root/scripts/.build/submission.lock"
flock -n 9 || { echo 'Another dataset submission is active; duplicate refused.' >&2; exit 2; }
if tmux has-session -t "=$batch_session" 2>/dev/null; then
    echo "Session $batch_session already exists; duplicate submission refused." >&2; exit 2
fi
exec 8>"$batch_root/scripts/.build/run.lock"
flock -n 8 || { echo 'A dataset runner is already active; concurrent execution refused.' >&2; exit 2; }
exec 7< /home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock
flock -n 7 || { echo 'Shared solver execution lock is in use; no submission.' >&2; exit 2; }
/home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$batch_root/scripts/through40/run_through40.py" --check-only
batch_timestamp=$(date -u +%Y%m%dT%H%M%S_%NZ)
master_log="$batch_root/logs/through40_017_040_${batch_timestamp}.master.log"
(set -o noclobber; : > "$master_log")
/home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$batch_root/scripts/through40/record_submission.py" "$batch_session" "$master_log"
printf -v batch_command '%q ' bash "$batch_root/scripts/through40/tmux_entry.sh" "$master_log"
flock -u 7
flock -u 8
# Submit once. No post-submission inspection, polling or completion wait.
tmux new-session -d -s "$batch_session" -c "$batch_root" "$batch_command" 7<&- 8>&- 9>&-
printf 'SUBMITTED case_017--case_040 only\nSession: %s\nMaster log: %s\n' "$batch_session" "$master_log"
