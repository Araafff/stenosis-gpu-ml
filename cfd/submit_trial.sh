#!/usr/bin/env bash
set -euo pipefail
dataset_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
session_name=dataset_case001_trial
for required in tmux flock; do
    command -v "$required" >/dev/null 2>&1 || { echo "Required dependency missing: $required; no simulation launched." >&2; exit 2; }
done
[[ -x /home/exouser/miniconda3/condabin/conda ]] || { echo 'Existing farzana Conda environment required.' >&2; exit 2; }
if [[ $# == 1 && $1 == --check-only ]]; then
    exec /home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$dataset_root/scripts/run_trial.py" --check-only
fi
[[ $# == 0 ]] || { echo 'Only case_001 is authorized. Usage: bash submit_trial.sh [--check-only]' >&2; exit 2; }
exec 9>"$dataset_root/scripts/.build/submission.lock"
flock -n 9 || { echo 'Another submission is in progress; duplicate refused.' >&2; exit 2; }
if tmux has-session -t "=$session_name" 2>/dev/null; then
    echo "Session $session_name already exists; duplicate launch refused." >&2; exit 2
fi
exec 8>"$dataset_root/scripts/.build/run.lock"
flock -n 8 || { echo 'case_001 already has an active runner; duplicate refused.' >&2; exit 2; }
/home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$dataset_root/scripts/run_trial.py" --check-only
timestamp=$(date -u +%Y%m%dT%H%M%S_%NZ)
console_log="$dataset_root/logs/case_001_${timestamp}.console.log"
(set -o noclobber; : > "$console_log")
/home/exouser/miniconda3/condabin/conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$dataset_root/scripts/record_submission.py" "$session_name" "$console_log"
printf -v entry_command '%q ' bash "$dataset_root/scripts/tmux_entry.sh" "$console_log"
flock -u 8
# This is the sole submission. Do not query, poll or wait for the new job afterward.
tmux new-session -d -s "$session_name" -c "$dataset_root" "$entry_command" 8>&- 9>&-
printf 'SUBMITTED case_001 only\nSession: %s\nConsole log: %s\n' "$session_name" "$console_log"
