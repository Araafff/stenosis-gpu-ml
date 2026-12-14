#!/usr/bin/env bash
set -euo pipefail
gpu_port_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]];then gpu_port_conda="$CONDA_EXE";elif type -P conda >/dev/null 2>&1;then gpu_port_conda="$(type -P conda)";else gpu_port_conda=/home/exouser/miniconda3/condabin/conda;fi
[[ -x "$gpu_port_conda" ]] || { echo 'The existing farzana Conda environment is required; no case started.' >&2;exit 2; }
command -v timeout >/dev/null 2>&1 || { echo 'GNU timeout is required for bounded tests; no case started.' >&2;exit 2; }
echo "Boundary-port tests: 8192-step smooth inlet ramp + 4096 full-target steps; density/Mach limits unchanged."
echo 'Boundary-port tests: 8192-step smooth inlet ramp + 4096 steps at full target; original validity limits retained.'
exec "$gpu_port_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python "$gpu_port_root/scripts/run_tests.py"
