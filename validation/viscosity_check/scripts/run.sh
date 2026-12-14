#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA="${CONDA:-/home/exouser/miniconda3/condabin/conda}"
cd "$TASK_ROOT"
"$CONDA" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 \
  python scripts/prepare_inputs.py > logs/prepare_inputs.log 2>&1
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  sha256sum build/viscosity_check build/shear_rates.txt
  printf 'Command: ./build/viscosity_check build/shear_rates.txt > results/openlb_raw.csv\n'
  ./build/viscosity_check build/shear_rates.txt > results/openlb_raw.csv
} > logs/execution.log 2>&1
cat logs/prepare_inputs.log logs/execution.log
