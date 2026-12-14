#!/usr/bin/env bash
set -euo pipefail
pilot_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if command -v conda >/dev/null 2>&1; then
    pilot_conda="$(command -v conda)"
elif [[ -x /home/exouser/miniconda3/condabin/conda ]]; then
    pilot_conda=/home/exouser/miniconda3/condabin/conda
else
    printf 'ERROR: Conda not found; the existing farzana environment is required.\n' >&2
    exit 1
fi
pilot_python=("$pilot_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1)
"${pilot_python[@]}" python - <<'PY'
import importlib.util,sys
packages={'numpy':'numpy','pandas':'pandas','scipy':'scipy','matplotlib':'matplotlib','openpyxl':'openpyxl','Pillow':'PIL'}
missing=[name for name,module in packages.items() if importlib.util.find_spec(module) is None]
if missing:print('ERROR: Missing packages in farzana: '+', '.join(missing)+'. Install with: conda install -n farzana numpy pandas scipy matplotlib openpyxl pillow',file=sys.stderr)
sys.exit(bool(missing))
PY
mkdir -p "$pilot_root/build" "$pilot_root/logs"
pilot_cache="$(mktemp -d "$pilot_root/build/matplotlib.XXXXXX")"
trap 'rm -rf -- "$pilot_cache"' EXIT
export MPLCONFIGDIR="$pilot_cache" MPLBACKEND=Agg
cd "$pilot_root"
printf 'OpenLB stenosis pilot: CPU SIMD/OpenMP, no GPU execution. PNG figures only.\n'
"${pilot_python[@]}" python scripts/pipeline.py "$@"
