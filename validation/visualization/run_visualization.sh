#!/usr/bin/env bash
set -euo pipefail

visualization_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if command -v conda >/dev/null 2>&1; then
    visualization_conda="$(command -v conda)"
elif [[ -x /home/exouser/miniconda3/condabin/conda ]]; then
    visualization_conda=/home/exouser/miniconda3/condabin/conda
else
    printf 'ERROR: Conda was not found. Install/initialize Conda with the existing farzana environment.\n' >&2
    exit 1
fi
visualization_python=("$visualization_conda" run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1)
if ! "${visualization_python[@]}" python -c 'import importlib.util,sys; packages={"numpy":"numpy","pandas":"pandas","matplotlib":"matplotlib","Pillow":"PIL"}; missing=[name for name,module in packages.items() if importlib.util.find_spec(module) is None]; print("ERROR: Missing packages in farzana: "+", ".join(missing)+". Install them with: conda install -n farzana numpy pandas matplotlib pillow" if missing else "Python dependencies in farzana: OK"); sys.exit(bool(missing))'; then
    printf 'ERROR: Cannot use the required Python dependencies in Conda environment farzana. See the message above.\n' >&2
    exit 1
fi

# Keep the temporary font cache inside visualization, and remove it on exit.
visualization_cache="$(mktemp -d "$visualization_dir/.matplotlib.XXXXXX")"
trap 'rm -rf -- "$visualization_cache"' EXIT
export MPLCONFIGDIR="$visualization_cache"
export MPLBACKEND=Agg
mkdir -p "$visualization_dir/figures" "$visualization_dir/animations"

printf '\nReading the completed N200 2D physical fields. No flow simulations will run.\n'
"${visualization_python[@]}" python "$visualization_dir/scripts/plot_contours.py"
"${visualization_python[@]}" python "$visualization_dir/scripts/check_viscosity.py"
"${visualization_python[@]}" python "$visualization_dir/scripts/animate_development.py"
printf '\nVisualization pipeline complete.\nFigures (300-dpi PNG only): %s\nAnimations: %s\nViscosity near-end discrepancy: stage mismatch identified; cause not conclusively explained, not resolved.\n' "$visualization_dir/figures" "$visualization_dir/animations"
