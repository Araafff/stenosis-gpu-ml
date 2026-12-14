#!/usr/bin/env bash
set -euo pipefail
CASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CASE_ROOT"
OLB_ROOT="/home/exouser/software/olb-1.9r0"
mkdir -p build/core build/tmp logs
export TMPDIR="$CASE_ROOT/build/tmp"
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
import json
from pathlib import Path
c=json.loads(Path('config/benchmark.json').read_text())
mapping={'L':'L_m','H':'H_m','RHO':'density_kg_per_m3','MU0':'mu_0_Pa_s','MUINF':'mu_inf_Pa_s','LAMBDA':'lambda_s','A':'a','NEXP':'n','PIN':'inlet_gauge_pressure_Pa','POUT':'outlet_gauge_pressure_Pa','DT_N':'dt_times_resolution_s','MONITOR':'monitor_interval_s','MAX_TIME':'maximum_time_s','TOL':'relative_velocity_change_tolerance','CHECKS':'consecutive_checks'}
text='#pragma once\nnamespace physical {\n'
text+=''.join(f'inline constexpr double {k} = {c[v]!r};\n' for k,v in mapping.items())
text+='}\n'
Path('build/benchmark_config.h').write_text(text)
PY
FLAGS=(-std=c++20 -O3 -mavx2 -mfma -pthread -fopenmp
  -DPLATFORM_CPU_SISD -DPLATFORM_CPU_SIMD -DPARALLEL_MODE_OMP
  -DDEFAULT_FLOATING_POINT_TYPE=double '-DOLB_VERSION="1.9r0"'
  -Ibuild -isystem "$OLB_ROOT/src" -isystem "$OLB_ROOT/external/tinyxml2"
  -isystem "$OLB_ROOT/external/zlib")
{
  /usr/bin/g++ --version
  set -x
  for unit in communication/mpiManager communication/ompManager core/olbInit core/expr io/ostreamManager; do
    /usr/bin/g++ "${FLAGS[@]}" -MMD -c "$OLB_ROOT/src/$unit.cpp" -o "build/core/${unit##*/}.o"
  done
  ar rcs build/libolbcore_cpu.a build/core/*.o
  /usr/bin/g++ "${FLAGS[@]}" -MD -MF build/channel_flow.d src/channel_flow.cpp \
    build/libolbcore_cpu.a "$OLB_ROOT/external/lib/libtinyxml2.a" \
    "$OLB_ROOT/external/lib/libz.a" -lrt -o build/channel_flow
  set +x
} > logs/compilation.log 2>&1
cat logs/compilation.log
