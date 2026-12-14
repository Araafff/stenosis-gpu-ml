#!/usr/bin/env bash
set -euo pipefail
pilot_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$pilot_root"
pilot_olb=/home/exouser/software/olb-1.9r0
mkdir -p build/core build/tmp logs
export TMPDIR="$pilot_root/build/tmp"
"${PILOT_PYTHON:-/home/exouser/miniconda3/envs/farzana/bin/python}" - <<'PY'
import json
from pathlib import Path
c=json.loads(Path('config/pilot.json').read_text())
mapping={'Q':'target_q_m2_per_s','H':'H_m','RHO':'density_kg_per_m3','MUN':'newtonian_mu_Pa_s','MU0':'mu0_Pa_s','MUINF':'muinf_Pa_s','LAMBDA':'lambda_s','A':'a','NEXP':'n','DT_N2':'dt_times_N_squared_s','MONITOR':'monitor_interval_s','MAX_TIME':'maximum_time_s','UTOL':'velocity_relative_L2_tolerance','WTOL':'wss_relative_L2_tolerance','PTOL':'pressure_drop_relative_tolerance','MUTOL':'viscosity_relative_L2_tolerance','ONESTEPTOL':'single_step_viscosity_relative_L2_tolerance','CLOSURETOL':'poststream_law_residual_over_mu0_tolerance','CHECKS':'required_consecutive_checks','MAX_MACH':'maximum_Mach','MAX_DENSITY_RANGE':'maximum_relative_density_range'}
text='#pragma once\nnamespace physical {\n'+''.join(f'inline constexpr double {name}={c[key]!r};\n' for name,key in mapping.items())
text+=f"inline constexpr double CENTRE={c['geometry']['centre_x_over_H']!r};\ninline constexpr double HALFWIDTH={c['geometry']['half_length_over_H']!r};\n"
s=c['wall_sampling']
text+=f"inline constexpr double WALL_START={s['start_x_over_H']!r},WALL_END={s['end_x_over_H']!r};\ninline constexpr int WALL_INTERVALS={s['intervals']};\n}}\n"
text=text.replace('}\n',f"inline constexpr double BASE_MIN={c['geometry']['base_x_limits_over_H'][0]!r},BASE_MAX={c['geometry']['base_x_limits_over_H'][1]!r};\ninline constexpr double EXT_MIN={c['geometry']['extended_x_limits_over_H'][0]!r},EXT_MAX={c['geometry']['extended_x_limits_over_H'][1]!r};\n}}\n")
Path('build/pilot_config.h').write_text(text)
PY
pilot_flags=(-std=c++20 -O3 -mavx2 -mfma -pthread -fopenmp
  -DPLATFORM_CPU_SISD -DPLATFORM_CPU_SIMD -DPARALLEL_MODE_OMP
  -DDEFAULT_FLOATING_POINT_TYPE=double '-DOLB_VERSION="1.9r0"'
  -Ibuild -Isrc -isystem "$pilot_olb/src" -isystem "$pilot_olb/external/tinyxml2" -isystem "$pilot_olb/external/zlib")
{
  /usr/bin/g++ --version
  set -x
  for unit in communication/mpiManager communication/ompManager core/olbInit core/expr io/ostreamManager; do
    if [[ ! -f "build/core/${unit##*/}.o" ]]; then
      /usr/bin/g++ "${pilot_flags[@]}" -MMD -c "$pilot_olb/src/$unit.cpp" -o "build/core/${unit##*/}.o"
    fi
  done
  ar rcs build/libolbcore_cpu.a build/core/*.o
  /usr/bin/g++ "${pilot_flags[@]}" -MD -MF build/stenosis_flow.d src/stenosis_flow.cpp build/libolbcore_cpu.a "$pilot_olb/external/lib/libtinyxml2.a" "$pilot_olb/external/lib/libz.a" -lrt -o build/stenosis_flow
  /usr/bin/g++ "${pilot_flags[@]}" src/model_probe.cpp build/libolbcore_cpu.a "$pilot_olb/external/lib/libtinyxml2.a" "$pilot_olb/external/lib/libz.a" -lrt -o build/model_probe
  set +x
} >logs/compilation.log 2>&1
rmdir build/tmp 2>/dev/null || true
printf 'CPU build complete: %s/build/stenosis_flow\nCompilation log: %s/logs/compilation.log\n' "$pilot_root" "$pilot_root"
