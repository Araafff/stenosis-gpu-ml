#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OLB_ROOT="${OLB_ROOT:-/home/exouser/software/olb-1.9r0}"
CXX="${CXX:-/usr/bin/g++}"
cd "$TASK_ROOT"
mkdir -p build logs
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  "$CXX" --version
  sha256sum "$OLB_ROOT/src/dynamics/nonNewtonianBGKdynamics.h"
  set -x
  "$CXX" -std=c++20 -O2 -pthread -Wall -Wextra \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    '-DOLB_VERSION="1.9r0"' \
    -DPLATFORM_CPU_SISD -DDEFAULT_FLOATING_POINT_TYPE=double \
    -isystem "$OLB_ROOT/src" \
    -isystem "$OLB_ROOT/external/tinyxml2" -isystem "$OLB_ROOT/external/zlib" \
    -MD -MF build/viscosity_check.d \
    src/viscosity_check.cpp -o build/viscosity_check
  set +x
} > logs/compilation.log 2>&1
cat logs/compilation.log
