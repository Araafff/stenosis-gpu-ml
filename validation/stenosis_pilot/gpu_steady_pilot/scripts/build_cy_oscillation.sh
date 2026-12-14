#!/usr/bin/env bash
set -euo pipefail
port_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
alt=/home/exouser/project/validation/gpu_compatibility_check/alternative_openlb
core=/home/exouser/project/validation/gpu_compatibility_check/build/cy_steady
cuda=/home/exouser/software/cuda-12.8
mkdir -p "$port_root/build/cy_oscillation/tmp"
export TMPDIR="$port_root/build/cy_oscillation/tmp"
common=(-O3 -std=c++20 -pthread -DPLATFORM_CPU_SISD -DPARALLEL_MODE_OMP -DDEFAULT_FLOATING_POINT_TYPE=double -DFEATURE_GPU_CYCLIC_BRANCHING '-DOLB_VERSION="4b911c38b0f9-cy-oscillation-GPU"' -I"$port_root/src/cy_oscillation" -I"$port_root/config/cy_oscillation" -I"$alt/source/src" -I"$alt/source/external/tinyxml2" -I"$alt/source/external/zlib")
set -x
for grid_n in 100; do
  mkdir -p "$port_root/build/cy_oscillation"
  mode=gpu
  common+=("-DGRID_N=$grid_n")
  cc=(/usr/bin/g++);flags=("${common[@]}" -fopenmp);links=("${common[@]}" -fopenmp);libs=();core_mode=cpu
  if [[ $mode == legacy ]]; then flags+=(-DLEGACY_BOUNDARIES);fi
  if [[ $mode == gpu ]]; then
    cc=("$cuda/bin/nvcc");core_mode=gpu
    opts=(--forward-unknown-to-host-compiler -ccbin=/usr/bin/g++ --extended-lambda --expt-relaxed-constexpr -rdc=true -arch=sm_80 -DPLATFORM_GPU_CUDA -DEXPECT_GPU -Xcompiler=-fopenmp -L"$cuda/targets/x86_64-linux/lib" -Xlinker=-rpath -Xlinker="$cuda/targets/x86_64-linux/lib")
    flags=("${common[@]}" -x cu "${opts[@]}");links=("${common[@]}" "${opts[@]}");libs=(-lcuda -lcudart -lcudadevrt)
  fi
  "${cc[@]}" "${flags[@]}" -c "$port_root/src/cy_oscillation/oscillation_case.cpp" -o "$port_root/build/cy_oscillation/main.o"
  "${cc[@]}" "${links[@]}" "$port_root/build/cy_oscillation/main.o" "$core/$core_mode/core.a" "$alt/build/deps/libtinyxml.a" "$alt/build/deps/libz.a" "${libs[@]}" -lrt -o "$port_root/build/cy_oscillation/oscillation_gpu"
  unset 'common[${#common[@]}-1]'
done
