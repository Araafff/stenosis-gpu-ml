#!/usr/bin/env bash
set -euo pipefail
dataset_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
alt=/home/exouser/project/validation/gpu_compatibility_check/alternative_openlb
core=/home/exouser/project/validation/gpu_compatibility_check/build/cy_steady/gpu/core.a
cuda=/home/exouser/software/cuda-12.8
mkdir -p "$dataset_root/scripts/.build/case003_cy_half_dt/tmp"
export TMPDIR="$dataset_root/scripts/.build/case003_cy_half_dt/tmp"
common=(-O3 -std=c++20 -pthread -DPLATFORM_CPU_SISD -DPARALLEL_MODE_OMP -DDEFAULT_FLOATING_POINT_TYPE=double -DFEATURE_GPU_CYCLIC_BRANCHING -DGRID_N=100 '-DOLB_VERSION="4b911c38b0f9-case003-cy-half-dt-GPU"' -I"$dataset_root/scripts/case003_cy_half_dt/solver" -I"$dataset_root/scripts/case003_cy_half_dt/solver" -I"$alt/source/src" -I"$alt/source/external/tinyxml2" -I"$alt/source/external/zlib")
gpu=(--forward-unknown-to-host-compiler -ccbin=/usr/bin/g++ --extended-lambda --expt-relaxed-constexpr -rdc=true -arch=sm_80 -DPLATFORM_GPU_CUDA -DEXPECT_GPU -Xcompiler=-fopenmp -L"$cuda/targets/x86_64-linux/lib" -Xlinker=-rpath -Xlinker="$cuda/targets/x86_64-linux/lib")
set -x
for scale in 2; do
  "$cuda/bin/nvcc" "${common[@]}" -DBATCH_DT_SCALE="$scale" -x cu "${gpu[@]}" -c "$dataset_root/scripts/case003_cy_half_dt/solver/test.cpp" -o "$dataset_root/scripts/.build/case003_cy_half_dt/main.o"
  "$cuda/bin/nvcc" "${common[@]}" -DBATCH_DT_SCALE="$scale" "${gpu[@]}" "$dataset_root/scripts/.build/case003_cy_half_dt/main.o" "$core" "$alt/build/deps/libtinyxml.a" "$alt/build/deps/libz.a" -lcuda -lcudart -lcudadevrt -lrt -o "$dataset_root/scripts/.build/case003_cy_half_dt/solver_gpu"
done
