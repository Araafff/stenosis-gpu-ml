# Software setup

## OpenLB (GPU build)

The production solver uses the **official OpenLB source without modification**,
pinned to one Git revision ([`openlb_source_pin.json`](openlb_source_pin.json)):

| | |
|---|---|
| Repository | <https://gitlab.com/openlb/release.git> |
| Commit | `4b911c38b0f94b52eaed8639900aefa38910b687` (post-release revision of OpenLB 1.9.0) |
| GPU feature | `FEATURE_GPU_CYCLIC_BRANCHING` (equivalent to `FEATURES := GPU_CYCLIC_BRANCHING`) |
| Platforms | `CPU_SISD` + `GPU_CUDA`, double precision, CUDA architecture `sm_80` |

The cloud GPUs were fractional NVIDIA A100 vGPUs (GRID A100X-10C, 10 GB). They
do not provide CUDA virtual-memory management (VMM), which OpenLB's default GPU
population allocator requires. The cyclic-branching feature makes OpenLB
allocate GPU memory with ordinary `cudaMalloc`, so no VMM is needed. The tests
that established this are in
[`../validation/gpu_compatibility_check/`](../validation/gpu_compatibility_check/).

```bash
git clone https://gitlab.com/openlb/release.git openlb
git -C openlb checkout 4b911c38b0f94b52eaed8639900aefa38910b687
```

Then compile the solver with [`../cfd/scripts/build_solver.sh`](../cfd/scripts/build_solver.sh),
after pointing its OpenLB (`alt`) and CUDA paths to your installation.

## Toolchain used

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 LTS |
| GPU | NVIDIA GRID A100X-10C (compute capability 8.0), driver 580 |
| CUDA toolkit | 12.8 Update 1 (nvcc 12.8.93), installed with Conda; exact package list in [`cuda-12.8-linux-64.explicit.txt`](cuda-12.8-linux-64.explicit.txt) |
| Host compiler | GCC 13.3, C++20, `-O3` |
| Python (CFD pipeline) | Conda environment with NumPy, pandas, Matplotlib |
| Python (ML) | PyTorch 2.11 (CUDA 12.8), scikit-learn; see [`../ml/requirements.txt`](../ml/requirements.txt) |

[`cuda-capability-check.cu`](cuda-capability-check.cu) is a small program that
prints the GPU's CUDA capabilities.
