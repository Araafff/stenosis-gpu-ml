# Validation

Checks run before the production dataset. Each folder has its own README and
run scripts; outputs and figures are not stored in the repository.

| Folder | What is checked |
|---|---|
| `viscosity_check/` | OpenLB's Carreau–Yasuda (and Casson) viscosity functions against the published law of Liu et al. (2021) |
| `newtonian_flow_check/` | Plane Poiseuille flow against the exact analytical solution |
| `carreau_yasuda_flow_check/` | Straight-channel Carreau–Yasuda flow against an independent reference solution |
| `stenosis_pilot/` | Stenosis pilot runs; `gpu_port/` moves the case to the CUDA backend; `gpu_steady_pilot/` holds the steady GPU pilot, Carreau–Yasuda stability checks, the time-step check and the grid/domain-independence study (`run_grid_domain_check.sh`) |
| `gpu_compatibility_check/` | CUDA and OpenLB tests on the A100 vGPU, including the non-VMM (cyclic-branching) GPU build used for production |
| `visualization/` | Scripts for validation figures and animations |
