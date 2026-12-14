// Distinguishes basic CUDA execution from OpenLB 1.9r0 VMM requirements.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void numericalCheck(double* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 0.5 * i + 2.0;
}
static bool runtimeOK(cudaError_t e, const char* operation) {
  std::printf("%s: %s (%d)\n", operation, cudaGetErrorString(e), int(e));
  return e == cudaSuccess;
}
static bool driverOK(CUresult e, const char* operation) {
  const char* name = "unknown";
  const char* description = "unknown";
  cuGetErrorName(e, &name);
  cuGetErrorString(e, &description);
  std::printf("%s: %s (%d): %s\n", operation, name, int(e), description);
  return e == CUDA_SUCCESS;
}
int main() {
  cudaDeviceProp p{};
  if (!runtimeOK(cudaGetDeviceProperties(&p,0), "cudaGetDeviceProperties")) return 1;
  std::printf("GPU=%s; compute_capability=%d.%d; memory_MiB=%zu\n", p.name,p.major,p.minor,p.totalGlobalMem/(1024*1024));
  double* device = nullptr;
  constexpr int n = 1024;
  std::vector<double> output(n);
  if (!runtimeOK(cudaMalloc(&device,n*sizeof(double)), "cudaMalloc")) return 1;
  numericalCheck<<<4,256>>>(device,n);
  if (!runtimeOK(cudaGetLastError(),"kernel launch")) return 1;
  if (!runtimeOK(cudaDeviceSynchronize(),"kernel completion")) return 1;
  if (!runtimeOK(cudaMemcpy(output.data(),device,n*sizeof(double),cudaMemcpyDeviceToHost),"cudaMemcpy")) return 1;
  if (!runtimeOK(cudaFree(device),"cudaFree")) return 1;
  for (int i=0;i<n;++i) {
    if (!std::isfinite(output[i]) || output[i] != 0.5*i+2.0) return 1;
  }
  std::printf("CUDA_KERNEL=PASS; finite_expected_values=%d\n",n);

  if (!driverOK(cuInit(0),"cuInit")) return 1;
  CUdevice dev{};
  if (!driverOK(cuDeviceGet(&dev,0),"cuDeviceGet")) return 1;
  int supported=-1;
  driverOK(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,dev),"VMM attribute query");
  std::printf("VMM_SUPPORTED=%d\n",supported);
  CUmemAllocationProp prop{};
  prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id=dev;
  size_t granularity=0;
  bool granOK=driverOK(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"cuMemGetAllocationGranularity");
  std::printf("VMM_GRANULARITY_BYTES=%zu\n",granularity);
  CUdeviceptr address{};
  size_t size=granOK && granularity ? granularity : 65536;
  bool reserveOK=driverOK(cuMemAddressReserve(&address,2*size,0,0,0),"cuMemAddressReserve");
  CUmemGenericAllocationHandle handle{};
  bool createOK=driverOK(cuMemCreate(&handle,size,&prop,0),"cuMemCreate");
  if (createOK) driverOK(cuMemRelease(handle),"cuMemRelease");
  if (reserveOK) driverOK(cuMemAddressFree(address,2*size),"cuMemAddressFree");
  std::printf("OPENLB_VMM_PREREQUISITES=%s\n",supported==1 && granOK && reserveOK && createOK ? "PASS":"FAIL");
  return 0; // Basic CUDA succeeded; the VMM capability result is reported separately.
}
