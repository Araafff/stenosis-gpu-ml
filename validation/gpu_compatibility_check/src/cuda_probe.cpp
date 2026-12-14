#include <cuda.h>
#include <iostream>
int main(){
  CUresult r=cuInit(0);if(r!=CUDA_SUCCESS){std::cout<<"{\"pass\":false,\"cuda_error\":"<<int(r)<<"}\n";return 2;}
  int count=0;cuDeviceGetCount(&count);if(!count){std::cout<<"{\"pass\":false,\"reason\":\"no device\"}\n";return 2;}
  CUdevice d;cuDeviceGet(&d,0);int vmm=0,version=0,major=0,minor=0;char name[256]{};
  CUresult attribute=cuDeviceGetAttribute(&vmm,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,d);
  cuDriverGetVersion(&version);cuDeviceGetName(name,256,d);cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,d);cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,d);
  std::cout<<"{\"pass\":"<<((attribute==CUDA_SUCCESS&&vmm)?"true":"false")<<",\"device\":\""<<name<<"\",\"driver_api_version\":"<<version<<",\"compute_major\":"<<major<<",\"compute_minor\":"<<minor<<",\"VMM_supported\":"<<vmm<<",\"attribute_cuda_error\":"<<int(attribute)<<"}\n";
  return attribute==CUDA_SUCCESS&&vmm?0:2;
}
