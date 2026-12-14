#pragma once
#include <cmath>
#include <limits>
#include <vector>
#include <omp.h>

namespace steady {
constexpr int N=50, monitorSteps=5000, maxSteps=500000, requiredChecks=5;
constexpr double H=.003,L=.030,RHO=1060,MU0=.16,MUINF=.0035,LAMBDA=8.2,A=.64,NEXP=.2128;
constexpr double DX=H/N,DT=.001/N,PIN=1.4,POUT=0,TOL=1e-8;
struct Node {double rho,ux,uy,gamma,mu,omega,rawRho,rawUx,rawUy;};
template<typename CELL>
Node read(CELL& cell) any_platform {
  Node q{};double u[2],raw[2];cell.computeRhoU(q.rho,u);lbm<D>::computeRhoU(cell,q.rawRho,raw);
  q.ux=u[0]*DX/DT;q.uy=u[1]*DX/DT;q.rawUx=raw[0]*DX/DT;q.rawUy=raw[1]*DX/DT;
  q.omega=cell.template getField<descriptors::OMEGA>();
  q.gamma=util::sqrt(2*util::pow(1.5*q.omega/q.rho,2)*lbm<D>::computePiNeqNormSqr(cell))/DT;
  q.mu=(1/q.omega-.5)/3*RHO*DX*DX/DT;
  return q;
}
struct Summary {
  double rmin,rmax,mach,mumin,mumax,wmin,wmax;
  int first,reason,imin,imax,iv;
};
any_platform inline Summary emptySummary() {return {1e300,-1e300,0,1e300,-1e300,1e300,-1e300,2147483647,0,-1,-1,-1};}
any_platform inline Summary combine(Summary a,const Summary& b) {
  if(b.rmin<a.rmin){a.rmin=b.rmin;a.imin=b.imin;}
  if(b.rmax>a.rmax){a.rmax=b.rmax;a.imax=b.imax;}
  if(b.mach>a.mach){a.mach=b.mach;a.iv=b.iv;}
  a.mumin=util::min(a.mumin,b.mumin);a.mumax=util::max(a.mumax,b.mumax);
  a.wmin=util::min(a.wmin,b.wmin);a.wmax=util::max(a.wmax,b.wmax);
  if(b.first<a.first){a.first=b.first;a.reason=b.reason;}return a;
}
template<typename CELL>
Summary inspect(CELL& cell,int index) any_platform {
  Node q=read(cell);Summary s=emptySummary();int reason=0;
  if(!std::isfinite(q.rho)||q.rho<=0||!std::isfinite(q.rawRho)||q.rawRho<=0)reason|=1;
  if(!std::isfinite(q.ux)||!std::isfinite(q.uy)||!std::isfinite(q.rawUx)||!std::isfinite(q.rawUy))reason|=2;
  if(!std::isfinite(q.omega)||q.omega<=0||q.omega>=2)reason|=4;
  if(!std::isfinite(q.mu)||q.mu<MUINF-1e-12||q.mu>MU0+1e-12)reason|=8;
  if(!std::isfinite(q.gamma)||q.gamma<0)reason|=16;
  for(int j=0;j<D::q;++j)if(!std::isfinite(cell[j]))reason|=32;
  if(util::abs(q.rho-q.rawRho)>1e-10||util::abs(q.ux-q.rawUx)>1e-10||util::abs(q.uy-q.rawUy)>1e-10)reason|=64;
  double mach=util::sqrt(q.ux*q.ux+q.uy*q.uy)*DT/DX*util::sqrt(3.);
  if(mach>=.05)reason|=128;
  s.rmin=q.rho;s.rmax=q.rho;s.mach=mach;s.mumin=q.mu;s.mumax=q.mu;s.wmin=q.omega;s.wmax=q.omega;
  s.imin=s.imax=s.iv=index;
  if(reason){s.first=index;s.reason=reason;}return s;
}
#ifdef EXPECT_GPU
__global__ void checkGPU(gpu::cuda::DeviceBlockLattice<T,D> block,Summary* out,int nx,int ny){
  __shared__ Summary scratch[128];int j=blockIdx.x*blockDim.x+threadIdx.x;
  Summary q=emptySummary();if(j<nx*ny){auto cell=block.get(LatticeR<2>{j/ny,j%ny});q=inspect(cell,j);}
  scratch[threadIdx.x]=q;__syncthreads();
  for(int stride=64;stride;stride/=2){if(threadIdx.x<stride)scratch[threadIdx.x]=combine(scratch[threadIdx.x],scratch[threadIdx.x+stride]);__syncthreads();}
  if(threadIdx.x==0)out[blockIdx.x]=scratch[0];
}
__global__ void readGPU(gpu::cuda::DeviceBlockLattice<T,D> block,Node* rows,int nx,int ny){
  int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<nx*ny){auto cell=block.get(LatticeR<2>{j/ny,j%ny});rows[j]=read(cell);}
}
inline void cudaCheck(cudaError_t status,const char* label){if(status!=cudaSuccess)throw std::runtime_error(std::string(label)+": "+cudaGetErrorString(status));}
#endif
inline void synchronize(){
#ifdef EXPECT_GPU
  cudaCheck(cudaDeviceSynchronize(),"CUDA synchronize");
#endif
}
struct Fields {
  BlockLattice<T,D>& block;int nx,ny,nblocks;Summary last=emptySummary();double maximumMach=0,maximumDensityRange=0;
#ifdef EXPECT_GPU
  Summary* deviceSummary=nullptr;Node* deviceNodes=nullptr;
#endif
  explicit Fields(BlockLattice<T,D>& b):block(b),nx(b.getNx()),ny(b.getNy()),nblocks((nx*ny+127)/128){
#ifdef EXPECT_GPU
    cudaCheck(cudaMalloc(&deviceSummary,nblocks*sizeof(Summary)),"Diagnostic summary allocation");
    cudaCheck(cudaMalloc(&deviceNodes,nx*ny*sizeof(Node)),"Snapshot allocation");
#endif
  }
  ~Fields(){
#ifdef EXPECT_GPU
    if(deviceSummary)cudaFree(deviceSummary);if(deviceNodes)cudaFree(deviceNodes);
#endif
  }
  std::vector<Node> snapshot(){
    std::vector<Node> out(nx*ny);
#ifdef EXPECT_GPU
    gpu::cuda::DeviceBlockLattice<T,D> deviceBlock(block.template asConcrete<Platform::GPU_CUDA>());
    readGPU<<<nblocks,128>>>(deviceBlock,deviceNodes,nx,ny);
    cudaCheck(cudaGetLastError(),"Snapshot kernel launch");
    cudaCheck(cudaMemcpy(out.data(),deviceNodes,nx*ny*sizeof(Node),cudaMemcpyDeviceToHost),"Snapshot readback");
#else
    #pragma omp parallel for schedule(static)
    for(int j=0;j<nx*ny;++j){auto cell=block.get(j/ny,j%ny);out[j]=read(cell);}
#endif
    return out;
  }
  void check(int step,SuperGeometry<T,2>& geometry){
    last=emptySummary();
#ifdef EXPECT_GPU
    gpu::cuda::DeviceBlockLattice<T,D> deviceBlock(block.template asConcrete<Platform::GPU_CUDA>());
    checkGPU<<<nblocks,128>>>(deviceBlock,deviceSummary,nx,ny);
    cudaCheck(cudaGetLastError(),"Validity kernel launch");std::vector<Summary> out(nblocks);
    cudaCheck(cudaMemcpy(out.data(),deviceSummary,nblocks*sizeof(Summary),cudaMemcpyDeviceToHost),"Validity readback");
    for(const auto&s:out)last=combine(last,s);
#else
    #pragma omp parallel
    {
      Summary local=emptySummary();
      #pragma omp for schedule(static) nowait
      for(int j=0;j<nx*ny;++j){auto cell=block.get(j/ny,j%ny);local=combine(local,inspect(cell,j));}
      #pragma omp critical
      last=combine(last,local);
    }
#endif
    maximumMach=std::max(maximumMach,last.mach);maximumDensityRange=std::max(maximumDensityRange,last.rmax-last.rmin);
    if(last.rmax-last.rmin>=.01&&last.first==2147483647){last.first=last.imin;last.reason=256;}
    if(last.first!=2147483647){
      auto nodes=snapshot();int j=last.first,x=j/ny,y=j%ny;auto q=nodes[j];
      std::ofstream f("first_invalid.csv");f<<std::setprecision(17)
        <<"step,time_s,ix,iy,x_m,y_m,material,reason_mask,rho_lattice,ux_m_s,uy_m_s,gamma_s_1,mu_Pa_s,omega,raw_rho_lattice,raw_ux_m_s,raw_uy_m_s,max_Mach,min_rho,max_rho,min_rho_ix,min_rho_iy,max_rho_ix,max_rho_iy\n"
        <<step<<','<<step*DT<<','<<x<<','<<y<<','<<x*DX<<','<<y*DX<<','<<geometry.getBlockGeometry(0).get(x,y)<<','<<last.reason<<','<<q.rho<<','<<q.ux<<','<<q.uy<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<','<<q.rawRho<<','<<q.rawUx<<','<<q.rawUy<<','<<last.mach<<','<<last.rmin<<','<<last.rmax<<','<<last.imin/ny<<','<<last.imin%ny<<','<<last.imax/ny<<','<<last.imax%ny<<'\n';
      std::ofstream("run_status.json")<<"{\"status\":\"INVALID_COMPLETED_STATE\",\"converged\":false,\"steps\":"<<step<<",\"reason_mask\":"<<last.reason<<"}\n";
      throw std::runtime_error("Invalid completed state at step "+std::to_string(step)+", cell "+std::to_string(x)+","+std::to_string(y)+", reason mask "+std::to_string(last.reason));
    }
  }
};
}
