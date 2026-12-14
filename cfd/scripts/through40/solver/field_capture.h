#pragma once
namespace port {
inline constexpr int N=GRID_N,STEPS=RAMP_STEPS+FULL_TARGET_STEPS;
static_assert(N==100||N==200,"N50 must be reused, never simulated by this solver");
inline constexpr double DX=physical::H/N,DT=physical::DT_N2/(N*N);
struct Row {
  double rho,ux,uy,gamma,mu,omega,rawRho,rawUx,rawUy,collisionGamma,collisionMu,collisionOmega;
  double endCount,wallCount,wallRatio,appliedFactor,q[9];int material,reason;
};
template<typename CELL>
Row read(CELL&cell,int material) any_platform {
  Row r{};r.material=material;
  for(int i=0;i<9;++i){if(!std::isfinite(cell[i]))r.reason|=1;r.q[i]=cell.template getFieldComponent<olb::descriptors::BOUZIDI_DISTANCE>(i);if(!std::isfinite(r.q[i]))r.reason|=1;}
  if(material!=1&&material!=3&&material!=4)return r; // solid has no viscosity
  double u[2],raw[2];cell.computeRhoU(r.rho,u);olb::lbm<D>::computeRhoU(cell,r.rawRho,raw);
  r.ux=u[0]*DX/DT;r.uy=u[1]*DX/DT;r.rawUx=raw[0]*DX/DT;r.rawUy=raw[1]*DX/DT;
  r.omega=cell.template getField<olb::descriptors::OMEGA>();
  r.gamma=olb::util::sqrt(2*olb::util::pow(1.5*r.omega/r.rho,2)*olb::lbm<D>::computePiNeqNormSqr(cell))/DT;
  r.mu=(1/r.omega-.5)/3*physical::RHO*DX*DX/DT;
  r.collisionGamma=cell.template getField<pilot::COLLISION_GAMMA>()/DT;
  r.collisionOmega=cell.template getField<pilot::COLLISION_OMEGA>();r.collisionMu=(1/r.collisionOmega-.5)/3*physical::RHO*DX*DX/DT;
  r.appliedFactor=cell.template getField<INLET_APPLIED_FACTOR>();
  r.endCount=cell.template getField<END_APPLY_COUNT>();r.wallCount=cell.template getField<WALL_APPLY_COUNT>();r.wallRatio=cell.template getField<WALL_RESIDUAL_RATIO>();
  return r;
}
struct Summary {double rmin,rmax,mach,mumin,mumax,endError,wallRatio;int first,reason;};
any_platform inline Summary empty(){return {1e300,-1e300,0,1e300,-1e300,0,0,2147483647,0};}
any_platform inline Summary combine(Summary a,const Summary&b){
  a.rmin=olb::util::min(a.rmin,b.rmin);a.rmax=olb::util::max(a.rmax,b.rmax);a.mach=olb::util::max(a.mach,b.mach);
  a.mumin=olb::util::min(a.mumin,b.mumin);a.mumax=olb::util::max(a.mumax,b.mumax);a.endError=olb::util::max(a.endError,b.endError);a.wallRatio=olb::util::max(a.wallRatio,b.wallRatio);
  if(b.first<a.first){a.first=b.first;a.reason=b.reason;}return a;
}
any_platform inline Summary inspect(const Row&r,int index,int iy,int step,bool legacy,double mu0,double muinf,double inlet,double endBase,double wallBase,double factor){
  Summary s=empty();int reason=r.reason;
  if(r.material==1||r.material==3||r.material==4){
    if(!std::isfinite(r.rho)||r.rho<=0||!std::isfinite(r.rawRho)||r.rawRho<=0)reason|=2;
    if(!std::isfinite(r.ux)||!std::isfinite(r.uy)||!std::isfinite(r.rawUx)||!std::isfinite(r.rawUy))reason|=4;
    if(!std::isfinite(r.omega)||r.omega<=0||r.omega>=2||!std::isfinite(r.collisionOmega)||r.collisionOmega<=0||r.collisionOmega>=2)reason|=8;
    if(!std::isfinite(r.mu)||!std::isfinite(r.collisionMu)||r.mu<muinf-1e-12||r.mu>mu0+1e-12||r.collisionMu<muinf-1e-12||r.collisionMu>mu0+1e-12)reason|=16;
    if(!std::isfinite(r.gamma)||r.gamma<0||!std::isfinite(r.collisionGamma)||r.collisionGamma<0)reason|=32;
    if(olb::util::abs(r.rho-r.rawRho)>1e-10||olb::util::abs(r.ux-r.rawUx)>1e-10||olb::util::abs(r.uy-r.rawUy)>1e-10)reason|=64;
    s.rmin=s.rmax=r.rho;s.mumin=s.mumax=r.mu;s.mach=olb::util::sqrt(r.ux*r.ux+r.uy*r.uy)*DT/DX*olb::util::sqrt(3.);
    if(s.mach>=physical::MAX_MACH)reason|=128;
    bool wall=false;for(int j=1;j<9;++j)wall|=r.q[j]>0;
    if(r.material==1&&wall){
      s.wallRatio=r.wallRatio;if(!std::isfinite(r.wallRatio)||r.wallRatio>1||!std::isfinite(r.wallCount)||r.wallCount!=wallBase+step)reason|=256;
    }
    if(r.material==3||r.material==4){
      if(!legacy&&(!std::isfinite(r.endCount)||r.endCount!=endBase+step))reason|=512;
      if(step&&r.material==3){s.endError=olb::util::max(olb::util::abs(r.ux-inlet),olb::util::abs(r.uy));if(s.endError>1e-10||!std::isfinite(r.appliedFactor)||olb::util::abs(r.appliedFactor-factor)>1e-15)reason|=1024;}
      if(r.material==4&&olb::util::abs(r.rawRho-1)>1e-12)reason|=2048;
    }
  }
  if(reason){s.first=index;s.reason=reason;}return s;
}
#ifdef EXPECT_GPU
inline void cudaCheck(cudaError_t e,const char*label){if(e!=cudaSuccess)throw std::runtime_error(std::string(label)+": "+cudaGetErrorString(e));}
__global__ void readKernel(olb::gpu::cuda::DeviceBlockLattice<T,D>block,Row*rows,const int*materials,int nx,int ny){int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<nx*ny){auto cell=block.get(olb::LatticeR<2>{j/ny,j%ny});rows[j]=read(cell,materials[j]);}}
__global__ void checkKernel(olb::gpu::cuda::DeviceBlockLattice<T,D>block,Summary*out,const int*materials,const double*inlet,int nx,int ny,int step,bool legacy,double mu0,double muinf,double endBase,double wallBase,double factor){
  __shared__ Summary shared[128];int j=blockIdx.x*blockDim.x+threadIdx.x;Summary s=empty();
  if(j<nx*ny){auto cell=block.get(olb::LatticeR<2>{j/ny,j%ny});s=inspect(read(cell,materials[j]),j,j%ny,step,legacy,mu0,muinf,inlet[j%ny]*factor,endBase,wallBase,factor);}
  shared[threadIdx.x]=s;__syncthreads();for(int n=64;n;n/=2){if(threadIdx.x<n)shared[threadIdx.x]=combine(shared[threadIdx.x],shared[threadIdx.x+n]);__syncthreads();}if(threadIdx.x==0)out[blockIdx.x]=shared[0];
}
__global__ void reduceChecks(const Summary*input,Summary*out,int count){
  __shared__ Summary values[512];Summary value=empty();
  for(int i=threadIdx.x;i<count;i+=512)value=combine(value,input[i]);
  values[threadIdx.x]=value;__syncthreads();
  for(int width=256;width; width/=2){if(threadIdx.x<width)values[threadIdx.x]=combine(values[threadIdx.x],values[threadIdx.x+width]);__syncthreads();}
  if(threadIdx.x==0)*out=values[0];
}
__global__ void readViscosity(olb::gpu::cuda::DeviceBlockLattice<T,D>block,double*out,const int*materials,int nx,int ny){
  int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<nx*ny){
    if(materials[j]!=1&&materials[j]!=3&&materials[j]!=4){out[j]=0;return;} // undefined in solids, same domain mask as read()
    auto cell=block.get(olb::LatticeR<2>{j/ny,j%ny});
    double omega=cell.template getField<olb::descriptors::OMEGA>();out[j]=(1/omega-.5)/3*physical::RHO*DX*DX/DT;}
}
#endif
inline void synchronize(){
#ifdef EXPECT_GPU
  cudaCheck(cudaDeviceSynchronize(),"GPU completion");
#endif
}
struct Capture {
  olb::BlockLattice<T,D>&block;int nx,ny,blocks;std::vector<int> materials;std::vector<double> inlet;bool legacy;double mu0,muinf,endBase=0,wallBase=0;Summary last=empty();
#ifdef EXPECT_GPU
  Row*deviceRows=nullptr;Summary*deviceSummary=nullptr;Summary*deviceCombined=nullptr;double*deviceMu=nullptr;int*deviceMaterials=nullptr;double*deviceInlet=nullptr;
#endif
  Capture(olb::BlockLattice<T,D>&b,olb::SuperGeometry<T,2>&geo,std::vector<double>u,bool old,double m0,double mi):block(b),nx(b.getNx()),ny(b.getNy()),blocks((nx*ny+127)/128),materials(nx*ny),inlet(u),legacy(old),mu0(m0),muinf(mi){
    for(int x=0;x<nx;++x)for(int y=0;y<ny;++y)materials[x*ny+y]=geo.getBlockGeometry(0).get(x,y);
#ifdef EXPECT_GPU
    cudaCheck(cudaMalloc(&deviceCombined,sizeof(Summary)),"Combined summary allocation");cudaCheck(cudaMalloc(&deviceMu,nx*ny*sizeof(double)),"Adjacent viscosity allocation");
    cudaCheck(cudaMalloc(&deviceRows,nx*ny*sizeof(Row)),"Snapshot allocation");cudaCheck(cudaMalloc(&deviceSummary,blocks*sizeof(Summary)),"Summary allocation");
    cudaCheck(cudaMalloc(&deviceMaterials,nx*ny*sizeof(int)),"Material allocation");cudaCheck(cudaMalloc(&deviceInlet,ny*sizeof(double)),"Inlet allocation");
    cudaCheck(cudaMemcpy(deviceMaterials,materials.data(),nx*ny*sizeof(int),cudaMemcpyHostToDevice),"Material upload");cudaCheck(cudaMemcpy(deviceInlet,inlet.data(),ny*sizeof(double),cudaMemcpyHostToDevice),"Inlet upload");
#endif
  }
  ~Capture(){
#ifdef EXPECT_GPU
    if(deviceCombined)cudaFree(deviceCombined);if(deviceMu)cudaFree(deviceMu);if(deviceRows)cudaFree(deviceRows);if(deviceSummary)cudaFree(deviceSummary);if(deviceMaterials)cudaFree(deviceMaterials);if(deviceInlet)cudaFree(deviceInlet);
#endif
  }
  std::vector<Row> snapshot(){std::vector<Row>rows(nx*ny);
#ifdef EXPECT_GPU
    olb::gpu::cuda::DeviceBlockLattice<T,D>device(block.template asConcrete<olb::Platform::GPU_CUDA>());
    readKernel<<<blocks,128>>>(device,deviceRows,deviceMaterials,nx,ny);cudaCheck(cudaGetLastError(),"Snapshot kernel");cudaCheck(cudaMemcpy(rows.data(),deviceRows,nx*ny*sizeof(Row),cudaMemcpyDeviceToHost),"Snapshot readback");
#else
    #pragma omp parallel for schedule(static)
    for(int j=0;j<nx*ny;++j){auto cell=block.get(j/ny,j%ny);rows[j]=read(cell,materials[j]);}
#endif
    return rows;
  }
  std::vector<double> snapshotMu(){
    std::vector<double>values(nx*ny);
#ifdef EXPECT_GPU
    olb::gpu::cuda::DeviceBlockLattice<T,D>device(block.template asConcrete<olb::Platform::GPU_CUDA>());
    readViscosity<<<blocks,128>>>(device,deviceMu,deviceMaterials,nx,ny);cudaCheck(cudaGetLastError(),"Adjacent viscosity read");
    cudaCheck(cudaMemcpy(values.data(),deviceMu,nx*ny*sizeof(double),cudaMemcpyDeviceToHost),"Adjacent viscosity readback");
#else
    throw std::runtime_error("GPU required");
#endif
    return values;
  }
  void initialCounters(const std::vector<Row>&rows){bool e=false,w=false;
    for(const auto&r:rows){if(r.material==3||r.material==4){if(!e){endBase=r.endCount;e=true;}if(r.endCount!=endBase)throw std::runtime_error("Nonuniform initial endpoint counters");}
      if(r.material==1){bool linked=false;for(int j=1;j<9;++j)linked|=r.q[j]>0;if(linked){if(!w){wallBase=r.wallCount;w=true;}if(r.wallCount!=wallBase)throw std::runtime_error("Nonuniform initial wall counters");}}}
    if(!e||!w)throw std::runtime_error("Missing end or wall audit cells");
  }
  void check(int step){last=empty();const double factor=inletFactor(step);
#ifdef EXPECT_GPU
    olb::gpu::cuda::DeviceBlockLattice<T,D>device(block.template asConcrete<olb::Platform::GPU_CUDA>());
    checkKernel<<<blocks,128>>>(device,deviceSummary,deviceMaterials,deviceInlet,nx,ny,step,legacy,mu0,muinf,endBase,wallBase,factor);
    cudaCheck(cudaGetLastError(),"Completed-state check kernel");reduceChecks<<<1,512>>>(deviceSummary,deviceCombined,blocks);cudaCheck(cudaGetLastError(),"Check reduction kernel");cudaCheck(cudaMemcpy(&last,deviceCombined,sizeof(Summary),cudaMemcpyDeviceToHost),"Compact check readback");
#else
    #pragma omp parallel
    {Summary local=empty();
      #pragma omp for schedule(static) nowait
      for(int j=0;j<nx*ny;++j){auto cell=block.get(j/ny,j%ny);local=combine(local,inspect(read(cell,materials[j]),j,j%ny,step,legacy,mu0,muinf,inlet[j%ny]*factor,endBase,wallBase,factor));}
      #pragma omp critical
      last=combine(last,local);
    }
#endif
    if(last.rmax-last.rmin>=physical::MAX_DENSITY_RANGE&&last.first==2147483647){last.first=0;last.reason=4096;}
    if(last.first!=2147483647){
      auto rows=snapshot();int imin=-1,imax=-1;
      for(int j=0;j<nx*ny;++j){if(rows[j].material!=1&&rows[j].material!=3&&rows[j].material!=4)continue;
        if(imin<0||rows[j].rho<rows[imin].rho)imin=j;if(imax<0||rows[j].rho>rows[imax].rho)imax=j;}
      if(last.reason==4096&&imin>=0)last.first=imin;
      const auto&r=rows[last.first];std::ofstream f("first_invalid.csv");f<<std::setprecision(17)
       <<"step,time_s,ix,iy,material,reason,rho,ux_m_s,uy_m_s,gamma_s_1,mu_Pa_s,omega,end_count,wall_count,wall_residual_ratio,max_Mach,density_span,inlet_ramp_factor,min_rho_ix,min_rho_iy,max_rho_ix,max_rho_iy\n"
       <<step<<','<<step*DT<<','<<last.first/ny<<','<<last.first%ny<<','<<r.material<<','<<last.reason<<','<<r.rho<<','<<r.ux<<','<<r.uy<<','<<r.gamma<<','<<r.mu<<','<<r.omega<<','<<r.endCount<<','<<r.wallCount<<','<<r.wallRatio<<','<<last.mach<<','<<last.rmax-last.rmin<<','<<factor<<','<<imin/ny<<','<<imin%ny<<','<<imax/ny<<','<<imax%ny<<'\n';
      throw std::runtime_error("Completed-state/boundary check failed at step "+std::to_string(step)+", reason "+std::to_string(last.reason));
    }
  }
};
}
