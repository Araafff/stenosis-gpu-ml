#pragma once
#include <cmath>
#include <deque>
#include <sstream>
#include <vector>
#include <limits>
struct DebugRow {
  double rho,ux,uy,gamma,mu,omega,rawRho,rawUx,rawUy,muLaw,piNorm;
  double populations[9];
};
template<typename CELL>
any_platform DebugRow debugRead(CELL& cell,double dx,double dt) {
  DebugRow q{};double u[2],raw[2];
  cell.computeRhoU(q.rho,u);lbm<D>::computeRhoU(cell,q.rawRho,raw);
  q.omega=cell.template getField<descriptors::OMEGA>();
  q.ux=u[0]*dx/dt;q.uy=u[1]*dx/dt;q.rawUx=raw[0]*dx/dt;q.rawUy=raw[1]*dx/dt;
  q.piNorm=lbm<D>::computePiNeqNormSqr(cell);
  q.gamma=std::sqrt(2*std::pow(1.5*q.omega/q.rho,2)*q.piNorm)/dt;
  q.mu=(1/q.omega-.5)/3*1060*dx*dx/dt;
  q.muLaw=.0035+(.16-.0035)*std::pow(1+std::pow(8.2*q.gamma,.64),(.2128-1)/.64);
  for(int i=0;i<9;++i)q.populations[i]=cell[i];
  return q;
}
#ifdef EXPECT_GPU
__global__ void debugReadGPU(gpu::cuda::DeviceBlockLattice<T,D> block,DebugRow* rows,int nx,int ny,double dx,double dt){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nx*ny)return;
  auto cell=block.get(LatticeR<2>{i/ny,i%ny});rows[i]=debugRead(cell,dx,dt);
}
#endif
struct DebugCapture {
  BlockLattice<T,D>& block;SuperGeometry<T,2>& geometry;double dx,dt;
  int nx,ny,step=0;std::string phase;
  struct Snapshot {int step;std::string phase;std::vector<DebugRow> data;};
  std::deque<Snapshot> recent;std::ofstream history;std::ofstream trace;std::ofstream scope;
#ifdef EXPECT_GPU
  DebugRow* deviceRows=nullptr;
#endif
  DebugCapture(BlockLattice<T,D>& b,SuperGeometry<T,2>& g,double spacing,double timestep):block(b),geometry(g),dx(spacing),dt(timestep),nx(b.getNx()),ny(b.getNy()),history("stage_history.csv"),trace("boundary_trace.csv"),scope("check_scope.csv"){
    header(trace);
    scope<<"step,phase,deferred_pressure_boundary_cells,completed_max_Mach,completed_relative_density_range,hydrodynamic_limits_passed\n";scope<<std::setprecision(17);
    history<<"step,phase,invalid_cells,min_density,max_density,min_omega,max_omega,min_mu_Pa_s,max_mu_Pa_s,max_speed_m_s\n";history<<std::setprecision(17);
#ifdef EXPECT_GPU
    if(cudaMalloc(&deviceRows,nx*ny*sizeof(DebugRow))!=cudaSuccess)throw std::runtime_error("Diagnostic buffer allocation failed");
#endif
  }
  ~DebugCapture(){
#ifdef EXPECT_GPU
    if(deviceRows)cudaFree(deviceRows);
#endif
  }
  static bool invalid(const DebugRow&q,bool provisionalPressure){
    // Only raw-population-derived diagnostics are provisional at pressure
    // nodes between streaming and their finite-difference reconstruction.
    // Prescribed density/momentum, stored OMEGA/mu and all populations must
    // still be finite. Interior and completed-stage checks remain strict.
    if(!std::isfinite(q.rho)||q.rho<=0||!std::isfinite(q.ux)||!std::isfinite(q.uy)||!std::isfinite(q.omega)||q.omega<=0||q.omega>=2||!std::isfinite(q.mu)||q.mu<.0035-1e-12||q.mu>.16+1e-12)return true;
    for(double v:q.populations)if(!std::isfinite(v))return true;
    if(!provisionalPressure&&(!std::isfinite(q.rawRho)||q.rawRho<=0||!std::isfinite(q.rawUx)||!std::isfinite(q.rawUy)||!std::isfinite(q.gamma)||q.gamma<0||!std::isfinite(q.piNorm)))return true;
    return false;
  }
  void row(std::ostream&f,const Snapshot&s,int x,int y){
    const auto&q=s.data[x*ny+y];int material=geometry.getBlockGeometry(0).get(x,y);
    f<<s.step<<','<<s.phase<<','<<x<<','<<y<<','<<x*dx<<','<<y*dx<<','<<material<<','<<q.rho<<','<<q.ux<<','<<q.uy<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<','<<q.rawRho<<','<<q.rawUx<<','<<q.rawUy<<','<<q.muLaw<<','<<q.piNorm;
    for(double v:q.populations)f<<','<<v;f<<'\n';
  }
  static void header(std::ostream&f){f<<"step,phase,ix,iy,x_m,y_m,material,rho_lattice,ux_m_per_s,uy_m_per_s,shear_rate_s_1,mu_Pa_s,omega,raw_rho_lattice,raw_ux_m_per_s,raw_uy_m_per_s,mu_law_at_stage_shear_Pa_s,pi_neq_norm_squared,p0,p1,p2,p3,p4,p5,p6,p7,p8\n";f<<std::setprecision(17);}
  void check(int at,std::string label){
    step=at;phase=label;
    Snapshot snap{at,label,std::vector<DebugRow>(nx*ny)};
#ifdef EXPECT_GPU
    if(cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("CUDA failure before diagnostic snapshot: "+label);
    gpu::cuda::DeviceBlockLattice<T,D> deviceBlock(block.template asConcrete<Platform::GPU_CUDA>());
    debugReadGPU<<<(nx*ny+127)/128,128>>>(deviceBlock,deviceRows,nx,ny,dx,dt);
    if(cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("CUDA diagnostic kernel failure: "+label);
    if(cudaMemcpy(snap.data.data(),deviceRows,nx*ny*sizeof(DebugRow),cudaMemcpyDeviceToHost)!=cudaSuccess)throw std::runtime_error("CUDA snapshot readback failure");
#else
    for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){auto cell=block.get(x,y);snap.data[x*ny+y]=debugRead(cell,dx,dt);}
#endif
    int first=-1,count=0,deferred=0;double rmin=1e300,rmax=-1e300,wmin=1e300,wmax=-1e300,mmin=1e300,mmax=-1e300,speed=0;
    for(int i=0;i<nx*ny;++i){const auto&q=snap.data[i];
      int material=geometry.getBlockGeometry(0).get(i/ny,i%ny);
      bool provisional=(label=="after_stream_before_boundaries"&&(material==3||material==4));
      if(provisional)++deferred;
      if(invalid(q,provisional)){if(first<0)first=i;++count;}
      if(std::isfinite(q.rho)){rmin=std::min(rmin,q.rho);rmax=std::max(rmax,q.rho);}
      if(std::isfinite(q.omega)){wmin=std::min(wmin,q.omega);wmax=std::max(wmax,q.omega);}
      if(std::isfinite(q.mu)){mmin=std::min(mmin,q.mu);mmax=std::max(mmax,q.mu);}
      if(std::isfinite(q.ux)&&std::isfinite(q.uy))speed=std::max(speed,std::hypot(q.ux,q.uy));}
    history<<at<<','<<label<<','<<count<<','<<rmin<<','<<rmax<<','<<wmin<<','<<wmax<<','<<mmin<<','<<mmax<<','<<speed<<'\n';history.flush();
    // Preserve the requested cell through reconstruction and the next step.
    // Include symmetric inlet/outlet sites and a valid neighboring interior.
    if(at>=35&&at<=39){
      for(auto xy:std::vector<std::pair<int,int>>{{0,1},{0,ny-2},{nx-1,1},{nx-1,ny-2},{1,1},{nx/2,ny/2}})row(trace,snap,xy.first,xy.second);
      trace.flush();
    }
    bool completed=(label=="after_initialize"||label=="after_boundaries");
    double mach=speed*dt/dx*std::sqrt(3.0),densityRange=rmax-rmin;
    scope<<at<<','<<label<<','<<deferred<<',';
    if(completed)scope<<mach<<','<<densityRange<<','<<((mach<.05&&densityRange<.01)?1:0);
    else scope<<",,";
    scope<<'\n';scope.flush();
    recent.push_back(std::move(snap));if(recent.size()>7)recent.pop_front();
    if(first>=0){
      int x=first/ny,y=first%ny;
      std::ofstream f("first_invalid.csv");header(f);row(f,recent.back(),x,y);
      std::ofstream context("first_invalid_context.csv");header(context);
      for(auto&s:recent)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)row(context,s,xx,yy);
      std::ofstream("diagnostic_status.json")<<"{\"status\":\"FIRST_INVALID\",\"step\":"<<at<<",\"phase\":\""<<label<<"\",\"ix\":"<<x<<",\"iy\":"<<y<<",\"invalid_cells\":"<<count<<"}\n";
      std::cout<<"FIRST_INVALID step="<<at<<" phase="<<label<<" cell="<<x<<','<<y<<" invalid_cells="<<count<<std::endl;
      throw std::runtime_error("First invalid field detected; later stages not executed");
    }
    if(at%25==0&&label=="after_boundaries")std::cout<<"FINITE step="<<at<<" rho=["<<rmin<<','<<rmax<<"] omega=["<<wmin<<','<<wmax<<"]\n";
  }
  void finish(){
    std::ofstream f("final_compact.csv");header(f);const auto&s=recent.back();for(int x=0;x<nx;++x)for(int y=0;y<ny;++y)row(f,s,x,y);
    std::ofstream("diagnostic_status.json")<<"{\"status\":\"FINITE\",\"steps\":205,\"phase\":\"after_boundaries\"}\n";
  }
};
