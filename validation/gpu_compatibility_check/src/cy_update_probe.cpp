// N50 verification of the previously defined physical CY channel. Double only.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <omp.h>
using namespace olb;using T=double;
#include "cy_update_recording.h"
using D=descriptors::D2Q9<descriptors::OMEGA,update_trace::COLLISION_RECORD,update_trace::BOUNDARY_RECORD>;
#include "cy_update_boundary.h"
#include "cy_steady_fields.h"
#include "cy_update_capture.h"
using namespace steady;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
std::ofstream output(const char* path){std::ofstream f(path);f.exceptions(std::ios::failbit|std::ios::badbit);f<<std::setprecision(17);return f;}
struct Monitor {std::vector<double> wall;double pressureDrop,wallBottom,wallTop;};
Monitor monitor(const std::vector<Node>& f,int nx,int ny){
  auto node=[&](int x,int y){return f[x*ny+y];};Monitor m{};
  int count=0;
  for(int x=2*N;x<=8*N;++x){++count;
    for(int side=0;side<2;++side){int y=side?ny-1:0,sign=side?-1:1;
      double grad=(-3*node(x,y).ux+4*node(x,y+sign).ux-node(x,y+2*sign).ux)/(2*DX);
      double w=node(x,y).mu*std::abs(grad);m.wall.push_back(w);if(side)m.wallTop+=w;else m.wallBottom+=w;
    }
  }
  m.wallBottom/=count;m.wallTop/=count;
  double left=0,right=0;for(int y=1;y<ny-1;++y){left+=node(2*N,y).rho;right+=node(8*N,y).rho;}
  m.pressureDrop=(left-right)/(ny-2)*RHO*(DX/DT)*(DX/DT)/3;
  return m;
}
double relativeChange(const std::vector<Node>& now,const std::vector<Node>& previous,bool viscosity){
  long double diff=0,norm=0;
  for(size_t i=0;i<now.size();++i){if(viscosity){diff+=(now[i].mu-previous[i].mu)*(now[i].mu-previous[i].mu);norm+=now[i].mu*now[i].mu;}
    else {diff+=(now[i].ux-previous[i].ux)*(now[i].ux-previous[i].ux)+(now[i].uy-previous[i].uy)*(now[i].uy-previous[i].uy);norm+=now[i].ux*now[i].ux+now[i].uy*now[i].uy;}}
  return norm>0?std::sqrt(double(diff/norm)):1.;
}
double wallChange(const std::vector<double>& a,const std::vector<double>& b,int side){
  long double diff=0,norm=0;for(size_t j=side;j<a.size();j+=2){diff+=(a[j]-b[j])*(a[j]-b[j]);norm+=a[j]*a[j];}
  return norm>0?std::sqrt(double(diff/norm)):1.;
}
int main(int argc,char**argv){try{
  const auto totalStart=Clock::now();static_assert(sizeof(T)==8&&std::numeric_limits<T>::digits==53);
  const bool control=argc==2&&std::string(argv[1])=="--control";
  const int fixedSteps=0;
  if(argc>2||(argc==2&&!control))throw std::runtime_error("Only optional --control accepted; this probe is bounded to32 steps");
  omp_set_num_threads(8);initialize(&argc,&argv);singleton::directories().setOutputDir("./openlb/");
  IndicatorCuboid2D<T> domain(Vector<T,2>{L,H},Vector<T,2>{0.,0.});Mesh<T,2> mesh(domain,DX,1);mesh.setOverlap(2);
  SuperGeometry<T,2> geo(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);geo.rename(0,2);geo.rename(2,1,{1,1});
  IndicatorCuboid2D<T> inlet(Vector<T,2>{DX/2,H},Vector<T,2>{-DX/4,0.}),outlet(Vector<T,2>{DX/2,H},Vector<T,2>{L-DX/4,0.});
  geo.rename(2,3,1,inlet);geo.rename(2,4,1,outlet);geo.clean();geo.innerClean();geo.checkForErrors();
#ifdef EXPECT_GPU
  static_assert(gpu::cyclicStrategyFor(Platform::GPU_CUDA)==gpu::CyclicStrategy::Branching);
  std::cout<<"NON_VMM_BRANCHING_COMPILED\n";size_t freeBefore,total;cudaCheck(cudaMemGetInfo(&freeBefore,&total),"GPU memory query");
#endif
  SuperLattice<T,D> lattice(mesh);auto&block=lattice.getBlock(0);
  if(lattice.getLoadBalancer().size()!=1||block.getNx()!=10*N+1||block.getNy()!=N+1)throw std::runtime_error("Expected one N50 physical channel block");
#ifdef EXPECT_GPU
  if(block.getPlatform()!=Platform::GPU_CUDA)throw std::runtime_error("GPU_CUDA required; CPU fallback refused");
  size_t freeAfter;cudaCheck(cudaMemGetInfo(&freeAfter,&total),"GPU allocation query");
  if(freeAfter>=freeBefore||freeBefore-freeAfter>512ULL*1024*1024)throw std::runtime_error("GPU block allocation missing or exceeds512MiB");
  std::cout<<"GPU_BLOCK_ALLOCATION_CONFIRMED bytes="<<freeBefore-freeAfter<<std::endl;
  const char* backend="GPU_CUDA";
#else
  if(block.getPlatform()!=Platform::CPU_SISD)throw std::runtime_error("CPU_SISD expected");
  std::cout<<"CPU_BLOCK_CONFIRMED threads="<<omp_get_max_threads()<<std::endl;const char* backend="CPU_SISD_OMP8";
#endif
  int inCount=0,outCount=0;auto&g=geo.getBlockGeometry(0);
  for(int x=0;x<block.getNx();++x)for(int y=0;y<block.getNy();++y){inCount+=g.get(x,y)==3;outCount+=g.get(x,y)==4;}
  if(inCount!=N-1||outCount!=N-1)throw std::runtime_error("Pressure node count mismatch");
  if(std::abs(g.getPhysR({0,0})[0])>1e-12||std::abs(g.getPhysR({0,0})[1])>1e-12||std::abs(g.getPhysR({10*N,N})[0]-L)>1e-12||std::abs(g.getPhysR({10*N,N})[1]-H)>1e-12)throw std::runtime_error("Physical plane mismatch");
  lattice.setUnitConverter<UnitConverter<T,D>>(DX,DT,H,.004,MU0/RHO,RHO);
  if(control){
    using Dynamics=CarreauYasudaBGKdynamics<T,D>;
    dynamics::set<Dynamics>(lattice,geo,1);
    boundary::set<cy_stability::Velocity<T,D,Dynamics>>(lattice,geo,2);
    boundary::set<cy_stability::Pressure<T,D,Dynamics>>(lattice,geo,3);boundary::set<cy_stability::Pressure<T,D,Dynamics>>(lattice,geo,4);
  }else{
    using Dynamics=update_trace::Dynamics<T,D>;
    dynamics::set<Dynamics>(lattice,geo,1);
    boundary::set<update_trace::Velocity<T,D,Dynamics>>(lattice,geo,2);
    boundary::set<update_trace::Pressure<T,D,Dynamics>>(lattice,geo,3);boundary::set<update_trace::Pressure<T,D,Dynamics>>(lattice,geo,4);
  }
  double omega0=1/(.5+3*MU0/RHO*DT/(DX*DX));
  lattice.setParameter<descriptors::OMEGA>(omega0);
  lattice.setParameter<visco::MU_ZERO>(MU0/RHO*DT/(DX*DX));lattice.setParameter<visco::MU_INF>(MUINF/RHO*DT/(DX*DX));
  lattice.setParameter<visco::LAMBDA>(LAMBDA/DT);lattice.setParameter<visco::A>(A);lattice.setParameter<visco::N>(NEXP);
  AnalyticalConst2D<T,T> zero(T{0},T{0}),one(T{1}),omega(omega0);
  for(int material:{1,2,3,4}){lattice.defineU(geo,material,zero);lattice.iniEquilibrium(geo,material,one,zero);}
  lattice.defineField<descriptors::OMEGA>(geo.getMaterialIndicator({1,2,3,4}),omega);
  double rhoIn=1+3*PIN/(RHO*(DX/DT)*(DX/DT));AnalyticalConst2D<T,T> pin(rhoIn),pout(T{1});
  lattice.defineRho(geo,3,pin);lattice.iniEquilibrium(geo,3,pin,zero);lattice.defineRho(geo,4,pout);lattice.iniEquilibrium(geo,4,pout,zero);
  lattice.initialize();lattice.setStatisticsOff();synchronize();
  {
    auto c=output("run_configuration.json");c<<"{\"N\":"<<N<<",\"nx\":"<<block.getNx()<<",\"ny\":"<<block.getNy()
      <<",\"H_m\":"<<H<<",\"L_m\":"<<L<<",\"rho_kg_m3\":"<<RHO<<",\"pin_Pa\":"<<PIN<<",\"pout_Pa\":"<<POUT
      <<",\"mu_zero_Pa_s\":"<<MU0<<",\"mu_inf_Pa_s\":"<<MUINF<<",\"lambda_s\":"<<LAMBDA<<",\"a\":"<<A<<",\"n\":"<<NEXP
      <<",\"dx_m\":"<<DX<<",\"dt_s\":"<<DT<<",\"tau_zero\":"<<1/omega0<<",\"tau_inf\":"<<.5+3*MUINF/RHO*DT/(DX*DX)
      <<",\"lambda_lattice\":"<<LAMBDA/DT<<",\"rho_in_lattice\":"<<rhoIn<<",\"rho_out_lattice\":1,\"initial_velocity_m_s\":0,\"body_force\":false"
      <<",\"double_precision\":true,\"local_CY_boundary\":true,\"backend\":\""<<backend<<"\",\"threads\":"<<omp_get_max_threads()
      <<",\"maximum_physical_time_s\":0.00064,\"monitor_interval_s\":0.1,\"required_consecutive_checks\":5,\"convergence_tolerance\":1e-8,\"fixed_steps\":"<<fixedSteps<<"}\n";
  }
  {
    auto geom=output("geometry.csv");geom<<"ix,iy,material\n";
    for(int x=0;x<block.getNx();++x)for(int y=0;y<block.getNy();++y)geom<<x<<','<<y<<','<<g.get(x,y)<<'\n';
  }
  Fields fields(block);fields.check(0,geo);TraceDump trace(block);trace.capture(0,"after_initialize");
  int completed=0,phase=0;std::string command;
  while(std::getline(std::cin,command)){
    if(command=="quit"){std::ofstream("probe_status.json")<<"{\"status\":\"BOUNDED_TRACE_FINISHED\",\"completed_steps\":"<<completed<<",\"physical_time_s\":"<<std::setprecision(17)<<completed*DT<<"}\n";return 0;}
    if(control&&command.rfind("run ",0)==0){
      int count=std::stoi(command.substr(4));if(count<1||count>32||completed)throw std::runtime_error("Control bound/order violated");
      for(int j=1;j<=count;++j){lattice.collideAndStream();synchronize();fields.check(j,geo);}completed=count;trace.capture(completed,"after_completed");continue;
    }
    if(control)throw std::runtime_error("Control accepts only run count and quit");
    if(command=="begin"&&phase==0&&completed<32){phase=1;trace.capture(completed+1,"before_collision");}
    else if(command=="collide"&&phase==1){lattice.collide();synchronize();phase=2;trace.capture(completed+1,"after_collision");}
    else if(command=="stream"&&phase==2){
      lattice.getCommunicator(stage::PreStream{}).communicate();
#ifdef EXPECT_GPU
      gpu::cuda::device::synchronizeOuterCollision();
#endif
      block.stream();synchronize();phase=3;trace.capture(completed+1,"after_stream_before_boundaries");
    }else if(command=="boundary"&&phase==3){lattice.executePostProcessors(stage::PostStream{});synchronize();phase=4;trace.capture(completed+1,"after_boundary_processors");}
    else if(command=="complete"&&phase==4){lattice.executeCustomTasks(stage::PostStream{});lattice.getCommunicator(stage::PostPostProcess{}).communicate();synchronize();++completed;fields.check(completed,geo);phase=0;trace.capture(completed,"after_completed");}
    else throw std::runtime_error("Trace command order/bound violated: "+command);
  }
  throw std::runtime_error("Trace controller disconnected before quit");
}catch(const std::exception&e){std::cerr<<"CY_UPDATE_TRACE_STOP: "<<e.what()<<std::endl;return 2;}}
