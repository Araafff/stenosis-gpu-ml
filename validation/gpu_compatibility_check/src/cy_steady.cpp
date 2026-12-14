// N50 verification of the previously defined physical CY channel. Double only.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <omp.h>
using namespace olb;using T=double;using D=descriptors::D2Q9<descriptors::OMEGA>;
#include "cy_stability_boundary.h"
#include "cy_steady_fields.h"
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
  const int fixedSteps=argc==2?std::stoi(argv[1]):0;
  if(argc>2||fixedSteps<0||fixedSteps>maxSteps||fixedSteps%monitorSteps)throw std::runtime_error("Optional step count must be a 0.1s monitor multiple, <=500000; no grid override");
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
  using Dynamics=CarreauYasudaBGKdynamics<T,D>;
  dynamics::set<Dynamics>(lattice,geo,1);
  boundary::set<cy_stability::Velocity<T,D,Dynamics>>(lattice,geo,2);
  boundary::set<cy_stability::Pressure<T,D,Dynamics>>(lattice,geo,3);boundary::set<cy_stability::Pressure<T,D,Dynamics>>(lattice,geo,4);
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
      <<",\"maximum_physical_time_s\":10,\"monitor_interval_s\":0.1,\"required_consecutive_checks\":5,\"convergence_tolerance\":1e-8,\"fixed_steps\":"<<fixedSteps<<"}\n";
  }
  Fields fields(block);fields.check(0,geo);auto previous=fields.snapshot();
  for(auto q:previous)if(std::hypot(q.ux,q.uy)>1e-12)throw std::runtime_error("Initial field not at rest");
  auto previousMonitor=monitor(previous,fields.nx,fields.ny);
  auto history=output("convergence_history.csv");
  history<<"step,time_s,velocity_relative_L2_change,viscosity_relative_L2_change,bottom_WSS_relative_L2_change,top_WSS_relative_L2_change,pressure_drop_change_over_reference,consecutive_checks,max_Mach,rho_min,rho_max,mu_min_Pa_s,mu_max_Pa_s,omega_min,omega_max,bottom_WSS_Pa,top_WSS_Pa,interior_pressure_drop_Pa,advance_s,diagnostics_s\n";
  int step=0,consecutive=0,firstConvergedStep=0;double advanceSeconds=0,diagnosticSeconds=0,firstStepSeconds=0;
  double velocityChange=1,viscosityChange=1,bottomChange=1,topChange=1,pressureChange=1;
  const int stop=fixedSteps?fixedSteps:maxSteps;
  for(step=1;step<=stop;++step){
    // Every completed timestep is checked. Timed advancement excludes field
    // diagnostics, output, initialization and compilation, and includes GPU
    // completion synchronization. No asynchronous launch-only timing.
    synchronize();const auto start=Clock::now();lattice.collideAndStream();synchronize();double seconds=elapsed(start);advanceSeconds+=seconds;if(step==1)firstStepSeconds=seconds;
    const auto checkStart=Clock::now();fields.check(step,geo);
    if(step%monitorSteps){diagnosticSeconds+=elapsed(checkStart);continue;}
    auto now=fields.snapshot();auto current=monitor(now,fields.nx,fields.ny);
    velocityChange=relativeChange(now,previous,false);viscosityChange=relativeChange(now,previous,true);
    bottomChange=wallChange(current.wall,previousMonitor.wall,0);topChange=wallChange(current.wall,previousMonitor.wall,1);
    pressureChange=std::abs(current.pressureDrop-previousMonitor.pressureDrop)/((PIN-POUT)*.6);
    bool passed=velocityChange<TOL&&viscosityChange<TOL&&bottomChange<TOL&&topChange<TOL&&pressureChange<TOL;
    consecutive=passed?consecutive+1:0;if(consecutive>=requiredChecks&&!firstConvergedStep)firstConvergedStep=step;
    previous=std::move(now);previousMonitor=std::move(current);diagnosticSeconds+=elapsed(checkStart);
    const auto&s=fields.last;
    history<<step<<','<<step*DT<<','<<velocityChange<<','<<viscosityChange<<','<<bottomChange<<','<<topChange<<','<<pressureChange<<','<<consecutive<<','<<s.mach<<','<<s.rmin<<','<<s.rmax<<','<<s.mumin<<','<<s.mumax<<','<<s.wmin<<','<<s.wmax<<','<<previousMonitor.wallBottom<<','<<previousMonitor.wallTop<<','<<previousMonitor.pressureDrop<<','<<advanceSeconds<<','<<diagnosticSeconds<<'\n';history.flush();
    std::cout<<"N50 t="<<step*DT<<" changes(u,mu,w0,w1,dp)="<<velocityChange<<','<<viscosityChange<<','<<bottomChange<<','<<topChange<<','<<pressureChange<<" consecutive="<<consecutive<<" advance_s="<<advanceSeconds<<std::endl;
    if(!fixedSteps&&consecutive>=requiredChecks)break;
  }
  if(step>stop)step=stop;
  bool converged=consecutive>=requiredChecks;const auto writeStart=Clock::now();auto final=fields.snapshot();
  {
    auto f=output("raw_field.csv");f<<"ix,iy,x_m,y_m,material,rho_lattice,ux_m_per_s,uy_m_per_s,gauge_pressure_Pa,density_kg_per_m3,shear_rate_stress_per_s,dynamic_viscosity_Pa_s,omega,raw_rho_lattice,raw_ux_m_per_s,raw_uy_m_per_s\n";
    for(int x=0;x<fields.nx;++x)for(int y=0;y<fields.ny;++y){const auto&q=final[x*fields.ny+y];auto pos=g.getPhysR({x,y});
      f<<x<<','<<y<<','<<pos[0]<<','<<pos[1]<<','<<g.get(x,y)<<','<<q.rho<<','<<q.ux<<','<<q.uy<<','<<(q.rho-1)*RHO*(DX/DT)*(DX/DT)/3<<','<<RHO*q.rho<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<','<<q.rawRho<<','<<q.rawUx<<','<<q.rawUy<<'\n';}
  }
  double outputSeconds=elapsed(writeStart);auto status=output("run_status.json");
  status<<"{\"status\":\""<<(converged?"CONVERGED":"MAXIMUM_TIME_OR_MATCHED_STEPS_WITHOUT_CONVERGENCE")<<"\",\"converged\":"<<(converged?"true":"false")
    <<",\"steps\":"<<step<<",\"physical_time_s\":"<<step*DT<<",\"consecutive_passes\":"<<consecutive<<",\"first_converged_step\":"<<firstConvergedStep
    <<",\"completed_states_checked\":"<<step+1<<",\"maximum_Mach\":"<<fields.maximumMach<<",\"maximum_relative_density_range\":"<<fields.maximumDensityRange
    <<",\"advance_synchronized_s\":"<<advanceSeconds<<",\"first_step_s\":"<<firstStepSeconds<<",\"diagnostics_s\":"<<diagnosticSeconds<<",\"final_output_s\":"<<outputSeconds
    <<",\"total_program_s\":"<<elapsed(totalStart)<<",\"MLUPS_advance\":"<<double(fields.nx*fields.ny)*step/advanceSeconds/1e6<<"}\n";
  return converged?0:2;
}catch(const std::exception&e){std::cerr<<"CY_STEADY_STOP: "<<e.what()<<std::endl;return 2;}}
