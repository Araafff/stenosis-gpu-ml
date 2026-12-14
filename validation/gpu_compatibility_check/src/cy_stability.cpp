// Bounded transient compatibility check. No steady-flow accuracy claim.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
using namespace olb;using T=double;
using D=descriptors::D2Q9<descriptors::OMEGA>;
template<typename A,typename B>using Dyn=CarreauYasudaBGKdynamics<A,B>;
#include "cy_stability_boundary.h"
#include "cy_stability_capture.h"
int main(int argc,char**argv){try{
  const bool newtonian=false;
  const bool originalBoundary=argc>1&&std::string(argv[1])=="--original-boundary";
  const bool allocateOnly=argc>1&&std::string(argv[1])=="--allocate-only";
  initialize(&argc,&argv);singleton::directories().setOutputDir("./openlb/");
  constexpr T H=.003,L=.012,rho=1060,dx=H/12,dt=.04/(12*12),muinf=.0035; const T mu0=newtonian?muinf:.16;
  IndicatorCuboid2D<T> domain(Vector<T,2>{L,H},Vector<T,2>{0.,0.});Mesh<T,2> mesh(domain,dx,1);mesh.setOverlap(2);
  SuperGeometry<T,2> geo(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);geo.rename(0,2);geo.rename(2,1,{1,1});
  IndicatorCuboid2D<T> inlet(Vector<T,2>{dx/2,H},Vector<T,2>{-dx/4,0.});IndicatorCuboid2D<T> outlet(Vector<T,2>{dx/2,H},Vector<T,2>{L-dx/4,0.});
  geo.rename(2,3,1,inlet);geo.rename(2,4,1,outlet);geo.clean();geo.innerClean();geo.checkForErrors();
#ifdef EXPECT_GPU
  static_assert(gpu::cyclicStrategyFor(Platform::GPU_CUDA)==gpu::CyclicStrategy::Branching,"Non-VMM branching is mandatory");
  std::cout<<"NON_VMM_BRANCHING_COMPILED\n";
  size_t freeBefore,total;cudaMemGetInfo(&freeBefore,&total);
#endif
  SuperLattice<T,D> lattice(mesh);auto& block=lattice.getBlock(0);
#ifdef EXPECT_GPU
  if(block.getPlatform()!=Platform::GPU_CUDA)throw std::runtime_error("GPU_CUDA block required; CPU fallback refused");
  size_t freeAfter;cudaMemGetInfo(&freeAfter,&total);if(freeAfter>=freeBefore)throw std::runtime_error("GPU allocation not observed");
  if(freeBefore-freeAfter>512ULL*1024*1024)throw std::runtime_error("512 MiB allocation budget exceeded");
  std::cout<<"GPU_BLOCK_ALLOCATION_CONFIRMED bytes="<<freeBefore-freeAfter<<"\n";
#else
  if(block.getPlatform()!=Platform::CPU_SISD)throw std::runtime_error("Expected isolated CPU_SISD block");
  std::cout<<"CPU_BLOCK_CONFIRMED\n";
#endif
  if(allocateOnly){std::ofstream("allocation.json")<<"{\"OpenLB_population_allocation\":true,\"steps\":0}\n";return 0;}
  lattice.setUnitConverter<UnitConverter<T,D>>(dx,dt,H,.005,mu0/rho,rho);
  if(newtonian)dynamics::set<BGKdynamics<T,D>>(lattice,geo,1);else dynamics::set<Dyn<T,D>>(lattice,geo,1);
  if(originalBoundary){
    boundary::set<boundary::InterpolatedVelocity<T,D,Dyn<T,D>>>(lattice,geo,2);
    boundary::set<boundary::InterpolatedPressure<T,D,Dyn<T,D>>>(lattice,geo,3);
    boundary::set<boundary::InterpolatedPressure<T,D,Dyn<T,D>>>(lattice,geo,4);
  }else{
    boundary::set<cy_stability::Velocity<T,D,Dyn<T,D>>>(lattice,geo,2);
    boundary::set<cy_stability::Pressure<T,D,Dyn<T,D>>>(lattice,geo,3);
    boundary::set<cy_stability::Pressure<T,D,Dyn<T,D>>>(lattice,geo,4);
  }
  lattice.setParameter<descriptors::OMEGA>(1/(.5+3*mu0/rho*dt/(dx*dx)));
  lattice.setParameter<visco::MU_ZERO>(mu0/rho*dt/(dx*dx));lattice.setParameter<visco::MU_INF>(muinf/rho*dt/(dx*dx));
  lattice.setParameter<visco::LAMBDA>(8.2/dt);lattice.setParameter<visco::A>(.64);lattice.setParameter<visco::N>(.2128);
  AnalyticalConst2D<T,T> zero(T{0},T{0}),one(T{1}),omega(1/(.5+3*mu0/rho*dt/(dx*dx)));
  for(int m:{1,2,3,4}){lattice.defineU(geo,m,zero);lattice.iniEquilibrium(geo,m,one,zero);}
  lattice.defineField<descriptors::OMEGA>(geo.getMaterialIndicator({1,2,3,4}),omega);
  // Pressure-driven startup, identical CPU/GPU initial and boundary states.
  AnalyticalConst2D<T,T> pin(1+3*.1/(rho*(dx/dt)*(dx/dt)));lattice.defineRho(geo,3,pin);lattice.iniEquilibrium(geo,3,pin,zero);
  lattice.initialize();lattice.setStatisticsOff();
  if(lattice.getLoadBalancer().size()!=1)throw std::runtime_error("Stage debug requires exactly one local block");
  std::ofstream config("run_configuration.json");config<<std::setprecision(17)
    <<"{\"double_precision\":true,\"N\":12,\"nx\":"<<block.getNx()<<",\"ny\":"<<block.getNy()
    <<",\"H_m\":"<<H<<",\"L_m\":"<<L<<",\"rho_kg_m3\":"<<rho<<",\"dx_m\":"<<dx<<",\"dt_s\":"<<dt
    <<",\"steps\":205,\"duration_s\":"<<205*dt<<",\"mu_zero_Pa_s\":"<<mu0<<",\"mu_inf_Pa_s\":"<<muinf
    <<",\"lambda_s\":8.2,\"a\":0.64,\"n\":0.2128,\"pin_Pa\":0.1,\"pout_Pa\":0"
    <<",\"nu_zero_lattice\":"<<mu0/rho*dt/(dx*dx)<<",\"nu_inf_lattice\":"<<muinf/rho*dt/(dx*dx)
    <<",\"tau_zero\":"<<.5+3*mu0/rho*dt/(dx*dx)<<",\"tau_inf\":"<<.5+3*muinf/rho*dt/(dx*dx)
    <<",\"lambda_lattice\":"<<8.2/dt<<",\"rho_in_lattice\":"<<1+3*.1/(rho*(dx/dt)*(dx/dt))
    <<",\"rho_out_lattice\":1,\"initial_velocity_m_s\":0,\"body_force\":false,\"local_CY_boundary\":"<<(!originalBoundary?"true":"false")<<"}\n";config.close();
  std::cout<<"CY_BOUNDARY_MODE="<<(originalBoundary?"original_fixed_parameter":"local_FD_CY")<<" dt="<<dt<<" duration="<<205*dt<<std::endl;
  StabilityCapture capture(block,geo,dx,dt);
  capture.check(0,"after_initialize");
  for(int step=1;step<=205;++step){
    capture.check(step,"before_collision");
    lattice.collide();
    capture.check(step,"after_collision");
    // Exact single-block stream sequence inspected in pinned superLattice.hh.
    // Statistics are disabled; no custom tasks/MPI/periodicity are configured.
    lattice.getCommunicator(stage::PreStream{}).communicate();
#ifdef EXPECT_GPU
    gpu::cuda::device::synchronizeOuterCollision();
#endif
    block.stream();
    capture.check(step,"after_stream_before_boundaries");
    lattice.executePostProcessors(stage::PostStream{});
    capture.check(step,"after_boundary_processors");
    lattice.executeCustomTasks(stage::PostStream{});
    lattice.getCommunicator(stage::PostPostProcess{}).communicate();
    capture.check(step,"after_boundaries");
  }
  capture.finish();return 0;
}catch(const std::exception&e){std::cerr<<"CY_STABILITY_STOP: "<<e.what()<<std::endl;return 2;}}
