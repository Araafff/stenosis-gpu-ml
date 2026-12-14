// Bounded transient compatibility check. No steady-flow accuracy claim.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#ifdef USE_PILOT
#include "pilot_dynamics.h"
#include "local_end_boundaries.h"
#endif
using namespace olb;using T=double;
#ifdef USE_PILOT
using D=descriptors::D2Q9<descriptors::OMEGA,descriptors::BOUZIDI_DISTANCE,pilot::COLLISION_GAMMA,pilot::COLLISION_OMEGA>;
template<typename A,typename B>using Dyn=pilot::RecordedDynamics<A,B>;
#else
using D=descriptors::D2Q9<descriptors::OMEGA>;
template<typename A,typename B>using Dyn=CarreauYasudaBGKdynamics<A,B>;
#endif
#include "cy_boundary_capture.h"
int main(int argc,char**argv){try{
  const bool newtonian=false;
  const bool allocateOnly=argc>1&&std::string(argv[1])=="--allocate-only";
  const bool bouzidi=argc>1&&std::string(argv[1])=="--bouzidi";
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
#ifdef USE_PILOT
  if(bouzidi){boundary::set<boundary::BounceBack>(lattice,geo,2);setBouzidiBoundary(lattice,geo,2,domain,{1});}
  else boundary::set<pilot_end::Velocity>(lattice,geo,2);
  boundary::set<pilot_end::Pressure>(lattice,geo,3);boundary::set<pilot_end::Pressure>(lattice,geo,4);
#else
  boundary::set<boundary::InterpolatedVelocity<T,D,Dyn<T,D>>>(lattice,geo,2);
  boundary::set<boundary::InterpolatedPressure<T,D,Dyn<T,D>>>(lattice,geo,3);boundary::set<boundary::InterpolatedPressure<T,D,Dyn<T,D>>>(lattice,geo,4);
#endif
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
  DebugCapture capture(block,geo,dx,dt);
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
}catch(const std::exception&e){std::cerr<<"CY_DEBUG_STOP: "<<e.what()<<std::endl;return 2;}}
