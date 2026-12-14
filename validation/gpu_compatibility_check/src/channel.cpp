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
int main(int argc,char**argv){try{
  const bool allocateOnly=argc>1&&std::string(argv[1])=="--allocate-only";
  const bool bouzidi=argc>1&&std::string(argv[1])=="--bouzidi";
  initialize(&argc,&argv);singleton::directories().setOutputDir("./openlb/");
  constexpr T H=.003,L=.012,rho=1060,dx=H/12,dt=.04/(12*12),mu0=.16,muinf=.0035;
  IndicatorCuboid2D<T> domain(Vector<T,2>{L,H},Vector<T,2>{0.,0.});Mesh<T,2> mesh(domain,dx,1);mesh.setOverlap(2);
  SuperGeometry<T,2> geo(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);geo.rename(0,2);geo.rename(2,1,{1,1});
  IndicatorCuboid2D<T> inlet(Vector<T,2>{dx/2,H},Vector<T,2>{-dx/4,0.});IndicatorCuboid2D<T> outlet(Vector<T,2>{dx/2,H},Vector<T,2>{L-dx/4,0.});
  geo.rename(2,3,1,inlet);geo.rename(2,4,1,outlet);geo.clean();geo.innerClean();geo.checkForErrors();
#ifdef EXPECT_GPU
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
  dynamics::set<Dyn<T,D>>(lattice,geo,1);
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
#ifdef EXPECT_GPU
  cudaDeviceSynchronize();
#endif
  auto start=std::chrono::steady_clock::now();for(int i=0;i<200;++i)lattice.collideAndStream();
#ifdef EXPECT_GPU
  if(cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("CUDA runtime failure");
#endif
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();lattice.setProcessingContext(ProcessingContext::Evaluation);
  std::ofstream f("field.csv");f<<std::setprecision(17)<<"ix,iy,ux_m_per_s,uy_m_per_s,rho_lattice,mu_Pa_s\n";
  for(int x=0;x<block.getNx();++x)for(int y=0;y<block.getNy();++y){auto cell=block.get(x,y);T r,u[2];cell.computeRhoU(r,u);T w=cell.template getField<descriptors::OMEGA>();f<<x<<','<<y<<','<<u[0]*dx/dt<<','<<u[1]*dx/dt<<','<<r<<','<<(1/w-.5)/3*rho*dx*dx/dt<<'\n';}
  std::ofstream("timing.json")<<std::setprecision(17)<<"{\"steps\":200,\"physical_time_s\":"<<200*dt<<",\"collision_stream_seconds\":"<<seconds<<",\"double_precision\":true}\n";
  return 0;
}catch(const std::exception&e){std::cerr<<"COMPATIBILITY FAILURE: "<<e.what()<<std::endl;return 2;}}
