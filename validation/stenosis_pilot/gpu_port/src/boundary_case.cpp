// Short boundary-port test, never a steady pilot run or dataset generator.
#include <olb.h>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <sstream>
#include <limits>
#include <omp.h>
#include "pilot_config.h"
#include "pilot_dynamics.h"
#include "geometry_and_wss.h"
#include "audit_fields.h"
#include "startup_ramp.h"
using namespace olb;using T=double;
using D=descriptors::D2Q9<descriptors::OMEGA,descriptors::BOUZIDI_DISTANCE,pilot::COLLISION_GAMMA,pilot::COLLISION_OMEGA,
                        port::END_APPLY_COUNT,port::WALL_APPLY_COUNT,port::WALL_RESIDUAL_RATIO,port::WALL_EXPECTED,port::TARGET_INLET_U,port::INLET_APPLIED_FACTOR>;
#ifdef LEGACY_BOUNDARIES
#include "legacy_end_boundaries.h"
#else
#include "cuda_end_boundaries.h"
#endif
#include "field_capture.h"
namespace fs=std::filesystem;
std::ofstream output(const char*name){std::ofstream f(name);f.exceptions(std::ios::failbit|std::ios::badbit);f<<std::setprecision(17);return f;}
inline void synchronizeDevice(){
#ifdef EXPECT_GPU
  port::cudaCheck(cudaDeviceSynchronize(),"GPU completion");
#endif
}
struct Inlet:AnalyticalF2D<T,T>{
  std::vector<double> values;
  explicit Inlet(const std::string&path):AnalyticalF2D<T,T>(2){std::ifstream f(path);if(!f)throw std::runtime_error("Missing preserved inlet profile");std::string line;
    while(std::getline(f,line)){if(line.empty()||line[0]=='#')continue;std::istringstream r(line);double y,u;if(!(r>>y>>u)||!std::isfinite(y)||!std::isfinite(u)||u<0||std::abs(y-values.size()*port::DX)>1e-13)throw std::runtime_error("Invalid saved inlet data");values.push_back(u);}
    if(values.size()!=port::N+1||values.front()!=0||values.back()!=0)throw std::runtime_error("Inlet count/endpoints changed");
    long double q=0;for(int j=0;j<=port::N;++j)q+=(j==0||j==port::N?.5:1)*values[j]*port::DX;
    if(std::abs(double(q)-physical::Q)>physical::Q*1e-11)throw std::runtime_error("Preserved inlet flux does not match original pilot");
  }
  bool operator()(T out[],const T point[])override{int iy=std::llround(point[1]/port::DX);if(iy<0||iy>port::N)throw std::runtime_error("Inlet query outside channel");out[0]=values[iy]*port::DT/port::DX;out[1]=0;return true;}
};
int main(int argc,char**argv){try{
  static_assert(sizeof(T)==8&&std::numeric_limits<T>::digits==53);
  if(argc!=4)throw std::runtime_error("Usage: boundary_case Newtonian|CY straight|stenosis40 preserved_inlet.dat");
  bool newtonian=std::string(argv[1])=="Newtonian";if(!newtonian&&std::string(argv[1])!="CY")throw std::runtime_error("Unsupported model");
  bool straight=std::string(argv[2])=="straight";if(!straight&&std::string(argv[2])!="stenosis40")throw std::runtime_error("Unsupported bounded geometry");
  Inlet inlet(argv[3]);omp_set_num_threads(8);initialize(&argc,&argv);singleton::directories().setOutputDir("./openlb/");
  constexpr T H=physical::H,dx=port::DX,dt=port::DT;const T xmin=physical::BASE_MIN*H,xmax=physical::BASE_MAX*H,reduction=straight?0:.4;
  const T mu0=newtonian?physical::MUN:physical::MU0,muinf=newtonian?physical::MUN:physical::MUINF;
#ifdef LEGACY_BOUNDARIES
  constexpr bool legacy=true;const char*variant="original_host_callbacks";
#else
  constexpr bool legacy=false;const char*variant="ported_typed_callbacks";
#endif
  IndicatorCuboid2D<T>box(Vector<T,2>{xmax-xmin,H},Vector<T,2>{xmin,0.});Mesh<T,2>mesh(box,dx,1);mesh.setOverlap(2);
  SuperGeometry<T,2>geometry(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);pilot::Shape channel(xmin,xmax,reduction);
  geometry.rename(0,2);geometry.rename(2,1,channel);
  IndicatorCuboid2D<T>inRegion(Vector<T,2>{dx/2,H},Vector<T,2>{xmin-dx/4,0.}),outRegion(Vector<T,2>{dx/2,H},Vector<T,2>{xmax-dx/4,0.});
  geometry.rename(1,3,inRegion);geometry.rename(1,4,outRegion);geometry.clean(false);geometry.checkForErrors(false);
#ifdef EXPECT_GPU
  static_assert(gpu::cyclicStrategyFor(Platform::GPU_CUDA)==gpu::CyclicStrategy::Branching,"Non-VMM allocation required");
  std::cout<<"NON_VMM_BRANCHING_COMPILED\n";size_t freeBefore,total;port::cudaCheck(cudaMemGetInfo(&freeBefore,&total),"GPU memory query");
#endif
  SuperLattice<T,D>lattice(mesh);auto&block=lattice.getBlock(0);auto&geo=geometry.getBlockGeometry(0);
  int nx=block.getNx(),ny=block.getNy();if(lattice.getLoadBalancer().size()!=1||nx!=20*port::N+1||ny!=port::N+1)throw std::runtime_error("Expected single N50 original base-domain block");
#ifdef EXPECT_GPU
  if(block.getPlatform()!=Platform::GPU_CUDA)throw std::runtime_error("GPU_CUDA block required; CPU fallback refused");size_t freeAfter;port::cudaCheck(cudaMemGetInfo(&freeAfter,&total),"GPU block allocation query");
  if(freeAfter>=freeBefore||freeBefore-freeAfter>512ULL*1024*1024)throw std::runtime_error("GPU block allocation not observed or exceeds512MiB");
  std::cout<<"GPU_BLOCK_ALLOCATION_CONFIRMED bytes="<<freeBefore-freeAfter<<std::endl;const char*backend="GPU_CUDA";
#else
  if(block.getPlatform()!=Platform::CPU_SISD)throw std::runtime_error("Expected isolated CPU_SISD");std::cout<<"CPU_BLOCK_CONFIRMED threads="<<omp_get_max_threads()<<std::endl;const char*backend="CPU_SISD_OMP8";
#endif
  lattice.setUnitConverter<UnitConverter<T,D>>(dx,dt,H,.05,mu0/physical::RHO,physical::RHO);
  dynamics::set<pilot::RecordedDynamics<T,D>>(lattice,geometry,1);
#ifdef LEGACY_BOUNDARIES
  boundary::set<pilot_end::Velocity>(lattice,geometry,3);boundary::set<pilot_end::Pressure>(lattice,geometry,4);
#else
  boundary::set<gpu_end::Velocity<T,D,pilot::RecordedDynamics<T,D>>>(lattice,geometry,3);boundary::set<gpu_end::Pressure<T,D,pilot::RecordedDynamics<T,D>>>(lattice,geometry,4);
#endif
  setBouzidiBoundary(lattice,geometry,2,channel,{1,3,4});
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y)if(geo.get(x,y)==3)
    block.addPostProcessor(typeid(stage::PreCollide),LatticeR<2>{x,y},meta::id<port::ApplyInletRamp>{});
  lattice.setParameter<port::INLET_RAMP_FACTOR>(0.);
  // Immutable full-target field; prescribed physical velocity is still zero.
  lattice.defineField<port::TARGET_INLET_U>(geometry.getMaterialIndicator(3),inlet);
  std::vector<int>materials(nx*ny);int inCount=0,outCount=0,links=0,wallCells=0;double maxWallError=0;
  auto linkFile=output("wall_link_audit.csv");linkFile<<"ix,iy,x_m,y_m,direction,analytical_fraction,configured_fraction\n";
  auto shapeFile=output("geometry.csv");shapeFile<<"ix,iy,x_m,y_m,material,bottom_wall_y_m,top_wall_y_m\n";
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){
    const int material=geo.get(x,y);materials[x*ny+y]=material;inCount+=material==3;outCount+=material==4;
    double b=pilot::bump(xmin+x*dx,reduction);shapeFile<<x<<','<<y<<','<<xmin+x*dx<<','<<y*dx<<','<<material<<','<<b<<','<<H-b<<'\n';
    if(material!=1)continue;bool linked=false;
    for(int i=1;i<D::q;++i){int cx=descriptors::c<D>(i,0),cy=descriptors::c<D>(i,1),sx=x+cx,sy=y+cy;
      if(sx<0||sx>=nx||sy<0||sy>=ny||geo.get(sx,sy)!=2)continue;
      T distance;Vector<T,2>origin{xmin+x*dx,y*dx},direction{cx*dx,cy*dx};
      if(!channel.distance(distance,origin,direction))throw std::runtime_error("Analytical curved-wall intersection failed");
      T expected=distance/std::hypot(direction[0],direction[1]);T actual=block.get(x,y).template getFieldComponent<descriptors::BOUZIDI_DISTANCE>(i);
      if(!(expected>0&&expected<=1+1e-12)||(!std::isfinite(actual)||std::abs(actual-expected)>1e-9))throw std::runtime_error("Bouzidi wall moved or bulk fallback detected");
      maxWallError=std::max(maxWallError,std::abs(expected-actual));++links;linked=true;
      linkFile<<x<<','<<y<<','<<origin[0]<<','<<origin[1]<<','<<i<<','<<expected<<','<<actual<<'\n';
    }
    if(linked){++wallCells;block.addPostProcessor(typeid(stage::PostStream),LatticeR<2>{x,y},meta::id<port::BeforeWall>{});block.addPostProcessor(typeid(stage::PostStream),LatticeR<2>{x,y},meta::id<port::AfterWall>{});}
  }
  linkFile.close();shapeFile.close();if(inCount!=port::N-1||outCount!=port::N-1||!links)throw std::runtime_error("Boundary node/link count mismatch");
  double omega0=1/(.5+3*mu0/physical::RHO*dt/(dx*dx));lattice.setParameter<descriptors::OMEGA>(omega0);
  lattice.setParameter<visco::MU_ZERO>(mu0/physical::RHO*dt/(dx*dx));lattice.setParameter<visco::MU_INF>(muinf/physical::RHO*dt/(dx*dx));
  lattice.setParameter<visco::LAMBDA>(physical::LAMBDA/dt);lattice.setParameter<visco::A>(physical::A);lattice.setParameter<visco::N>(physical::NEXP);
  AnalyticalConst2D<T,T>one(1.),zeroVelocity(T{0},T{0}),omega(omega0),zero(T{0});
  for(int m:{1,3,4}){lattice.defineU(geometry,m,zeroVelocity);lattice.iniEquilibrium(geometry,m,one,zeroVelocity);
    lattice.defineField<descriptors::OMEGA>(geometry.getMaterialIndicator(m),omega);lattice.defineField<pilot::COLLISION_OMEGA>(geometry.getMaterialIndicator(m),omega);
    lattice.defineField<pilot::COLLISION_GAMMA>(geometry.getMaterialIndicator(m),zero);lattice.defineField<port::END_APPLY_COUNT>(geometry.getMaterialIndicator(m),zero);
    lattice.defineField<port::WALL_APPLY_COUNT>(geometry.getMaterialIndicator(m),zero);lattice.defineField<port::WALL_RESIDUAL_RATIO>(geometry.getMaterialIndicator(m),zero);}
  lattice.defineField<port::INLET_APPLIED_FACTOR>(geometry.getMaterialIndicator({1,3,4}),zero);
  lattice.defineRho(geometry,4,one);lattice.initialize();lattice.setStatisticsOff();synchronizeDevice();
  port::Capture capture(block,geometry,inlet.values,legacy,mu0,muinf);auto initial=capture.snapshot();capture.initialCounters(initial);capture.check(0);
  double initialMax=0,maxDeviceWallError=0;
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){const auto&r=initial[x*ny+y];if(r.material==1||r.material==3||r.material==4)initialMax=std::max(initialMax,std::hypot(r.ux,r.uy));
    if(r.material!=1)continue;for(int i=1;i<9;++i){int sx=x+descriptors::c<D>(i,0),sy=y+descriptors::c<D>(i,1);if(sx<0||sx>=nx||sy<0||sy>=ny||geo.get(sx,sy)!=2)continue;
      T dist;Vector<T,2>origin{xmin+x*dx,y*dx},dir{descriptors::c<D>(i,0)*dx,descriptors::c<D>(i,1)*dx};if(!channel.distance(dist,origin,dir))throw std::runtime_error("Device wall audit intersection failed");maxDeviceWallError=std::max(maxDeviceWallError,std::abs(r.q[i]-dist/std::hypot(dir[0],dir[1])));}}
  if(initialMax>1e-12||maxDeviceWallError>1e-9)throw std::runtime_error("Initial rest or actual-device wall geometry check failed");
  auto config=output("configuration.json");config<<"{\"purpose\":\"boundary-port transient test, not full pilot verification\",\"model\":\""<<(newtonian?"Newtonian":"CY")<<"\",\"geometry\":\""<<(straight?"straight":"stenosis40")
    <<"\",\"N\":"<<port::N<<",\"nx\":"<<nx<<",\"ny\":"<<ny<<",\"steps\":"<<port::STEPS<<",\"dx_m\":"<<dx<<",\"dt_s\":"<<dt<<",\"final_time_s\":"<<port::STEPS*dt
    <<",\"ramp_steps\":"<<port::RAMP_STEPS<<",\"ramp_time_s\":"<<port::RAMP_STEPS*dt<<",\"full_target_steps\":"<<port::FULL_TARGET_STEPS<<",\"full_target_time_s\":"<<port::FULL_TARGET_STEPS*dt<<",\"ramp_law\":\"quintic_C2_10s3-15s4+6s5\""
    <<",\"H_m\":"<<H<<",\"xmin_m\":"<<xmin<<",\"xmax_m\":"<<xmax<<",\"rho_kg_m3\":"<<physical::RHO<<",\"inlet_q_m2_s\":"<<physical::Q
    <<",\"outlet_gauge_pressure_Pa\":0,\"reduction_fraction\":"<<reduction<<",\"mu0_Pa_s\":"<<mu0<<",\"muinf_Pa_s\":"<<muinf<<",\"lambda_s\":"<<physical::LAMBDA<<",\"a\":"<<physical::A<<",\"n\":"<<physical::NEXP
    <<",\"tau_min\":"<<.5+3*muinf/physical::RHO*dt/(dx*dx)<<",\"tau_max\":"<<1/omega0<<",\"lambda_lattice\":"<<physical::LAMBDA/dt<<",\"initial_max_u_m_s\":"<<initialMax
    <<",\"wall_links\":"<<links<<",\"wall_audit_cells\":"<<wallCells<<",\"host_wall_fraction_error\":"<<maxWallError<<",\"device_wall_fraction_error\":"<<maxDeviceWallError
    <<",\"backend\":\""<<backend<<"\",\"callback_variant\":\""<<variant<<"\",\"double_precision\":true,\"body_force\":false}";config.close();
  // Only the uniform scalar parameter changes each step. The native
  // PreCollide operator updates inlet momenta on CPU/GPU; no host population
  // transfers or imposed interior velocity profiles occur during startup.
  auto saveFields=[&](const char*filename){
    auto field=capture.snapshot();auto f=output(filename);f<<"ix,iy,x_m,y_m,material,rho_lattice,ux_m_s,uy_m_s,pressure_Pa,gamma_poststream_s_1,mu_after_boundary_Pa_s,omega_after_boundary,gamma_collision_s_1,mu_collision_Pa_s,omega_collision,end_apply_count,wall_apply_count,wall_residual_ratio\n";
  double curvedMax=0;for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){const auto&r=field[x*ny+y];if(r.material!=1&&r.material!=3&&r.material!=4)continue;
    if(x*dx>=7*H&&x*dx<=9*H)curvedMax=std::max(curvedMax,std::hypot(r.ux,r.uy));
    f<<x<<','<<y<<','<<xmin+x*dx<<','<<y*dx<<','<<r.material<<','<<r.rho<<','<<r.ux<<','<<r.uy<<','<<(r.rho-1)*physical::RHO*(dx/dt)*(dx/dt)/3<<','<<r.gamma<<','<<r.mu<<','<<r.omega<<','<<r.collisionGamma<<','<<r.collisionMu<<','<<r.collisionOmega<<','<<r.endCount<<','<<r.wallCount<<','<<r.wallRatio<<'\n';}f.close();return curvedMax;
  };
  auto history=output("diagnostics.csv");history<<"step,time_s,rho_min,rho_max,max_Mach,mu_min_Pa_s,mu_max_Pa_s,inlet_velocity_error_m_s,wall_population_residual_ratio,inlet_ramp_factor,expected_inlet_q_m2_s\n";
  double maxMach=0,maxDensity=0,maxWallRatio=0;
  for(int step=1;step<=port::STEPS;++step){
    const double factor=port::inletFactor(step);lattice.setParameter<port::INLET_RAMP_FACTOR>(factor);
    lattice.collideAndStream();synchronizeDevice();capture.check(step);
    const auto&s=capture.last;maxMach=std::max(maxMach,s.mach);maxDensity=std::max(maxDensity,s.rmax-s.rmin);maxWallRatio=std::max(maxWallRatio,s.wallRatio);
    if(step<=16||step%128==0){history<<step<<','<<step*dt<<','<<s.rmin<<','<<s.rmax<<','<<s.mach<<','<<s.mumin<<','<<s.mumax<<','<<s.endError<<','<<s.wallRatio<<','<<factor<<','<<factor*physical::Q<<'\n';history.flush();std::cout<<"BOUNDARY_TEST step="<<step<<"/"<<port::STEPS<<" Mach="<<s.mach<<" density_span="<<s.rmax-s.rmin<<" inlet_factor="<<factor<<std::endl;}
    if(step==port::RAMP_STEPS)saveFields("full_target_start_fields.csv");
    if(step==port::RAMP_STEPS+port::FULL_TARGET_STEPS/2)saveFields("full_target_mid_fields.csv");
  }
  double curvedMax=saveFields("final_fields.csv");
  auto status=output("case_status.json");status<<"{\"status\":\"BOUNDED_BOUNDARY_TEST_FINISHED\",\"completed_steps\":"<<port::STEPS<<",\"physical_time_s\":"<<port::STEPS*dt<<",\"completed_states_checked\":"<<port::STEPS+1
    <<",\"ramp_steps_completed\":"<<port::RAMP_STEPS<<",\"full_target_steps_completed\":"<<port::FULL_TARGET_STEPS<<",\"final_inlet_factor\":1,\"full_target_checkpoints\":[8192,10240,12288]"
    <<",\"maximum_Mach\":"<<maxMach<<",\"maximum_density_span\":"<<maxDensity<<",\"maximum_wall_residual_ratio\":"<<maxWallRatio<<",\"stenosis_region_max_u_m_s\":"<<curvedMax<<",\"steady_convergence_claimed\":false,\"full_pilot_verified\":false}\n";
  return 0;
}catch(const std::exception&e){std::cerr<<"BOUNDARY_PORT_STOP: "<<e.what()<<std::endl;return 2;}}
