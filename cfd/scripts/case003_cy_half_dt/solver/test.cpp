// Isolated case_003 CY timestep comparison. Physics and collision/boundary code unchanged.
#include <olb.h>
#ifndef EXPECT_GPU
#error "This steady pilot must be compiled with the GPU target; CPU execution is outside scope."
#endif
#include <fstream>
#include <chrono>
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
std::ofstream output(const char*name){std::ofstream f(std::string("../")+name);f.exceptions(std::ios::failbit|std::ios::badbit);f<<std::setprecision(17);return f;}
#include "trace.h"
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
  const auto totalStart=std::chrono::steady_clock::now();
  static_assert(sizeof(T)==8&&std::numeric_limits<T>::digits==53);
  if(argc!=8||std::string(argv[2])!="base")throw std::runtime_error("Usage: batch_case Newtonian|CY base inlet S full_length Umean case_id");
  const std::string caseId=argv[7];
  if(caseId!="case_003"||std::string(argv[1])!="CY")throw std::runtime_error("Only case_003 CY timestep test is authorized");
  if(caseId.size()!=8||caseId.substr(0,5)!="case_"||caseId.find_first_not_of("0123456789",5)!=std::string::npos)throw std::runtime_error("Invalid case identifier");
  const int caseNumber=std::stoi(caseId.substr(5));
  if(caseNumber<2||caseNumber>12)throw std::runtime_error("Only cases 002 through 012 are authorized");
  const double declaredS=std::stod(argv[4]),fullLength=std::stod(argv[5]),meanVelocity=std::stod(argv[6]);
  const double lengths[]{.003,.0045,.006},speeds[]{.01,.05,.10,.20};
  if(std::abs(declaredS-.20)>1e-14||std::abs(fullLength-lengths[(caseNumber-2)/4])>1e-14||std::abs(meanVelocity-speeds[(caseNumber-2)%4])>1e-14)throw std::runtime_error("Case geometry/flow does not match authorized plan");
  if(BATCH_DT_SCALE!=2)throw std::runtime_error("Wrong compiled timestep for this case");
  physical::Q=meanVelocity*physical::H;physical::HALFWIDTH=fullLength/(2*physical::H);
  static_assert(GRID_N==100);
  bool newtonian=std::string(argv[1])=="Newtonian";if(!newtonian&&std::string(argv[1])!="CY")throw std::runtime_error("Unsupported model");
  bool extended=std::string(argv[2])=="extended";
  if(!extended&&std::string(argv[2])!="base")throw std::runtime_error("Only base/extended40% geometry is supported");
  if(extended&&port::N!=200)throw std::runtime_error("Domain extension is restricted to N200");
  Inlet inlet(argv[3]);omp_set_num_threads(8);initialize(&argc,&argv);singleton::directories().setOutputDir("./openlb/");
  constexpr T H=physical::H,dx=port::DX,dt=port::DT;
  const T xmin=(extended?physical::EXT_MIN:physical::BASE_MIN)*H,xmax=(extended?physical::EXT_MAX:physical::BASE_MAX)*H,reduction=declaredS;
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
  int nx=block.getNx(),ny=block.getNy();if(lattice.getLoadBalancer().size()!=1||nx!=std::llround((xmax-xmin)/dx)+1||ny!=port::N+1)throw std::runtime_error("Expected one exact physical domain at the declared resolution");
#ifdef EXPECT_GPU
  if(block.getPlatform()!=Platform::GPU_CUDA)throw std::runtime_error("GPU_CUDA block required; CPU fallback refused");size_t freeAfter;port::cudaCheck(cudaMemGetInfo(&freeAfter,&total),"GPU block allocation query");
  if(freeAfter>=freeBefore||freeBefore-freeAfter>2048ULL*1024*1024)throw std::runtime_error("GPU block allocation not observed or exceeds2048MiB");
  std::cout<<"GPU_BLOCK_ALLOCATION_CONFIRMED bytes="<<freeBefore-freeAfter<<std::endl;const char*backend="GPU_CUDA";
#else
  if(block.getPlatform()!=Platform::CPU_SISD)throw std::runtime_error("Expected isolated CPU_SISD");std::cout<<"CPU_BLOCK_CONFIRMED threads="<<omp_get_max_threads()<<std::endl;const char*backend="CPU_SISD_OMP8";
#endif
  lattice.setUnitConverter<UnitConverter<T,D>>(dx,dt,H,meanVelocity,mu0/physical::RHO,physical::RHO);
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


  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){
    const int material=geo.get(x,y);materials[x*ny+y]=material;inCount+=material==3;outCount+=material==4;
    
    if(material!=1)continue;bool linked=false;
    for(int i=1;i<D::q;++i){int cx=descriptors::c<D>(i,0),cy=descriptors::c<D>(i,1),sx=x+cx,sy=y+cy;
      if(sx<0||sx>=nx||sy<0||sy>=ny||geo.get(sx,sy)!=2)continue;
      T distance;Vector<T,2>origin{xmin+x*dx,y*dx},direction{cx*dx,cy*dx};
      if(!channel.distance(distance,origin,direction))throw std::runtime_error("Analytical curved-wall intersection failed");
      T expected=distance/std::hypot(direction[0],direction[1]);T actual=block.get(x,y).template getFieldComponent<descriptors::BOUZIDI_DISTANCE>(i);
      if(!(expected>0&&expected<=1+1e-12)||(!std::isfinite(actual)||std::abs(actual-expected)>1e-9))throw std::runtime_error("Bouzidi wall moved or bulk fallback detected");
      maxWallError=std::max(maxWallError,std::abs(expected-actual));++links;linked=true;
      
    }
    if(linked){++wallCells;block.addPostProcessor(typeid(stage::PostStream),LatticeR<2>{x,y},meta::id<port::BeforeWall>{});block.addPostProcessor(typeid(stage::PostStream),LatticeR<2>{x,y},meta::id<port::AfterWall>{});}
  }
  if(inCount!=port::N-1||outCount!=port::N-1||!links)throw std::runtime_error("Boundary node/link count mismatch");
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

  const int monitorSteps=std::llround(physical::MONITOR/dt),maxSteps=std::llround(physical::MAX_TIME/dt);
  if(std::abs(monitorSteps*dt-.1)>1e-12||std::abs(maxSteps*dt-15.)>1e-12||std::abs(port::RAMP_STEPS*dt-.131072)>1e-12)throw std::runtime_error("Physical monitor, ramp or time bound changed");
  auto config=output("config.json");
  config<<"{\"scope\":\"CY-only case_003 timestep comparison; not production verification\",\"N\":"<<port::N<<",\"nx\":"<<nx<<",\"ny\":"<<ny
    <<",\"case_id\":\""<<caseId<<"\",\"full_stenosis_length_m\":"<<fullLength<<",\"centre_x_m\":"<<8*H<<",\"Umean_m_per_s\":"<<meanVelocity
    <<",\"model\":\""<<(newtonian?"Newtonian":"CY")<<"\",\"backend\":\"GPU_CUDA\",\"double_precision\":true,\"body_force\":false,\"extended\":"<<(extended?"true":"false")
    <<",\"dx_m\":"<<dx<<",\"dt_s\":"<<dt<<",\"xmin_m\":"<<xmin<<",\"xmax_m\":"<<xmax<<",\"H_m\":"<<H<<",\"rho_kg_m3\":"<<physical::RHO
    <<",\"reduction\":"<<reduction<<",\"reduction_fraction\":"<<reduction<<",\"target_q_m2_per_s\":"<<physical::Q<<",\"outlet_gauge_pressure_Pa\":0"
    <<",\"mu0_Pa_s\":"<<mu0<<",\"muinf_Pa_s\":"<<muinf<<",\"lambda_s\":"<<physical::LAMBDA<<",\"a\":"<<physical::A<<",\"n\":"<<physical::NEXP
    <<",\"tau_min\":"<<.5+3*muinf/physical::RHO*dt/(dx*dx)<<",\"tau_max\":"<<1/omega0<<",\"lambda_lattice\":"<<physical::LAMBDA/dt
    <<",\"initial_max_velocity_m_per_s\":"<<initialMax<<",\"wall_links\":"<<links<<",\"host_wall_fraction_error\":"<<maxWallError<<",\"device_wall_fraction_error\":"<<maxDeviceWallError
    <<",\"ramp_steps\":"<<port::RAMP_STEPS<<",\"ramp_time_s\":"<<port::RAMP_STEPS*dt<<",\"ramp_law\":\"quintic_C2_10s3-15s4+6s5\""
    <<",\"maximum_steps\":"<<maxSteps<<",\"max_time_s\":"<<physical::MAX_TIME<<",\"monitor_interval_s\":"<<physical::MONITOR
    <<",\"diagnostic_minimum_time_s\":5,\"equal_physical_interval_s\":2e-6,\"required_consecutive_checks\":"<<physical::CHECKS<<",\"source_version\":\"4b911c38b0f94b52eaed8639900aefa38910b687\",\"callback_variant\":\"ported_typed_callbacks\"}\n";config.close();
  auto nodes=[&](const std::vector<port::Row>&rows){std::vector<pilot::Node>f(rows.size());
    for(std::size_t i=0;i<rows.size();++i){const auto&r=rows[i];auto&q=f[i];q.material=r.material;
      if(r.material!=1&&r.material!=3&&r.material!=4)continue;
      q.rho=r.rho;q.ux=r.ux;q.uy=r.uy;q.gamma=r.gamma;q.mu=r.mu;q.omega=r.omega;q.collisionGamma=r.collisionGamma;q.collisionMu=r.collisionMu;q.collisionOmega=r.collisionOmega;}
    return f;};
  const double pressureScale=physical::RHO*(dx/dt)*(dx/dt)/3;
  auto pressureSection=[&](const std::vector<pilot::Node>&f,double xp){
    int x=std::llround((xp-xmin)/dx);long double sum=0;
    auto p=[&](int y){return(f[x*ny+y].rho-1)*pressureScale;};
    for(int y=1;y<ny-1;++y){if(f[x*ny+y].material!=1)throw std::runtime_error("Pressure sections must remain in straight interior");sum+=p(y);}
    return double((sum+.5*(2*p(1)-p(2))+.5*(2*p(ny-2)-p(ny-3)))*dx/H);
  };
  auto previous=nodes(initial);auto previousWalls=pilot::wallStress(previous,nx,ny,xmin,dx,reduction,newtonian);
  case003_trace::Trace trace(block,capture.materials);
  std::vector<double>adjacentMu,equalMu,windowPrevious;double previousDP=0;int previousStep=0,step=0,consecutive=0;bool converged=false;
  double advancement=0,diagnostic=0,monitoring=0,maxMach=0,maxDensity=0;
  double change=1,wchange=1,pchange=1,mchange=1,single=1,residual=1,phase=1;
  auto intervals=output("interval_diagnostics.csv");intervals<<"step,time_s,lag_steps,physical_interval_s,viscosity_relative_L2_change,viscosity_RMS_change_Pa_s,max_abs_change_Pa_s,ix,iy,x_m,y_m,material,mu_now_Pa_s,mu_before_Pa_s\n";
  auto wvariation=output("wss_variation.csv");wvariation<<"step,time_s,physical_interval_s,WSS_relative_L2_change,WSS_weighted_RMS_change_Pa,max_abs_WSS_change_Pa,x_m,y_m,wall\n";
  auto history=output("convergence.csv");
  history<<"step,time_s,velocity_relative_L2_change,WSS_relative_L2_change,pressure_drop_relative_change,viscosity_relative_L2_change,single_step_viscosity_relative_L2_change,poststream_law_residual_over_mu0,same_phase_law_max_abs_Pa_s,pressure_drop_Pa,max_Mach,relative_density_range,mu_min_Pa_s,mu_max_Pa_s,consecutive_checks,inlet_ramp_factor,gpu_advancement_synchronized_wall_s,diagnostic_wall_s,monitoring_wall_s\n";
  auto seconds=[](auto a){return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();};
  for(step=1;step<=maxSteps;++step){
    auto clock=std::chrono::steady_clock::now();
    if(step<=port::RAMP_STEPS)lattice.setParameter<port::INLET_RAMP_FACTOR>(port::inletFactor(step));
    lattice.collideAndStream();synchronizeDevice();advancement+=seconds(clock);
    clock=std::chrono::steady_clock::now();capture.check(step);diagnostic+=seconds(clock);
    maxMach=std::max(maxMach,capture.last.mach);maxDensity=std::max(maxDensity,capture.last.rmax-capture.last.rmin);
    if(case003_trace::windowStart(step+1))windowPrevious=capture.snapshotMu();
    if(case003_trace::windowStart(step)){
      auto values=capture.snapshotMu();if(windowPrevious.size()!=values.size())throw std::runtime_error("Missing preceding window state");
      int worst=-1;double maximum=-1;
      for(int j=0;j<int(values.size());++j)if(capture.materials[j]==1||capture.materials[j]==3||capture.materials[j]==4){double delta=std::abs(values[j]-windowPrevious[j]);if(delta>maximum){maximum=delta;worst=j;}}
      trace.setWorst(worst);windowPrevious.clear();
    }
    if(case003_trace::window(step))trace.save(step);
    if(step%monitorSteps==monitorSteps-2)equalMu=capture.snapshotMu();
    if(step%monitorSteps==monitorSteps-1){clock=std::chrono::steady_clock::now();adjacentMu=capture.snapshotMu();monitoring+=seconds(clock);}
    if(step%monitorSteps)continue;
    clock=std::chrono::steady_clock::now();auto now=nodes(capture.snapshot());auto walls=pilot::wallStress(now,nx,ny,xmin,dx,reduction,newtonian);
    if(adjacentMu.size()!=now.size())throw std::runtime_error("Missing adjacent-step viscosity observation");
    long double du=0,u2=0,dm=0,m2=0,dmstep=0,dmequal=0,wt=0,w2=0,wallWeight=0;
    double maxAdjacent=-1,maxEqual=-1,maxWall=-1;int whereAdjacent=-1,whereEqual=-1,whereWall=-1;int activeCount=0;
    if(equalMu.size()!=now.size())throw std::runtime_error("Missing equal-physical-interval viscosity state");residual=phase=0;
    for(std::size_t i=0;i<now.size();++i){const auto&q=now[i];const auto&p=previous[i];if(q.material!=1&&q.material!=3&&q.material!=4)continue;
      du+=std::pow(q.ux-p.ux,2)+std::pow(q.uy-p.uy,2);u2+=q.ux*q.ux+q.uy*q.uy;
      dm+=std::pow(q.mu-p.mu,2);m2+=q.mu*q.mu;dmstep+=std::pow(q.mu-adjacentMu[i],2);
      dmequal+=std::pow(q.mu-equalMu[i],2);++activeCount;
      if(std::abs(q.mu-adjacentMu[i])>maxAdjacent){maxAdjacent=std::abs(q.mu-adjacentMu[i]);whereAdjacent=int(i);}
      if(std::abs(q.mu-equalMu[i])>maxEqual){maxEqual=std::abs(q.mu-equalMu[i]);whereEqual=int(i);}
      residual=std::max(residual,std::abs(q.mu-pilot::mu(q.gamma,newtonian))/mu0);
      phase=std::max(phase,std::abs(q.collisionMu-pilot::mu(q.collisionGamma,newtonian)));
    }
    for(std::size_t i=0;i<walls.size();++i){double weight=std::sqrt(1+walls[i].slope*walls[i].slope);
      wt+=weight*std::pow(walls[i].signedTau-previousWalls[i].signedTau,2);w2+=weight*walls[i].signedTau*walls[i].signedTau;wallWeight+=weight;
      if(std::abs(walls[i].signedTau-previousWalls[i].signedTau)>maxWall){maxWall=std::abs(walls[i].signedTau-previousWalls[i].signedTau);whereWall=int(i);}}
    double dp=pressureSection(now,5*H)-pressureSection(now,14*H);
    change=std::sqrt(double(du/std::max(u2,1e-300L)));mchange=std::sqrt(double(dm/std::max(m2,1e-300L)));single=std::sqrt(double(dmstep/std::max(m2,1e-300L)));wchange=std::sqrt(double(wt/std::max(w2,1e-300L)));pchange=std::abs(dp-previousDP)/std::max(std::abs(dp),1e-12);
    if(!std::isfinite(change+wchange+pchange+mchange+single+residual+phase+dp))throw std::runtime_error("Nonfinite convergence metric");
    bool okay=previousStep>=port::RAMP_STEPS&&change<physical::UTOL&&wchange<physical::WTOL&&pchange<physical::PTOL&&mchange<physical::MUTOL&&single<physical::ONESTEPTOL&&residual<physical::CLOSURETOL&&phase<1e-10;
    consecutive=okay?consecutive+1:0;monitoring+=seconds(clock);
    history<<step<<','<<step*dt<<','<<change<<','<<wchange<<','<<pchange<<','<<mchange<<','<<single<<','<<residual<<','<<phase<<','<<dp<<','<<maxMach<<','<<capture.last.rmax-capture.last.rmin<<','<<capture.last.mumin<<','<<capture.last.mumax<<','<<consecutive<<','<<port::inletFactor(step)<<','<<advancement<<','<<diagnostic<<','<<monitoring<<'\n';history.flush();
    auto saveInterval=[&](int lag,long double squared,int index,double maxChange,const std::vector<double>&prior){
      const auto&q=now[index];intervals<<step<<','<<step*dt<<','<<lag<<','<<lag*dt<<','<<std::sqrt(double(squared/std::max(m2,1e-300L)))<<','<<std::sqrt(double(squared/activeCount))<<','<<maxChange<<','<<index/ny<<','<<index%ny<<','<<xmin+(index/ny)*dx<<','<<(index%ny)*dx<<','<<q.material<<','<<q.mu<<','<<prior[index]<<'\n';};
    saveInterval(1,dmstep,whereAdjacent,maxAdjacent,adjacentMu);saveInterval(2,dmequal,whereEqual,maxEqual,equalMu);intervals.flush();
    const auto&ww=walls[whereWall];wvariation<<step<<','<<step*dt<<','<<physical::MONITOR<<','<<wchange<<','<<std::sqrt(double(wt/wallWeight))<<','<<maxWall<<','<<ww.x<<','<<ww.y<<','<<(ww.side?"top":"bottom")<<'\n';wvariation.flush();
    std::cout<<"GPU_BATCH case="<<caseId<<" model="<<(newtonian?"Newtonian":"CY")<<" t="<<step*dt<<" dU="<<change<<" dWSS="<<wchange<<" dP="<<pchange<<" dMu="<<mchange<<" adjacentMu="<<single<<" closure="<<residual<<" count="<<consecutive<<std::endl;
    previous=std::move(now);previousWalls=std::move(walls);previousDP=dp;previousStep=step;
    if(consecutive>=physical::CHECKS&&step>=std::llround(5./dt)){converged=true;break;}
  }
  if(step>maxSteps)step=maxSteps;
  const auto outputStart=std::chrono::steady_clock::now();auto field=nodes(capture.snapshot());auto walls=pilot::wallStress(field,nx,ny,xmin,dx,reduction,newtonian);
  auto raw=output("final_field.csv");raw<<"x_m,y_m,material,ux_m_per_s,uy_m_per_s,gauge_pressure_Pa,density_kg_per_m3,shear_rate_last_collision_per_s,viscosity_last_collision_Pa_s,omega_last_collision,shear_rate_poststream_per_s,viscosity_after_boundary_Pa_s,omega_after_boundary\n";
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){const auto&q=field[x*ny+y];raw<<xmin+x*dx<<','<<y*dx<<','<<q.material<<','<<q.ux<<','<<q.uy<<','<<(q.rho-1)*pressureScale<<','<<physical::RHO*q.rho<<','<<q.collisionGamma<<','<<q.collisionMu<<','<<q.collisionOmega<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<'\n';}raw.close();
  auto wall=output("wall_wss.csv");wall<<"x_m,y_m,wall,wall_slope,tangent_x,tangent_y,normal_x,normal_y,reconstructed_wall_shear_rate_per_s,reconstructed_wall_viscosity_Pa_s,signed_WSS_Pa,WSS_magnitude_Pa,stencil_points\n";
  for(auto w:walls)wall<<w.x<<','<<w.y<<','<<(w.side?"top":"bottom")<<','<<w.slope<<','<<w.tx<<','<<w.ty<<','<<w.nx<<','<<w.ny<<','<<w.gamma<<','<<w.mu<<','<<w.signedTau<<','<<w.magnitude<<','<<w.points<<'\n';wall.close();
  auto status=output("metrics.json");status<<"{\"status\":\""<<(converged?"CONVERGED_TEMPORAL_CHECKS":"NONCONVERGED_MAX_PHYSICAL_TIME")<<"\",\"converged\":"<<(converged?"true":"false")<<",\"N\":"<<port::N<<",\"backend\":\"GPU_CUDA\",\"double_precision\":true,\"grid_sensitivity_pending\":true,\"full_pilot_verified\":false,\"steps\":"<<step<<",\"physical_time_s\":"<<step*dt<<",\"consecutive_checks\":"<<consecutive<<",\"completed_states_checked\":"<<step+1
    <<",\"maximum_monitored_Mach\":"<<maxMach<<",\"maximum_density_span\":"<<maxDensity<<",\"velocity_relative_L2_change\":"<<change<<",\"WSS_relative_L2_change\":"<<wchange<<",\"pressure_drop_relative_change\":"<<pchange<<",\"viscosity_relative_L2_change\":"<<mchange<<",\"single_step_viscosity_relative_L2_change\":"<<single<<",\"poststream_law_residual_over_mu0\":"<<residual<<",\"same_phase_law_max_abs_Pa_s\":"<<phase
    <<",\"gpu_advancement_synchronized_wall_s\":"<<advancement<<",\"every_step_diagnostic_wall_s\":"<<diagnostic<<",\"monitoring_wall_s\":"<<monitoring<<",\"final_output_wall_s\":"<<seconds(outputStart)<<",\"total_solver_wall_s\":"<<seconds(totalStart)<<"}\n";status.close();
  std::cout<<(converged?"CONVERGED_TEMPORAL_CHECKS":"NONCONVERGED_MAX_PHYSICAL_TIME")<<std::endl;return converged?0:2;
}catch(const std::exception&e){std::ofstream f("failure.json");f<<"{\"status\":\"STOPPED_INVALID_OR_SETUP_FAILURE\",\"converged\":false}";std::cerr<<"STEADY_PILOT_STOP: "<<e.what()<<std::endl;return 2;}}
