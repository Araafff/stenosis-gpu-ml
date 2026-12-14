// OpenLB CPU pilot. --inspect constructs/checks the case without a time step.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <omp.h>
#include "pilot_config.h"
#include "pilot_dynamics.h"
#include "geometry_and_wss.h"
#include "local_end_boundaries.h"

using namespace olb;
using T=double;
using D=descriptors::D2Q9<descriptors::OMEGA,descriptors::BOUZIDI_DISTANCE,pilot::COLLISION_GAMMA,pilot::COLLISION_OMEGA>;
namespace fs=std::filesystem;
using pilot::Node;

std::ofstream output(const fs::path& p) {
  std::ofstream f(p);f.exceptions(std::ios::failbit|std::ios::badbit);f<<std::setprecision(17);return f;
}
struct Inlet : AnalyticalF2D<T,T> {
  std::vector<T> velocities;T dx,dt;
  Inlet(const fs::path& path,T spacing,T step):AnalyticalF2D<T,T>(2),dx(spacing),dt(step) {
    std::ifstream f(path);std::string line;
    if(!f)throw std::runtime_error("Cannot read prescribed inlet data");
    while(std::getline(f,line)){if(line.empty()||line[0]=='#')continue;std::istringstream s(line);T y,u;if(!(s>>y>>u)||!std::isfinite(u)||u<0||std::abs(y-velocities.size()*dx)>1e-13)throw std::runtime_error("Bad or unordered physical inlet data");velocities.push_back(u);}
    if(velocities.size()!=std::size_t(std::llround(physical::H/dx)+1))throw std::runtime_error("Inlet data grid mismatch");
  }
  bool operator()(T out[],const T in[]) override {
    double coordinate=std::clamp(in[1]/dx,0.,double(velocities.size()-1));
    int i=std::min(int(coordinate),int(velocities.size())-2);double fraction=coordinate-i;
    out[0]=((1-fraction)*velocities[i]+fraction*velocities[i+1])*dt/dx;out[1]=0;return true;
  }
};
struct Header {
  std::uint64_t magic=0x5354454e4f534953ULL,bytes=0,checksum=0;
  int n=0,nx=0,ny=0,newtonian=0,step=0,consecutive=0;
  double xmin=0,xmax=0,reduction=0,dt=0,previousDP=0,maxMach=0,elapsed=0;
};
std::uint64_t checksum(const std::vector<std::uint8_t>& buffer){std::uint64_t h=1469598103934665603ULL;for(auto b:buffer){h^=b;h*=1099511628211ULL;}return h;}

int run(int n,bool newtonian,double reduction,bool extended,const fs::path& directory,const fs::path& inletPath,bool inspect) {
  const double H=physical::H,RHO=physical::RHO,dx=H/n,dt=physical::DT_N2/(n*n);
  const double xmin=(extended?physical::EXT_MIN:physical::BASE_MIN)*H,xmax=(extended?physical::EXT_MAX:physical::BASE_MAX)*H;
  const double mu0=newtonian?physical::MUN:physical::MU0,muinf=newtonian?physical::MUN:physical::MUINF;
  const int monitorSteps=std::llround(physical::MONITOR/dt),maxSteps=std::llround(physical::MAX_TIME/dt);
  if(std::abs(monitorSteps*dt-physical::MONITOR)>1e-12)throw std::runtime_error("Monitoring must be exactly 0.1 s");
  fs::create_directories(directory);singleton::directories().setOutputDir((directory/"openlb").string()+"/");
  UnitConverter<T,D> converter(dx,dt,H,.05,mu0/RHO,RHO);
  IndicatorCuboid2D<T> box(Vector<T,2>{xmax-xmin,H},Vector<T,2>{xmin,0.});
  Mesh<T,2> mesh(box,dx,1);mesh.setOverlap(2);
  SuperGeometry<T,2> geometry(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);
  pilot::Shape channel(xmin,xmax,reduction);
  geometry.rename(0,2);geometry.rename(2,1,channel);
  IndicatorCuboid2D<T> inletRegion(Vector<T,2>{dx/2,H},Vector<T,2>{xmin-dx/4,0.});
  IndicatorCuboid2D<T> outletRegion(Vector<T,2>{dx/2,H},Vector<T,2>{xmax-dx/4,0.});
  geometry.rename(1,3,inletRegion);geometry.rename(1,4,outletRegion);
  geometry.clean(false);geometry.checkForErrors(false);
  SuperLattice<T,D> lattice(mesh);
  lattice.setUnitConverter<UnitConverter<T,D>>(dx,dt,H,.05,mu0/RHO,RHO);
  dynamics::set<pilot::RecordedDynamics<T,D>>(lattice,geometry,1);
  boundary::set<pilot_end::Velocity>(lattice,geometry,3);
  boundary::set<pilot_end::Pressure>(lattice,geometry,4);
  // Curved no-slip walls use viscosity-independent link interpolation.
  setBouzidiBoundary(lattice,geometry,2,channel,{1,3,4});
  lattice.setParameter<descriptors::OMEGA>(1./(.5+3*mu0/RHO*dt/(dx*dx)));
  lattice.setParameter<visco::MU_ZERO>(mu0/RHO*dt/(dx*dx));
  lattice.setParameter<visco::MU_INF>(muinf/RHO*dt/(dx*dx));
  lattice.setParameter<visco::LAMBDA>(physical::LAMBDA/dt);
  lattice.setParameter<visco::A>(physical::A);lattice.setParameter<visco::N>(physical::NEXP);
  AnalyticalConst2D<T,T> one(1.),zero(T{0},T{0}),omega(1./(.5+3*mu0/RHO*dt/(dx*dx)));
  for(int material:{1,3,4}){
    lattice.defineU(geometry,material,zero);lattice.iniEquilibrium(geometry,material,one,zero);
    lattice.defineField<descriptors::OMEGA>(geometry.getMaterialIndicator(material),omega);
    lattice.defineField<pilot::COLLISION_OMEGA>(geometry.getMaterialIndicator(material),omega);
  }
  lattice.defineRho(geometry,4,one);
  lattice.initialize();lattice.setStatisticsOff();
  auto& block=lattice.getBlock(0);auto& geo=geometry.getBlockGeometry(0);
  const int nx=block.getNx(),ny=block.getNy();
  if(block.getPlatform()!=Platform::CPU_SIMD||nx!=std::llround((xmax-xmin)/dx)+1||ny!=n+1)throw std::runtime_error("Backend or node-count mismatch");
  {
    auto c=output(directory/"run_configuration.json");
    c<<"{\"N\":"<<n<<",\"nx\":"<<nx<<",\"ny\":"<<ny<<",\"dx_m\":"<<dx<<",\"dt_s\":"<<dt
     <<",\"xmin_m\":"<<xmin<<",\"xmax_m\":"<<xmax<<",\"reduction\":"<<reduction
     <<",\"backend\":\"CPU_SIMD AVX2 + OpenMP; scalar installed CY collision\",\"threads\":"<<omp_get_max_threads()
     <<",\"initial_maximum_velocity_m_per_s\":0,\"tau_min\":"<<.5+3*muinf/RHO*dt/(dx*dx)
     <<",\"tau_max\":"<<.5+3*mu0/RHO*dt/(dx*dx)<<",\"pressure_conversion_Pa\":"<<RHO*dx*dx/(dt*dt)<<"}\n";
  }
  int inletCount=0,outletCount=0,links=0,fallbacks=0;double maxQerror=0;
  auto audit=output(directory/"wall_link_audit.csv");audit<<"x_m,y_m,direction,analytical_fraction,OpenLB_fraction\n";
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){
    int material=geo.get(x,y);inletCount+=material==3;outletCount+=material==4;
    if(material!=1)continue;
    for(int i=1;i<D::q;++i){int cx=descriptors::c<D>(i,0),cy=descriptors::c<D>(i,1),sx=x+cx,sy=y+cy;
      if(sx<0||sx>=nx||sy<0||sy>=ny||geo.get(sx,sy)!=2)continue;
      double distance;Vector<T,2> origin{xmin+x*dx,y*dx},direction{cx*dx,cy*dx};
      if(!channel.distance(distance,origin,direction))throw std::runtime_error("Analytic wall intersection failed");
      double expected=distance/std::hypot(direction[0],direction[1]);
      double actual=block.get(x,y).template getFieldComponent<descriptors::BOUZIDI_DISTANCE>(i);
      double err=std::abs(actual-expected);maxQerror=std::max(maxQerror,err);fallbacks+=err>1e-9;++links;
      audit<<origin[0]<<','<<origin[1]<<','<<i<<','<<expected<<','<<actual<<'\n';
    }
  }
  audit.close();
  if(inletCount!=n-1||outletCount!=n-1||fallbacks)throw std::runtime_error("End-node counts or bulk Bouzidi link audit failed");
  auto config=output(directory/"run_configuration.json");
  config<<"{\n\"N\":"<<n<<",\"nx\":"<<nx<<",\"ny\":"<<ny<<",\"dx_m\":"<<dx<<",\"dt_s\":"<<dt
        <<",\"inlet_x_m\":"<<xmin<<",\"outlet_x_m\":"<<xmax<<",\"height_m\":"<<H
        <<",\"reduction_fraction\":"<<reduction<<",\"model\":\""<<(newtonian?"Newtonian":"CY")<<"\""
        <<",\"pressure_conversion_Pa\":"<<converter.getConversionFactorPressure()
        <<",\"tau_full_law_min\":"<<.5+3*muinf/RHO*dt/(dx*dx)<<",\"tau_full_law_max\":"<<.5+3*mu0/RHO*dt/(dx*dx)
        <<",\"bulk_wall_links\":"<<links<<",\"bulk_fallback_links\":"<<fallbacks<<",\"max_wall_link_error\":"<<maxQerror
        <<",\"backend\":\"CPU_SIMD AVX2 + OpenMP, installed CY scalar fallback\",\"threads\":"<<omp_get_max_threads()
        <<",\"initial_max_velocity_m_per_s\":0,\"max_time_s\":"<<physical::MAX_TIME
        <<",\"monitor_interval_s\":"<<physical::MONITOR<<",\"source_version\":\"OpenLB 1.9r0\"}\n";config.close();
  auto snapshot=[&](){
    lattice.setProcessingContext(ProcessingContext::Evaluation);std::vector<Node> nodes(nx*ny);
    for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){auto& q=nodes[x*ny+y];q.material=geo.get(x,y);q.mu=q.collisionMu=mu0;
      if(q.material!=1&&q.material!=3&&q.material!=4)continue;
      auto cell=block.get(x,y);T u[2];cell.computeRhoU(q.rho,u);q.ux=u[0]*dx/dt;q.uy=u[1]*dx/dt;
      q.omega=cell.getField<descriptors::OMEGA>();q.collisionOmega=cell.getField<pilot::COLLISION_OMEGA>();
      q.mu=(1/q.omega-.5)/3*RHO*dx*dx/dt;q.collisionMu=(1/q.collisionOmega-.5)/3*RHO*dx*dx/dt;
      q.gamma=std::sqrt(2)*1.5*q.omega/q.rho*std::sqrt(lbm<D>::computePiNeqNormSqr(cell))/dt;
      q.collisionGamma=cell.getField<pilot::COLLISION_GAMMA>()/dt;
      if(!std::isfinite(q.rho+q.ux+q.uy+q.mu+q.gamma+q.collisionGamma)||q.rho<=0||q.mu<muinf*(1-1e-9)||q.mu>mu0*(1+1e-9))throw std::runtime_error("Invalid field/viscosity outside unchanged law");
    }return nodes;
  };
  auto previous=snapshot();double initial=0;for(auto q:previous)initial=std::max(initial,std::hypot(q.ux,q.uy));
  if(initial>1e-12)throw std::runtime_error("Initial flow not at rest");
  Inlet inlet(inletPath,dx,dt);
  long double inletQ=0;
  for(int y=0;y<=n;++y){T point[2]={xmin,y*dx},velocity[2];inlet(velocity,point);inletQ+=(y==0||y==n?.5:1.)*velocity[0]*dx/dt*dx;}
  if(std::abs(double(inletQ)-physical::Q)>1e-11*physical::Q)throw std::runtime_error("Prescribed inlet quadrature does not match target q");
  if(inspect){std::cout<<"INSPECTION PASS: N="<<n<<" nodes="<<nx<<'x'<<ny<<" bulk wall links="<<links<<" fallback="<<fallbacks<<" inlet_q="<<double(inletQ)<<" m2/s; no time steps executed."<<std::endl;return 0;}
  lattice.defineU(geometry,3,inlet);
  auto pressureSection=[&](const std::vector<Node>& f,double xp){
    int x=std::llround((xp-xmin)/dx);long double sum=0;
    for(int y=1;y<ny-1;++y)sum+=converter.getPhysPressure((f[x*ny+y].rho-1)/3);
    const double p1=converter.getPhysPressure((f[x*ny+1].rho-1)/3),p2=converter.getPhysPressure((f[x*ny+2].rho-1)/3);
    const double p3=converter.getPhysPressure((f[x*ny+ny-2].rho-1)/3),p4=converter.getPhysPressure((f[x*ny+ny-3].rho-1)/3);
    return double((sum+.5*(2*p1-p2)+.5*(2*p3-p4))*dx/H);
  };
  int step=0,consecutive=0;double previousDP=0,maxMach=0,elapsed=0;bool converged=false;
  auto checkpoint=directory/"checkpoint.bin";
  if(fs::exists(checkpoint)){
    std::ifstream f(checkpoint,std::ios::binary);f.exceptions(std::ios::failbit|std::ios::badbit);Header h;f.read(reinterpret_cast<char*>(&h),sizeof(h));
    if(h.magic!=0x5354454e4f534953ULL||h.n!=n||h.nx!=nx||h.ny!=ny||h.newtonian!=newtonian||h.dt!=dt||h.xmin!=xmin||h.xmax!=xmax||h.reduction!=reduction||h.bytes!=lattice.getSerializableSize())throw std::runtime_error("Checkpoint configuration mismatch");
    std::vector<std::uint8_t> buffer(h.bytes);f.read(reinterpret_cast<char*>(buffer.data()),buffer.size());
    if(checksum(buffer)!=h.checksum)throw std::runtime_error("Checkpoint checksum mismatch");
    f.read(reinterpret_cast<char*>(previous.data()),previous.size()*sizeof(Node));
    if(!lattice.load(buffer.data()))throw std::runtime_error("OpenLB checkpoint load failed");
    auto restored=snapshot();
    for(std::size_t i=0;i<previous.size();++i)if(restored[i].ux!=previous[i].ux||restored[i].uy!=previous[i].uy||restored[i].omega!=previous[i].omega||restored[i].rho!=previous[i].rho)throw std::runtime_error("Restored numerical fields mismatch");
    step=h.step;consecutive=h.consecutive;previousDP=h.previousDP;maxMach=h.maxMach;elapsed=h.elapsed;
    std::ifstream old(directory/"convergence_history.csv");std::string line;std::vector<std::string> keep;
    while(std::getline(old,line))if(line.rfind("step,",0)==0||std::stoi(line.substr(0,line.find(',')))<=step)keep.push_back(line);
    old.close();auto trimmed=output(directory/"convergence_history.csv");for(auto& s:keep)trimmed<<s<<'\n';
    std::cout<<"RESUME exact serialized CPU state at t="<<step*dt<<std::endl;
  }
  auto previousWalls=pilot::wallStress(previous,nx,ny,xmin,dx,reduction,newtonian);
  std::ofstream history(directory/"convergence_history.csv",step?std::ios::app:std::ios::trunc);history<<std::setprecision(17);
  if(!step)history<<"step,time_s,velocity_relative_L2_change,WSS_relative_L2_change,pressure_drop_relative_change,viscosity_relative_L2_change,single_step_viscosity_relative_L2_change,poststream_law_residual_over_mu0,same_phase_law_max_abs_Pa_s,pressure_drop_Pa,max_Mach,relative_density_range,mu_min_Pa_s,mu_max_Pa_s,consecutive_checks,elapsed_wall_s\n";
  std::vector<Node> oneStep;
  const auto start=std::chrono::steady_clock::now();
  double change=1,wchange=1,pchange=1,mchange=1,single=1,residual=1,phase=1;
  lattice.setProcessingContext(ProcessingContext::Simulation);
  for(++step;step<=maxSteps;++step){
    lattice.collideAndStream();
    if(step%monitorSteps==monitorSteps-1){oneStep=snapshot();lattice.setProcessingContext(ProcessingContext::Simulation);}
    if(step%monitorSteps!=0)continue;
    auto now=snapshot();auto walls=pilot::wallStress(now,nx,ny,xmin,dx,reduction,newtonian);
    long double du=0,u2=0,dm=0,m2=0,dmstep=0,wt=0,w2=0;double speed=0,rmin=1e30,rmax=-1e30,mmin=1e30,mmax=0;residual=phase=0;
    if(oneStep.size()!=now.size())throw std::runtime_error("Missing adjacent-step viscosity diagnostic");
    for(std::size_t i=0;i<now.size();++i){auto q=now[i],p=previous[i];if(q.material!=1&&q.material!=3&&q.material!=4)continue;
      du+=(q.ux-p.ux)*(q.ux-p.ux)+(q.uy-p.uy)*(q.uy-p.uy);u2+=q.ux*q.ux+q.uy*q.uy;
      dm+=(q.mu-p.mu)*(q.mu-p.mu);m2+=q.mu*q.mu;dmstep+=(q.mu-oneStep[i].mu)*(q.mu-oneStep[i].mu);
      speed=std::max(speed,std::hypot(q.ux,q.uy));rmin=std::min(rmin,q.rho);rmax=std::max(rmax,q.rho);mmin=std::min(mmin,q.mu);mmax=std::max(mmax,q.mu);
      residual=std::max(residual,std::abs(q.mu-pilot::mu(q.gamma,newtonian))/mu0);
      phase=std::max(phase,std::abs(q.collisionMu-pilot::mu(q.collisionGamma,newtonian)));
    }
    for(std::size_t i=0;i<walls.size();++i){double weight=std::sqrt(1+walls[i].slope*walls[i].slope);wt+=weight*std::pow(walls[i].signedTau-previousWalls[i].signedTau,2);w2+=weight*walls[i].signedTau*walls[i].signedTau;}
    const double dp=pressureSection(now,5*H)-pressureSection(now,14*H);
    change=std::sqrt(double(du/std::max(u2,1e-300L)));mchange=std::sqrt(double(dm/std::max(m2,1e-300L)));single=std::sqrt(double(dmstep/std::max(m2,1e-300L)));wchange=std::sqrt(double(wt/std::max(w2,1e-300L)));pchange=std::abs(dp-previousDP)/std::max(std::abs(dp),1e-12);
    maxMach=std::max(maxMach,speed*dt/dx*std::sqrt(3.));
    const double densityRange=rmax-rmin;
    bool okay=change<physical::UTOL&&wchange<physical::WTOL&&pchange<physical::PTOL&&mchange<physical::MUTOL&&single<physical::ONESTEPTOL&&residual<physical::CLOSURETOL&&phase<1e-10;
    consecutive=okay?consecutive+1:0;
    const double seconds=elapsed+std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    history<<step<<','<<step*dt<<','<<change<<','<<wchange<<','<<pchange<<','<<mchange<<','<<single<<','<<residual<<','<<phase<<','<<dp<<','<<maxMach<<','<<densityRange<<','<<mmin<<','<<mmax<<','<<consecutive<<','<<seconds<<'\n';history.flush();
    std::cout<<"N="<<n<<" model="<<(newtonian?"Newtonian":"CY")<<" t="<<step*dt<<" dU="<<change<<" dWSS="<<wchange<<" dP="<<pchange<<" dMu="<<mchange<<" adjacentMu="<<single<<" lawResidual="<<residual<<" count="<<consecutive<<" wall_s="<<seconds<<std::endl;
    previous=std::move(now);previousWalls=std::move(walls);previousDP=dp;
    if(maxMach>=physical::MAX_MACH||densityRange>=physical::MAX_DENSITY_RANGE)throw std::runtime_error("Actual Mach/density validity limit exceeded; retain logs and stop");
    if(consecutive>=physical::CHECKS){converged=true;break;}
    std::vector<std::uint8_t> buffer(lattice.getSerializableSize());if(!lattice.save(buffer.data()))throw std::runtime_error("Serialization failed");
    Header h;h.n=n;h.nx=nx;h.ny=ny;h.newtonian=newtonian;h.step=step;h.consecutive=consecutive;h.xmin=xmin;h.xmax=xmax;h.reduction=reduction;h.dt=dt;h.previousDP=dp;h.maxMach=maxMach;h.elapsed=seconds;h.bytes=buffer.size();h.checksum=checksum(buffer);
    std::ofstream saved(directory/"checkpoint.tmp",std::ios::binary);saved.exceptions(std::ios::failbit|std::ios::badbit);
    saved.write(reinterpret_cast<const char*>(&h),sizeof(h));saved.write(reinterpret_cast<const char*>(buffer.data()),buffer.size());saved.write(reinterpret_cast<const char*>(previous.data()),previous.size()*sizeof(Node));saved.close();fs::rename(directory/"checkpoint.tmp",checkpoint);
    lattice.setProcessingContext(ProcessingContext::Simulation);
  }
  if(step>maxSteps)step=maxSteps;
  const auto field=snapshot();auto walls=pilot::wallStress(field,nx,ny,xmin,dx,reduction,newtonian);
  auto raw=output(directory/"raw_field.csv");raw<<"x_m,y_m,material,ux_m_per_s,uy_m_per_s,gauge_pressure_Pa,density_kg_per_m3,shear_rate_last_collision_per_s,viscosity_last_collision_Pa_s,omega_last_collision,shear_rate_poststream_per_s,viscosity_after_boundary_Pa_s,omega_after_boundary\n";
  for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){auto q=field[x*ny+y];raw<<xmin+x*dx<<','<<y*dx<<','<<q.material<<','<<q.ux<<','<<q.uy<<','<<converter.getPhysPressure((q.rho-1)/3)<<','<<RHO*q.rho<<','<<q.collisionGamma<<','<<q.collisionMu<<','<<q.collisionOmega<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<'\n';}raw.close();
  auto wall=output(directory/"wall_data.csv");wall<<"x_m,y_m,wall,wall_slope,tangent_x,tangent_y,normal_x,normal_y,reconstructed_wall_shear_rate_per_s,reconstructed_wall_viscosity_Pa_s,signed_WSS_Pa,WSS_magnitude_Pa,stencil_points\n";
  for(auto w:walls)wall<<w.x<<','<<w.y<<','<<(w.side?"top":"bottom")<<','<<w.slope<<','<<w.tx<<','<<w.ty<<','<<w.nx<<','<<w.ny<<','<<w.gamma<<','<<w.mu<<','<<w.signedTau<<','<<w.magnitude<<','<<w.points<<'\n';wall.close();
  auto pressure=output(directory/"pressure_data.csv");pressure<<"x_m,mean_gauge_pressure_Pa\n";for(int section:{4,5,14})pressure<<section*H<<','<<pressureSection(field,section*H)<<'\n';pressure.close();
  auto flux=output(directory/"mass_flow.csv");flux<<"section,x_m,volume_flow_m2_per_s,mass_flow_kg_per_m_s\n";
  for(auto [name,x]:std::vector<std::pair<std::string,int>>{{"inlet",0},{"outlet",nx-1}}){long double volume=0,mass=0;for(int y=1;y<ny-1;++y){auto q=field[x*ny+y];volume+=q.ux*dx;mass+=q.rho*RHO*q.ux*dx;}flux<<name<<','<<xmin+x*dx<<','<<double(volume)<<','<<double(mass)<<'\n';}flux.close();
  auto status=output(directory/"run_status.json");status<<"{\"converged\":"<<(converged?"true":"false")<<",\"steps\":"<<step<<",\"physical_time_s\":"<<step*dt<<",\"consecutive_checks\":"<<consecutive<<",\"maximum_monitored_Mach\":"<<maxMach<<",\"velocity_relative_L2_change\":"<<change<<",\"WSS_relative_L2_change\":"<<wchange<<",\"pressure_drop_relative_change\":"<<pchange<<",\"viscosity_relative_L2_change\":"<<mchange<<",\"single_step_viscosity_relative_L2_change\":"<<single<<",\"poststream_law_residual_over_mu0\":"<<residual<<",\"same_phase_law_max_abs_Pa_s\":"<<phase<<"}\n";
  std::cout<<(converged?"CONVERGED":"NONCONVERGED: physical time limit reached")<<std::endl;return converged?0:2;
}

int main(int argc,char** argv){try{
  if(argc!=9)throw std::runtime_error("Usage: stenosis_flow N Newtonian|CY reduction base|extended output_directory inlet.dat --inspect|--run threads");
  initialize(&argc,&argv);omp_set_num_threads(std::stoi(argv[8]));
  return run(std::stoi(argv[1]),std::string(argv[2])=="Newtonian",std::stod(argv[3]),std::string(argv[4])=="extended",argv[5],argv[6],std::string(argv[7])=="--inspect");
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}}
