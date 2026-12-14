// Pressure-driven D2Q9 channel using OpenLB 1.9r0. No analytical velocity field.
#include <olb.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <omp.h>
#include "benchmark_config.h"

using namespace olb;
using T = double;
using D = descriptors::D2Q9<>;
using namespace physical;
namespace fs = std::filesystem;

struct Node { double rho, ux, uy; };

std::ofstream output(const fs::path& path) {
  std::ofstream f(path);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  f << std::setprecision(17);
  return f;
}

int run(int N, const fs::path& directory) {
  const T dx = H/N, dt = DT_N/N, nu = MU/RHO;
  UnitConverter<T,D> converter(dx, dt, H, 0.015, nu, RHO);
  const T tau = converter.getLatticeRelaxationTime();
  const int monitorSteps = std::llround(MONITOR/dt);
  const int maxSteps = std::llround(MAX_TIME/dt);
  if (std::abs(monitorSteps*dt-MONITOR)>1e-12)
    throw std::runtime_error("Monitoring interval must be an exact number of steps");
  if (converter.getCharLatticeVelocity()*std::sqrt(3.) >= 0.05)
    throw std::runtime_error("Configured Mach number is too large");
  fs::create_directories(directory);
  singleton::directories().setOutputDir((directory/"openlb").string()+"/");
  IndicatorCuboid2D<T> domain(Vector<T,2>{L,H}, Vector<T,2>{0.,0.});
  Mesh<T,2> mesh(domain, dx, 1);
  mesh.setOverlap(2);
  SuperGeometry<T,2> geometry(mesh.getCuboidDecomposition(),mesh.getLoadBalancer(),2);
  geometry.rename(0,2);
  geometry.rename(2,1,{1,1});
  // Straddle each prescribed plane so roundoff cannot exclude an endpoint.
  // Only x=0 and x=L nodes are selected; the physical planes do not move.
  IndicatorCuboid2D<T> inlet(Vector<T,2>{dx/2,H},Vector<T,2>{-dx/4,0.});
  IndicatorCuboid2D<T> outlet(Vector<T,2>{dx/2,H},Vector<T,2>{L-dx/4,0.});
  geometry.rename(2,3,1,inlet);
  geometry.rename(2,4,1,outlet);
  geometry.clean(); geometry.innerClean(); geometry.checkForErrors(); geometry.print();
  {
    int inletCount=0,outletCount=0;
    auto& g=geometry.getBlockGeometry(0);
    for(int x=0;x<g.getNx();++x) for(int y=0;y<g.getNy();++y) {
      inletCount+=g.get(x,y)==3; outletCount+=g.get(x,y)==4;
    }
    if(inletCount!=N-1 || outletCount!=N-1)
      throw std::runtime_error("Pressure boundary node count mismatch");
  }
  SuperLattice<T,D> lattice(mesh);
  lattice.setUnitConverter<UnitConverter<T,D>>(dx,dt,H,0.015,nu,RHO);
  dynamics::set<BGKdynamics<T,D>>(lattice, geometry, 1);
  boundary::set<boundary::InterpolatedVelocity>(lattice,geometry,2);
  boundary::set<boundary::InterpolatedPressure>(lattice,geometry,3);
  boundary::set<boundary::InterpolatedPressure>(lattice,geometry,4);
  lattice.setParameter<descriptors::OMEGA>(1./tau);
  AnalyticalConst2D<T,T> zeroVelocity(T{0},T{0});
  AnalyticalConst2D<T,T> one(T{1});
  const T rhoIn=converter.getLatticeDensityFromPhysPressure(PIN);
  const T rhoOut=converter.getLatticeDensityFromPhysPressure(POUT);
  AnalyticalConst2D<T,T> inletDensity(rhoIn), outletDensity(rhoOut);
  for (int m : {1,2,3,4}) {
    lattice.defineU(geometry,m,zeroVelocity);
    lattice.iniEquilibrium(geometry,m,one,zeroVelocity);
  }
  lattice.defineRho(geometry,3,inletDensity);
  lattice.defineRho(geometry,4,outletDensity);
  lattice.iniEquilibrium(geometry,3,inletDensity,zeroVelocity);
  lattice.iniEquilibrium(geometry,4,outletDensity,zeroVelocity);
  lattice.initialize();
  lattice.setStatisticsOff();
  auto& block=lattice.getBlock(0);
  auto& geo=geometry.getBlockGeometry(0);
  const int nx=block.getNx(), ny=block.getNy();
  if (nx!=10*N+1 || ny!=N+1) throw std::runtime_error("Unexpected physical node counts");
  if (std::abs(geo.getPhysR({0,0})[1])>1e-12 ||
      std::abs(geo.getPhysR({nx-1,ny-1})[1]-H)>1e-12 ||
      std::abs(geo.getPhysR({nx-1,ny-1})[0]-L)>1e-12)
    throw std::runtime_error("Effective wall or pressure-plane coordinates are wrong");
  if (block.getPlatform()!=Platform::CPU_SIMD) throw std::runtime_error("Expected CPU_SIMD");
  auto snapshot=[&]() {
    lattice.setProcessingContext(ProcessingContext::Evaluation);
    std::vector<Node> nodes(nx*ny);
    for(int x=0;x<nx;++x) for(int y=0;y<ny;++y) {
      T rho,u[2];
      auto cell=block.get(x,y); cell.computeRhoU(rho,u);
      nodes[x*ny+y]={rho,converter.getPhysVelocity(u[0]),converter.getPhysVelocity(u[1])};
      if (!std::isfinite(rho)||!std::isfinite(u[0])||!std::isfinite(u[1])||rho<=0)
        throw std::runtime_error("Non-finite/invalid flow field");
    }
    return nodes;
  };
  auto previous=snapshot();
  double initialMax=0.;
  for(auto q:previous) initialMax=std::max(initialMax,std::hypot(q.ux,q.uy));
  if(initialMax>1e-12) throw std::runtime_error("Initial field is not at rest");
  {
    auto f=output(directory/"run_configuration.json");
    f << "{\n\"N\":"<<N<<",\n\"nx\":"<<nx<<",\n\"ny\":"<<ny
      <<",\n\"total_nodes\":"<<nx*ny<<",\n\"dx_m\":"<<dx<<",\n\"dt_s\":"<<dt
      <<",\n\"tau\":"<<tau<<",\n\"nu_m2_per_s\":"<<nu
      <<",\n\"rho_in_lattice\":"<<rhoIn<<",\n\"rho_out_lattice\":"<<rhoOut
      <<",\n\"pressure_conversion_Pa\":"<<converter.getConversionFactorPressure()
      <<",\n\"bottom_wall_y_m\":0,\n\"top_wall_y_m\":"<<H
      <<",\n\"inlet_x_m\":0,\n\"outlet_x_m\":"<<L
      <<",\n\"initial_max_speed_m_per_s\":"<<initialMax
      <<",\n\"monitor_interval_s\":"<<MONITOR<<",\n\"monitor_steps\":"<<monitorSteps
      <<",\n\"max_time_s\":"<<MAX_TIME<<",\n\"velocity_change_tolerance\":"<<TOL
      <<",\n\"required_consecutive_checks\":"<<CHECKS
      <<",\n\"backend\":\"CPU_SIMD AVX2 + OpenMP\",\n\"threads\":"<<omp_get_max_threads()
      <<",\n\"model\":\"BGK D2Q9 double; no force\","
        "\n\"wall_boundary\":\"InterpolatedVelocity, zero velocity, on-node y=0,H\","
        "\n\"pressure_boundary\":\"InterpolatedPressure at both ends; corners remain no-slip\","
        "\n\"density_conversion\":\"rho_lattice=1+3*p_gauge/(rho_physical*(dx/dt)^2)\"\n}\n";
  }
  auto history=output(directory/"convergence_history.csv");
  history<<"step,time_s,relative_L2_velocity_change,consecutive_checks,max_speed_m_per_s,max_Mach,rho_lattice_min,rho_lattice_max,elapsed_wall_s\n";
  int consecutive=0,step=0; bool converged=false;
  double finalChange=std::numeric_limits<double>::infinity(),maxEverMach=0.;
  const auto start=std::chrono::steady_clock::now();
  for(step=1;step<=maxSteps;++step) {
    lattice.collideAndStream();
    if(step%monitorSteps!=0) continue;
    auto now=snapshot();
    long double diff=0,norm=0; double maxSpeed=0,rmin=1e100,rmax=-1e100;
    for(int x=0;x<nx;++x) for(int y=0;y<ny;++y) {
      const int j=x*ny+y;
      const auto q=now[j],p=previous[j];
      diff+=(q.ux-p.ux)*(q.ux-p.ux)+(q.uy-p.uy)*(q.uy-p.uy);
      norm+=q.ux*q.ux+q.uy*q.uy;
      maxSpeed=std::max(maxSpeed,std::hypot(q.ux,q.uy));
      rmin=std::min(rmin,q.rho); rmax=std::max(rmax,q.rho);
    }
    finalChange=std::sqrt(double(diff/std::max(norm,1e-300L)));
    consecutive=finalChange<TOL ? consecutive+1 : 0;
    const double mach=maxSpeed*dt/dx*std::sqrt(3.);
    maxEverMach=std::max(maxEverMach,mach);
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    history<<step<<','<<step*dt<<','<<finalChange<<','<<consecutive<<','<<maxSpeed<<','<<mach<<','<<rmin<<','<<rmax<<','<<seconds<<'\n';
    history.flush();
    std::cout<<"N="<<N<<" t="<<step*dt<<" change="<<finalChange<<" count="<<consecutive
             <<" max_u="<<maxSpeed<<" Mach="<<mach<<" rho=["<<rmin<<','<<rmax<<"] wall_s="<<seconds<<std::endl;
    if(mach>=0.05) throw std::runtime_error("Measured Mach number exceeded 0.05");
    previous=std::move(now);
    if(consecutive>=CHECKS) {converged=true;break;}
    lattice.setProcessingContext(ProcessingContext::Simulation);
  }
  if(step>maxSteps) step=maxSteps;
  const auto field=snapshot();
  auto node=[&](int x,int y){return field[x*ny+y];};
  {
    auto f=output(directory/"raw_field.csv");
    f<<"x_m,y_m,material,ux_m_per_s,uy_m_per_s,gauge_pressure_Pa,density_kg_per_m3\n";
    for(int x=0;x<nx;++x) for(int y=0;y<ny;++y) {
      const auto pos=geo.getPhysR({x,y}); const auto q=node(x,y);
      f<<pos[0]<<','<<pos[1]<<','<<geo.get(x,y)<<','<<q.ux<<','<<q.uy<<','
       <<converter.getPhysPressure((q.rho-1.)/3.)<<','<<RHO*q.rho<<'\n';
    }
  }
  {
    auto f=output(directory/"velocity_profiles.csv");
    f<<"station,x_m,y_m,ux_m_per_s,uy_m_per_s\n";
    for(const auto& [station,fraction]: std::vector<std::pair<std::string,double>>{
          {"one_third",1./3.},{"middle",.5},{"two_thirds",2./3.}}) {
      int x=std::llround(fraction*(nx-1));
      for(int y=0;y<ny;++y) {auto p=geo.getPhysR({x,y});auto q=node(x,y);
        f<<station<<','<<p[0]<<','<<p[1]<<','<<q.ux<<','<<q.uy<<'\n';}
    }
  }
  {
    auto f=output(directory/"pressure_profile.csv");
    f<<"x_m,mean_gauge_pressure_Pa,cross_section_interior_nodes\n";
    for(int x=0;x<nx;++x) {
      long double p=0; for(int y=1;y<ny-1;++y) p+=converter.getPhysPressure((node(x,y).rho-1.)/3.);
      f<<geo.getPhysR({x,0})[0]<<','<<double(p/(ny-2))<<','<<ny-2<<'\n';
    }
  }
  {
    auto f=output(directory/"wall_shear_raw.csv");
    f<<"x_m,wall,u_wall_m_per_s,u_1_m_per_s,u_2_m_per_s,wall_normal_gradient_per_s,WSS_Pa\n";
    for(int x=0;x<nx;++x) {
      const double xp=geo.getPhysR({x,0})[0]; if(xp<.2*L-1e-12||xp>.8*L+1e-12)continue;
      for(int side=0;side<2;++side){
        const int wall=side?ny-1:0, direction=side?-1:1;
        const double u0=node(x,wall).ux,u1=node(x,wall+direction).ux,u2=node(x,wall+2*direction).ux;
        const double grad=(-3*u0+4*u1-u2)/(2*dx);
        f<<xp<<','<<(side?"top":"bottom")<<','<<u0<<','<<u1<<','<<u2<<','<<grad<<','<<MU*std::abs(grad)<<'\n';
      }
    }
  }
  {
    auto f=output(directory/"mass_flow.csv");
    f<<"section,x_m,mass_flow_kg_per_m_s,volume_flow_m2_per_s\n";
    for(auto [name,x]: std::vector<std::pair<std::string,int>>{{"inlet",0},{"outlet",nx-1},{"middle",(nx-1)/2}}) {
      long double mass=0,volume=0;
      for(int y=0;y<ny;++y){const double w=(y==0||y==ny-1)?.5:1.;const auto q=node(x,y);
        mass+=w*RHO*q.rho*q.ux*dx;volume+=w*q.ux*dx;}
      f<<name<<','<<geo.getPhysR({x,0})[0]<<','<<double(mass)<<','<<double(volume)<<'\n';
    }
  }
  {
    auto f=output(directory/"run_status.json");
    f<<"{\n\"converged\":"<<(converged?"true":"false")<<",\n\"steps\":"<<step
     <<",\n\"physical_time_s\":"<<step*dt<<",\n\"last_relative_L2_velocity_change\":"<<finalChange
     <<",\n\"consecutive_passes\":"<<consecutive<<",\n\"maximum_monitored_Mach\":"<<maxEverMach
     <<",\n\"wall_clock_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n}\n";
  }
  return converged?0:2;
}

int main(int argc,char**argv) {
  try {
    initialize(&argc,&argv);
    if(argc!=3)throw std::runtime_error("Usage: channel_flow N output_directory");
    const int N=std::stoi(argv[1]);if(N!=50&&N!=100&&N!=200)throw std::runtime_error("Use N50, N100, N200");
    return run(N,fs::absolute(argv[2]));
  } catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}
}
