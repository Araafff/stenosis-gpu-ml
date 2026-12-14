// Installed algebraic model only. No lattice, geometry, collision or time step.
#include <olb.h>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include "pilot_config.h"

struct Parameters {
  double dx,dt;bool newtonian;
  template<typename FIELD> double get() const {
    using namespace olb;
    if constexpr(std::is_same_v<FIELD,visco::MU_ZERO>)return (newtonian?physical::MUN:physical::MU0)/physical::RHO*dt/(dx*dx);
    else if constexpr(std::is_same_v<FIELD,visco::MU_INF>)return (newtonian?physical::MUN:physical::MUINF)/physical::RHO*dt/(dx*dx);
    else if constexpr(std::is_same_v<FIELD,visco::LAMBDA>)return physical::LAMBDA/dt;
    else if constexpr(std::is_same_v<FIELD,visco::A>)return physical::A;
    else if constexpr(std::is_same_v<FIELD,visco::N>)return physical::NEXP;
  }
};
int main(){
  std::cout<<std::setprecision(17)<<"model,N,shear_rate_per_s,OpenLB_dynamic_viscosity_Pa_s\n";
  for(bool newtonian:{true,false})for(int n:{50,100,200}){
    double dx=physical::H/n,dt=physical::DT_N2/(n*n);Parameters parameters{dx,dt,newtonian};
    for(int i=0;i<=120;++i){double gamma=i?std::pow(10.,-8.+12.*(i-1)/119.):0.;
      double nu=olb::visco::CarreauYasuda::computeViscosity(parameters,gamma*dt);
      double mu=nu*physical::RHO*dx*dx/dt;
      std::cout<<(newtonian?"Newtonian":"CY")<<','<<n<<','<<gamma<<','<<mu<<'\n';
    }
  }
}
