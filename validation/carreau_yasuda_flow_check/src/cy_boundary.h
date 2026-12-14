#pragma once
// External-case adaptation of installed StraightFdBoundaryProcessor2D and
// OuterVelocityCornerProcessor2D: same gradient/equilibrium APIs, but the
// viscosity and relaxation are evaluated locally with installed OpenLB CY.
namespace cy_boundary {
using namespace olb;

template<typename CELL, typename PARAMETERS, typename V=typename CELL::value_t>
void reconstruct(CELL& cell, PARAMETERS& parameters, V rho, V* u, V* dx_u, V* dy_u) {
  using DESCRIPTOR=typename CELL::descriptor_t;
  const V g=util::sqrt(2*dx_u[0]*dx_u[0]+2*dy_u[1]*dy_u[1]
                       +(dy_u[0]+dx_u[1])*(dy_u[0]+dx_u[1]));
  const V nu=visco::CarreauYasuda::computeViscosity(parameters,g);
  const V omega=V{1}/(V{3}*nu+V{.5});
  cell.template setField<descriptors::OMEGA>(omega);
  const V pref=-rho/(V{3}*omega);
  V pi[3]={V{2}*dx_u[0]*pref,(dy_u[0]+dx_u[1])*pref,V{2}*dy_u[1]*pref};
  V eq[DESCRIPTOR::q]{};
  cell.getDynamics().computeEquilibrium(cell,rho,u,eq);
  for(int i=0;i<DESCRIPTOR::q;++i)
    cell[i]=eq[i]+equilibrium<DESCRIPTOR>::template fromPiToFneq<V>(i,pi);
}

template<typename T,typename DESCRIPTOR,int direction,int orientation>
struct LocalFd {
  static constexpr OperatorScope scope=OperatorScope::PerCellWithParameters;
  using parameters=visco::CarreauYasuda::parameters;
  int getPriority() const {return 0;}
  template<typename CELL,typename PARAMETERS>
  void apply(CELL& cell,PARAMETERS& params) {
    using V=typename CELL::value_t;
    V rho,u[2],dx_u[2],dy_u[2];
    cell.computeRhoU(rho,u);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==0>::interpolateVector(dx_u,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==1>::interpolateVector(dy_u,cell);
    reconstruct(cell,params,rho,u,dx_u,dy_u);
  }
};

template<typename T,typename DESCRIPTOR,int nx,int ny>
struct LocalCorner {
  static constexpr OperatorScope scope=OperatorScope::PerCellWithParameters;
  using parameters=visco::CarreauYasuda::parameters;
  int getPriority() const {return 0;}
  template<typename CELL,typename PARAMETERS>
  void apply(CELL& cell,PARAMETERS& params) {
    using V=typename CELL::value_t;
    const V rho=V{2}/V{3}*(cell.neighbor({-nx,0}).computeRho()+cell.neighbor({0,-ny}).computeRho())
               -V{1}/V{6}*(cell.neighbor({-2*nx,0}).computeRho()+cell.neighbor({0,-2*ny}).computeRho());
    V u[2],dx_u[2],dy_u[2];cell.computeU(u);
    fd::DirectedGradients2D<V,DESCRIPTOR,0,nx,true>::interpolateVector(dx_u,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,1,ny,true>::interpolateVector(dy_u,cell);
    reconstruct(cell,params,rho,u,dx_u,dy_u);
  }
};

template<typename T,typename DESCRIPTOR>
struct Velocity : boundary::InterpolatedVelocity<T,DESCRIPTOR,CarreauYasudaBGKdynamics<T,DESCRIPTOR>> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(
      DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> normal) {
    switch(type) {
      case DiscreteNormalType::Flat:
        return boundaryhelper::promisePostProcessorForDirectionOrientation<T,DESCRIPTOR,LocalFd>(normal);
      case DiscreteNormalType::ExternalCorner:
        return boundaryhelper::promisePostProcessorForNormal<T,DESCRIPTOR,LocalCorner>(normal);
      default:return std::nullopt;
    }
  }
};

template<typename T,typename DESCRIPTOR>
struct Pressure : boundary::InterpolatedPressure<T,DESCRIPTOR,CarreauYasudaBGKdynamics<T,DESCRIPTOR>> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(
      DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> normal) {
    if(type==DiscreteNormalType::Flat)
      return boundaryhelper::promisePostProcessorForDirectionOrientation<T,DESCRIPTOR,LocalFd>(normal);
    return std::nullopt;
  }
};
} // namespace cy_boundary
