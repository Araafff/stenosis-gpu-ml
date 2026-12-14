#pragma once
// CUDA port of the original pilot endpoint reconstruction, using the pinned
// alternative OpenLB typed momenta/equilibrium API. Geometry is unchanged.
// Only stress relaxation changes: use the local FD shear and official CY law,
// as in the original pilot. Corner priority stays zero as in that source.
// The extra counter proves that the device endpoint callback executed.
namespace gpu_end {
using namespace olb;

template<typename DESCRIPTOR,typename DYNAMICS,typename CELL,typename PARAMETERS>
void reconstruct(CELL& cell,PARAMETERS& params,typename CELL::value_t rho,
                 typename CELL::value_t* u,typename CELL::value_t* dx_u,
                 typename CELL::value_t* dy_u) any_platform {
  using V=typename CELL::value_t;
  const V cross=dx_u[1]+dy_u[0];
  const V g=util::sqrt(V{2}*dx_u[0]*dx_u[0]+V{2}*dy_u[1]*dy_u[1]+cross*cross);
  const V nu=visco::CarreauYasuda::computeViscosity(params,g);
  const V omega=V{1}/(V{.5}+V{3}*nu);
  // Record actual FD arguments before reconstruction; write observation fields only.
  if(params.template get<feedback::OBSERVE_STEP>()>V{0}){
    FieldD<V,DESCRIPTOR,feedback::FD_INPUT> q{};V rr,uu[2],pp[3]{};
    lbm<DESCRIPTOR>::computeRhoU(cell,rr,uu);lbm<DESCRIPTOR>::computeStress(cell,rr,uu,pp);
    q[0]=params.template get<feedback::OBSERVE_STEP>();q[1]=rho;q[2]=u[0];q[3]=u[1];
    q[4]=dx_u[0];q[5]=dx_u[1];q[6]=dy_u[0];q[7]=dy_u[1];q[8]=g;q[9]=nu;
    q[10]=cell.template getField<descriptors::OMEGA>();q[11]=omega;
    for(int j=0;j<3;++j)q[12+j]=pp[j];q[15]=V{1};cell.template setField<feedback::FD_INPUT>(q);
  }
  cell.template setField<descriptors::OMEGA>(omega);
  const V pref=-rho/(V{3}*omega);
  V pi[3]={V{2}*dx_u[0]*pref,cross*pref,V{2}*dy_u[1]*pref};
  V eq[DESCRIPTOR::q]{};
  typename DYNAMICS::EquilibriumF().compute(cell,rho,u,eq);
  for(int i=0;i<DESCRIPTOR::q;++i)
    cell[i]=eq[i]+equilibrium<DESCRIPTOR>::template fromPiToFneq<V>(i,pi);
  const V count=cell.template getField<port::END_APPLY_COUNT>();
  cell.template setField<port::END_APPLY_COUNT>(count+V{1});
}

template<typename T,typename DESCRIPTOR,typename DYNAMICS,int direction,int orientation>
struct LocalFd {
  static constexpr OperatorScope scope=OperatorScope::PerCellWithParameters;
  using parameters=typename visco::CarreauYasuda::parameters::template include<feedback::OBSERVE_STEP>;
  int getPriority() const {return 0;}
  static std::vector<MomentsDemand<DESCRIPTOR::d>> getMomentsDemand() {
    return planeFdMomentsDemand<DESCRIPTOR,direction,orientation>();
  }
  template<typename CELL,typename PARAMETERS>
  void apply(CELL& cell,PARAMETERS& params) any_platform {
    using V=typename CELL::value_t;V rho,u[2],dx_u[2],dy_u[2];
    typename DYNAMICS::MomentaF().computeRhoU(cell,rho,u);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==0>::interpolateVector(dx_u,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==1>::interpolateVector(dy_u,cell);
    reconstruct<DESCRIPTOR,DYNAMICS>(cell,params,rho,u,dx_u,dy_u);
  }
};

template<typename T,typename DESCRIPTOR,typename DYNAMICS,int nx,int ny>
struct LocalCorner {
  static constexpr OperatorScope scope=OperatorScope::PerCellWithParameters;
  using parameters=typename visco::CarreauYasuda::parameters::template include<feedback::OBSERVE_STEP>;
  int getPriority() const {return 0;}
  static std::vector<MomentsDemand<DESCRIPTOR::d>> getMomentsDemand() {
    return outerVelocityCornerMomentsDemand<DESCRIPTOR::d>({nx,ny});
  }
  template<typename CELL,typename PARAMETERS>
  void apply(CELL& cell,PARAMETERS& params) any_platform {
    using V=typename CELL::value_t;
    const V rho=V{2}/V{3}*(cell.neighbor({-nx,0}).computeRho()+cell.neighbor({0,-ny}).computeRho())
               -V{1}/V{6}*(cell.neighbor({-2*nx,0}).computeRho()+cell.neighbor({0,-2*ny}).computeRho());
    V u[2],dx_u[2],dy_u[2];typename DYNAMICS::MomentaF().computeU(cell,u);
    fd::DirectedGradients2D<V,DESCRIPTOR,0,nx,true>::interpolateVector(dx_u,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,1,ny,true>::interpolateVector(dy_u,cell);
    reconstruct<DESCRIPTOR,DYNAMICS>(cell,params,rho,u,dx_u,dy_u);
  }
};

template<typename T,typename DESCRIPTOR,typename MIXIN>
struct Velocity:boundary::InterpolatedVelocity<T,DESCRIPTOR,MIXIN> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> n) {
    if(type==DiscreteNormalType::Flat)
      return boundaryhelper::MixinDynamicsExchangeDirectionOrientationMomentaPostProcessor<T,DESCRIPTOR,MIXIN,momenta::BasicDirichletVelocityBoundaryTuple,LocalFd>::construct(n);
    if(type==DiscreteNormalType::ExternalCorner)
      return boundaryhelper::promisePostProcessorForDynamicsNormal<T,DESCRIPTOR,typename MIXIN::template exchange_momenta<momenta::FixedVelocityBoundaryTuple>,LocalCorner>(n);
    return std::nullopt;
  }
};
template<typename T,typename DESCRIPTOR,typename MIXIN>
struct Pressure:boundary::InterpolatedPressure<T,DESCRIPTOR,MIXIN> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> n) {
    if(type==DiscreteNormalType::Flat)
      return boundaryhelper::MixinDynamicsExchangeDirectionOrientationMomentaPostProcessor<T,DESCRIPTOR,MIXIN,momenta::BasicDirichletPressureBoundaryTuple,LocalFd>::construct(n);
    return std::nullopt;
  }
};
}
