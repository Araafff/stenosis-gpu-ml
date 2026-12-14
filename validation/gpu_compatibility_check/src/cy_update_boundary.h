#pragma once
#include "cy_stability_boundary.h"
namespace update_trace {
template<typename DESCRIPTOR,typename DYNAMICS,typename CELL,typename PARAMETERS>
void reconstruct(CELL&cell,PARAMETERS&params,typename CELL::value_t rho,typename CELL::value_t*u,
                 typename CELL::value_t*dx,typename CELL::value_t*dy,int kind,int normal0,int normal1) any_platform {
  using V=typename CELL::value_t;FieldD<V,DESCRIPTOR,BOUNDARY_RECORD> r{};
  for(int j=0;j<32;++j)r[j]=V{0};
  r[0]=rho;r[1]=u[0];r[2]=u[1];r[3]=cell.template getField<descriptors::OMEGA>();
  r[4]=dx[0];r[5]=dx[1];r[6]=dy[0];r[7]=dy[1];
  V cross=dx[1]+dy[0];r[8]=util::sqrt(V{2}*dx[0]*dx[0]+V{2}*dy[1]*dy[1]+cross*cross);
  r[9]=params.template get<visco::MU_ZERO>();r[10]=params.template get<visco::MU_INF>();
  r[11]=params.template get<visco::LAMBDA>();r[12]=params.template get<visco::A>();r[13]=params.template get<visco::N>();
  for(int j=0;j<9;++j)r[20+j]=cell[j];
  // Pass these exact arrays to the unmodified proven reconstruction.
  cy_stability::reconstruct<DESCRIPTOR,DYNAMICS>(cell,params,rho,u,dx,dy);
  r[14]=cell.template getField<descriptors::OMEGA>();V pref=-rho/(V{3}*r[14]);
  r[15]=V{2}*dx[0]*pref;r[16]=cross*pref;r[17]=V{2}*dy[1]*pref;
  r[18]=kind;r[19]=V{1};r[30]=normal0;r[31]=normal1;
  cell.template setField<BOUNDARY_RECORD>(r);
}
template<typename T,typename DESCRIPTOR,typename DYNAMICS,int direction,int orientation>
struct Flat:cy_stability::LocalFd<T,DESCRIPTOR,DYNAMICS,direction,orientation> {
  template<typename CELL,typename PARAMETERS>void apply(CELL&cell,PARAMETERS&params) any_platform {
    using V=typename CELL::value_t;V rho,u[2],dx[2],dy[2];
    typename DYNAMICS::MomentaF().computeRhoU(cell,rho,u);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==0>::interpolateVector(dx,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,direction,orientation,direction==1>::interpolateVector(dy,cell);
    reconstruct<DESCRIPTOR,DYNAMICS>(cell,params,rho,u,dx,dy,1,direction,orientation);
  }
};
template<typename T,typename DESCRIPTOR,typename DYNAMICS,int nx,int ny>
struct Corner:cy_stability::LocalCorner<T,DESCRIPTOR,DYNAMICS,nx,ny> {
  template<typename CELL,typename PARAMETERS>void apply(CELL&cell,PARAMETERS&params) any_platform {
    using V=typename CELL::value_t;V rho=V{2}/V{3}*(cell.neighbor({-nx,0}).computeRho()+cell.neighbor({0,-ny}).computeRho())
      -V{1}/V{6}*(cell.neighbor({-2*nx,0}).computeRho()+cell.neighbor({0,-2*ny}).computeRho());
    V u[2],dx[2],dy[2];typename DYNAMICS::MomentaF().computeU(cell,u);
    fd::DirectedGradients2D<V,DESCRIPTOR,0,nx,true>::interpolateVector(dx,cell);
    fd::DirectedGradients2D<V,DESCRIPTOR,1,ny,true>::interpolateVector(dy,cell);
    reconstruct<DESCRIPTOR,DYNAMICS>(cell,params,rho,u,dx,dy,2,nx,ny);
  }
};
template<typename T,typename DESCRIPTOR,typename MIXIN>
struct Velocity:cy_stability::Velocity<T,DESCRIPTOR,MIXIN> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> n){
    if(type==DiscreteNormalType::Flat)return boundaryhelper::MixinDynamicsExchangeDirectionOrientationMomentaPostProcessor<T,DESCRIPTOR,MIXIN,momenta::BasicDirichletVelocityBoundaryTuple,Flat>::construct(n);
    if(type==DiscreteNormalType::ExternalCorner)return boundaryhelper::promisePostProcessorForDynamicsNormal<T,DESCRIPTOR,typename MIXIN::template exchange_momenta<momenta::FixedVelocityBoundaryTuple>,Corner>(n);
    return std::nullopt;
  }
};
template<typename T,typename DESCRIPTOR,typename MIXIN>
struct Pressure:cy_stability::Pressure<T,DESCRIPTOR,MIXIN> {
  std::optional<PostProcessorPromise<T,DESCRIPTOR>> getPostProcessor(DiscreteNormalType type,DiscreteNormal<DESCRIPTOR> n){
    if(type==DiscreteNormalType::Flat)return boundaryhelper::MixinDynamicsExchangeDirectionOrientationMomentaPostProcessor<T,DESCRIPTOR,MIXIN,momenta::BasicDirichletPressureBoundaryTuple,Flat>::construct(n);
    return std::nullopt;
  }
};
}
