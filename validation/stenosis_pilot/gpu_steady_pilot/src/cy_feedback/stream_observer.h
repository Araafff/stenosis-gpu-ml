#pragma once
namespace feedback {
// Installed PostStream priorities: this observer -3; wall audit -2;
// Bouzidi -1; FD endpoints 0; wall audit 1. No population/OMEGA writes.
struct BeforeBoundary {
  static constexpr olb::OperatorScope scope=olb::OperatorScope::PerCellWithParameters;
  using parameters=olb::meta::list<OBSERVE_STEP>;
  int getPriority()const{return -3;}
  template<typename CELL,typename PARAMETERS>
  void apply(CELL&cell,PARAMETERS&params) any_platform {
    using V=typename CELL::value_t;using DESCRIPTOR=typename CELL::descriptor_t;
    const V step=params.template get<OBSERVE_STEP>();if(step==V{0})return;
    olb::FieldD<V,DESCRIPTOR,BEFORE_BOUNDARY> out{};
    V rho,u[2],rawRho,raw[2],pi[3]{};cell.computeRhoU(rho,u);
    olb::lbm<DESCRIPTOR>::computeRhoU(cell,rawRho,raw);
    olb::lbm<DESCRIPTOR>::computeStress(cell,rawRho,raw,pi);
    out[0]=step;out[1]=rho;out[2]=u[0];out[3]=u[1];out[4]=rawRho;out[5]=raw[0];out[6]=raw[1];
    out[7]=cell.template getField<olb::descriptors::OMEGA>();
    out[8]=cell.template getField<pilot::COLLISION_GAMMA>();out[9]=cell.template getField<pilot::COLLISION_OMEGA>();
    for(int j=0;j<3;++j)out[10+j]=pi[j];out[13]=olb::lbm<DESCRIPTOR>::computePiNeqNormSqr(cell);
    for(int j=0;j<9;++j)out[14+j]=cell[j];out[23]=cell.template getField<port::END_APPLY_COUNT>();
    cell.template setField<BEFORE_BOUNDARY>(out);
  }
};
}
