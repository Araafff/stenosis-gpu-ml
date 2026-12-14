#pragma once
// Common prescribed startup, not a rheology or relaxation modification.
namespace port {
#ifndef GRID_N
#error "Compile only a declared fine grid"
#endif
inline constexpr int RAMP_STEPS=16384*BATCH_DT_SCALE*(GRID_N/50)*(GRID_N/50),FULL_TARGET_STEPS=8192*BATCH_DT_SCALE*(GRID_N/50)*(GRID_N/50);
inline double inletFactor(int step){
  if(step<=0)return 0.;
  if(step>=RAMP_STEPS)return 1.;
  const double s=double(step)/RAMP_STEPS;
  return s*s*s*(10.+s*(-15.+6.*s));
}
struct TARGET_INLET_U : olb::descriptors::FIELD_BASE<2> {};
struct INLET_RAMP_FACTOR : olb::descriptors::FIELD_BASE<1> {};
struct INLET_APPLIED_FACTOR : olb::descriptors::FIELD_BASE<1> {};
struct ApplyInletRamp {
  static constexpr olb::OperatorScope scope=olb::OperatorScope::PerCellWithParameters;
  using parameters=olb::meta::list<INLET_RAMP_FACTOR>;
  int getPriority()const{return 0;}
  template<typename CELL,typename PARAMETERS>
  void apply(CELL&cell,PARAMETERS&params) any_platform {
    using V=typename CELL::value_t;using DESCRIPTOR=typename CELL::descriptor_t;
    const V factor=params.template get<INLET_RAMP_FACTOR>();
    auto target=cell.template getField<TARGET_INLET_U>();
    // Actual field read by installed BasicDirichletVelocityBoundaryTuple.
    // Its DefineSeparately rule leaves all populations unchanged here.
    using FIELD=olb::momenta::FixedVelocityMomentumGeneric::VELOCITY;
    olb::FieldD<V,DESCRIPTOR,FIELD>u{};
    for(int i=0;i<DESCRIPTOR::d;++i)u[i]=factor*target[i];
    cell.template setField<FIELD>(u);
    cell.template setField<INLET_APPLIED_FACTOR>(factor);
  }
};
}
