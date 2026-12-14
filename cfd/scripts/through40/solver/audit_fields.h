#pragma once
namespace port {
struct END_APPLY_COUNT : olb::descriptors::FIELD_BASE<1> {};
struct WALL_APPLY_COUNT : olb::descriptors::FIELD_BASE<1> {};
struct WALL_RESIDUAL_RATIO : olb::descriptors::FIELD_BASE<1> {};
struct WALL_EXPECTED : olb::descriptors::FIELD_BASE<9> {};
// Independent, read-only checks surround the unchanged official Bouzidi
// operator (-1). Register these ONLY at bulk-fluid wall-link cells, so the
// end-plane FD reconstruction cannot overwrite an audited population.
struct BeforeWall {
  static constexpr olb::OperatorScope scope=olb::OperatorScope::PerCell;
  int getPriority() const{return -2;}
  template<typename CELL>void apply(CELL&cell) any_platform {
    using V=typename CELL::value_t;using DESCRIPTOR=typename CELL::descriptor_t;
    olb::FieldD<V,DESCRIPTOR,WALL_EXPECTED> expected{};
    for(int i=0;i<9;++i)expected[i]=V{0};
    auto q=cell.template getField<olb::descriptors::BOUZIDI_DISTANCE>();
    for(int i=1;i<DESCRIPTOR::q;++i)if(q[i]>V{0}){
      int opposite=olb::descriptors::opposite<DESCRIPTOR>(i);auto c=olb::descriptors::c<DESCRIPTOR>(i);
      auto solid=cell.neighbor(c);auto fluid=cell.neighbor(olb::descriptors::c<DESCRIPTOR>(opposite));
      if(q[i]<=V{.5})expected[i]=V{2}*q[i]*solid[i]+(V{1}-V{2}*q[i])*cell[i];
      else expected[i]=(solid[i]+(V{2}*q[i]-V{1})*fluid[opposite])/(V{2}*q[i]);
    }
    cell.template setField<WALL_EXPECTED>(expected);
  }
};
struct AfterWall {
  static constexpr olb::OperatorScope scope=olb::OperatorScope::PerCell;
  int getPriority() const{return 1;}
  template<typename CELL>void apply(CELL&cell) any_platform {
    using V=typename CELL::value_t;using DESCRIPTOR=typename CELL::descriptor_t;
    auto q=cell.template getField<olb::descriptors::BOUZIDI_DISTANCE>();auto expected=cell.template getField<WALL_EXPECTED>();
    V residual=0;
    for(int i=1;i<DESCRIPTOR::q;++i)if(q[i]>V{0}){
      V actual=cell[olb::descriptors::opposite<DESCRIPTOR>(i)];
      V scale=olb::util::max(olb::util::abs(actual),olb::util::abs(expected[i]));
      V error=olb::util::abs(actual-expected[i])/(V{1e-12}+V{1e-10}*scale);
      residual=olb::util::max(residual,error);
    }
    cell.template setField<WALL_RESIDUAL_RATIO>(residual);
    V count=cell.template getField<WALL_APPLY_COUNT>();cell.template setField<WALL_APPLY_COUNT>(count+V{1});
  }
};
}
