#pragma once
// Record a same-phase pair while retaining the installed CY collision.
namespace pilot {
struct COLLISION_GAMMA : olb::descriptors::FIELD_BASE<1> {};
struct COLLISION_OMEGA : olb::descriptors::FIELD_BASE<1> {};
struct RecordedCY {
  using parameters=typename olb::visco::OmegaFromCell<olb::collision::BGK,olb::visco::CarreauYasuda>::parameters;
  static constexpr bool is_vectorizable=false;
  static std::string getName(){return "RecordedInstalledCY";}
  template<typename DESCRIPTOR,typename MOMENTA,typename EQUILIBRIUM>
  struct type {
    using Installed=typename olb::visco::OmegaFromCell<olb::collision::BGK,olb::visco::CarreauYasuda>::template type<DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
    using Momenta=typename MOMENTA::template type<DESCRIPTOR>;
    static constexpr bool is_vectorizable=false;
    template<typename CELL,typename PARAMETERS,typename V=typename CELL::value_t>
    olb::CellStatistic<V> apply(CELL& cell,PARAMETERS& parameters) any_platform {
      V rho,u[DESCRIPTOR::d],pi[olb::util::TensorVal<DESCRIPTOR>::n]{};
      Momenta().computeAllMomenta(cell,rho,u,pi);
      const V old=cell.template getField<olb::descriptors::OMEGA>();
      const V pre=V{.5}*olb::descriptors::invCs2<V,DESCRIPTOR>()*old/rho;
      const V gamma=olb::util::sqrt(V{2}*pre*pre*olb::lbm<DESCRIPTOR>::computePiNeqNormSqr(cell));
      auto result=Installed().apply(cell,parameters);
      cell.template setField<COLLISION_GAMMA>(gamma);
      cell.template setField<COLLISION_OMEGA>(cell.template getField<olb::descriptors::OMEGA>());
      return result;
    }
  };
};
template<typename T,typename DESCRIPTOR>
using RecordedDynamics=olb::dynamics::Tuple<T,DESCRIPTOR,olb::momenta::BulkTuple,olb::equilibria::SecondOrder,RecordedCY>;
}
