#pragma once
// Diagnostic fields only. Original collision/reconstruction functions still
// perform every population and OMEGA update. Original sources are untouched.
namespace update_trace {
using namespace olb;
struct COLLISION_RECORD:descriptors::FIELD_BASE<32>{};
struct BOUNDARY_RECORD:descriptors::FIELD_BASE<32>{};
struct RecordedCollision {
  using Official=visco::OmegaFromCell<collision::BGK,visco::CarreauYasuda>;
  using parameters=typename Official::parameters;
  static constexpr bool is_vectorizable=false;
  static std::string getName(){return "InputRecordingInstalledCY";}
  template<typename DESCRIPTOR,typename MOMENTA,typename EQUILIBRIUM>
  struct type {
    using Installed=typename Official::template type<DESCRIPTOR,MOMENTA,EQUILIBRIUM>;
    using Momenta=typename MOMENTA::template type<DESCRIPTOR>;
    static constexpr bool is_vectorizable=false;
    template<typename CELL,typename PARAMETERS,typename V=typename CELL::value_t>
    CellStatistic<V> apply(CELL&cell,PARAMETERS&params) any_platform {
      V rho,u[2],pi[3],rawrho,rawu[2];Momenta().computeAllMomenta(cell,rho,u,pi);
      lbm<DESCRIPTOR>::computeRhoU(cell,rawrho,rawu);
      FieldD<V,DESCRIPTOR,COLLISION_RECORD> r{};
      for(int j=0;j<32;++j)r[j]=V{0};
      r[0]=rho;r[1]=u[0];r[2]=u[1];r[3]=cell.template getField<descriptors::OMEGA>();
      for(int j=0;j<3;++j)r[4+j]=pi[j];
      r[7]=lbm<DESCRIPTOR>::computePiNeqNormSqr(cell);
      V pre2=V{.5}*descriptors::invCs2<V,DESCRIPTOR>()*r[3]/rho;pre2*=pre2;
      r[8]=util::sqrt(V{2}*pre2*r[7]);
      r[9]=params.template get<visco::MU_ZERO>();r[10]=params.template get<visco::MU_INF>();
      r[11]=params.template get<visco::LAMBDA>();r[12]=params.template get<visco::A>();r[13]=params.template get<visco::N>();
      r[14]=params.template get<descriptors::OMEGA>();
      for(int j=0;j<9;++j)r[18+j]=cell[j];
      r[27]=rawrho;r[28]=rawu[0];r[29]=rawu[1];r[30]=pi[0]*pi[0]+2*pi[1]*pi[1]+pi[2]*pi[2];
      // No replacement collision: delegate once with the same cell/parameters.
      auto result=Installed().apply(cell,params);
      r[15]=cell.template getField<descriptors::OMEGA>();r[16]=(V{1}/r[15]-V{.5})/V{3};r[17]=V{1};
      cell.template setField<COLLISION_RECORD>(r);return result;
    }
  };
};
template<typename T,typename DESCRIPTOR>
using Dynamics=dynamics::Tuple<T,DESCRIPTOR,momenta::BulkTuple,equilibria::SecondOrder,RecordedCollision>;
}
