#pragma once
#include "cy_boundary_capture.h"
// Retain all existing strict valid-interior/stage checks. Add early completed
// hydrodynamic stops and coordinates, which the earlier logs did not record.
struct StabilityCapture:DebugCapture {
  std::ofstream extrema{"extrema_history.csv"};
  explicit StabilityCapture(BlockLattice<T,D>& b,SuperGeometry<T,2>& g,double dx,double dt):DebugCapture(b,g,dx,dt) {
    extrema<<"step,phase,completed,max_Mach,max_Mach_ix,max_Mach_iy,max_Mach_material,min_rho,min_rho_ix,min_rho_iy,min_rho_material,max_rho,max_rho_ix,max_rho_iy,max_rho_material,relative_density_range,max_completed_raw_momenta_density_difference,max_completed_raw_momenta_velocity_difference_m_s,max_boundary_mu_law_difference_Pa_s\n";
    extrema<<std::setprecision(17);
  }
  void check(int at,std::string label) {
    DebugCapture::check(at,label);
    const auto&s=recent.back();int imin=0,imax=0,iv=0;double maxSpeed=-1,rawRhoDiff=0,rawUDiff=0,boundaryMuDiff=0;
    const bool completed=(label=="after_initialize"||label=="after_boundaries");
    for(int i=0;i<nx*ny;++i){const auto&q=s.data[i];
      if(q.rho<s.data[imin].rho)imin=i;if(q.rho>s.data[imax].rho)imax=i;
      double speed=std::hypot(q.ux,q.uy);if(speed>maxSpeed){maxSpeed=speed;iv=i;}
      if(completed){rawRhoDiff=std::max(rawRhoDiff,std::abs(q.rawRho-q.rho));rawUDiff=std::max(rawUDiff,std::hypot(q.rawUx-q.ux,q.rawUy-q.uy));
        if(geometry.getBlockGeometry(0).get(i/ny,i%ny)!=1)boundaryMuDiff=std::max(boundaryMuDiff,std::abs(q.mu-q.muLaw));}
    }
    double mach=maxSpeed*dt/dx*std::sqrt(3.0),span=s.data[imax].rho-s.data[imin].rho;
    auto loc=[&](int i){extrema<<i/ny<<','<<i%ny<<','<<geometry.getBlockGeometry(0).get(i/ny,i%ny);};
    extrema<<at<<','<<label<<','<<completed<<','<<mach<<',';loc(iv);
    extrema<<','<<s.data[imin].rho<<',';loc(imin);extrema<<','<<s.data[imax].rho<<',';loc(imax);
    extrema<<','<<span<<',';
    if(completed)extrema<<rawRhoDiff<<','<<rawUDiff<<','<<boundaryMuDiff;else extrema<<",,";
    extrema<<'\n';extrema.flush();
    std::string reason;
    if(completed&&span>=.01)reason="DENSITY_RANGE_GE_0.01";
    if(completed&&mach>=.05)reason+=(reason.empty()?"":";")+std::string("MACH_GE_0.05");
    if(completed&&(rawRhoDiff>1e-10||rawUDiff>1e-10))reason+=(reason.empty()?"":";")+std::string("COMPLETED_RAW_MOMENTA_MISMATCH");
    if(!reason.empty()){
      std::ofstream f("first_limit.csv");header(f);
      // Always include both density extrema and the fastest cell, in that
      // order. A density range is a two-location diagnostic.
      row(f,s,imin/ny,imin%ny);row(f,s,imax/ny,imax%ny);row(f,s,iv/ny,iv%ny);
      std::ofstream context("first_limit_context.csv");header(context);
      for(const auto&old:recent)for(int i:{imin,imax,iv})row(context,old,i/ny,i%ny);
      std::ofstream status("diagnostic_status.json");status<<std::setprecision(17)
        <<"{\"status\":\"HYDRODYNAMIC_LIMIT\",\"step\":"<<at<<",\"physical_time_s\":"<<at*dt
        <<",\"phase\":\""<<label<<"\",\"reason\":\""<<reason
        <<"\",\"max_Mach\":"<<mach<<",\"relative_density_range\":"<<span<<"}\n";
      std::cout<<"FIRST_COMPLETED_LIMIT step="<<at<<" reason="<<reason
        <<" rho_min_cell="<<imin/ny<<','<<imin%ny<<" rho_max_cell="<<imax/ny<<','<<imax%ny
        <<" fastest_cell="<<iv/ny<<','<<iv%ny<<std::endl;
      throw std::runtime_error("Completed-state hydrodynamic limit exceeded; stopped immediately");
    }
  }
};
