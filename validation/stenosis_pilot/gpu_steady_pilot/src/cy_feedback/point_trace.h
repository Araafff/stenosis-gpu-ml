#pragma once
// Read-only device observations. No descriptor, dynamics, population or OMEGA writes.
namespace oscillation {
static_assert(port::N==100);
inline constexpr int COUNT=64, FIRST=500000, SECOND=1000000, LIMIT=SECOND+COUNT-1;
inline int window(int step){return step>=FIRST&&step<FIRST+COUNT?1:step>=SECOND&&step<SECOND+COUNT?2:0;}
struct Point {int x,y,material;};
struct Sample {port::Row state;double populations[9],pi[3],piNorm,beforeBoundary[24],fd[16];};
__global__ void samplePoints(olb::gpu::cuda::DeviceBlockLattice<T,D> block,const Point*points,Sample*out,int count){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  auto cell=block.get(olb::LatticeR<2>{points[i].x,points[i].y});Sample s{};
  s.state=port::read(cell,points[i].material);
  double rho,u[2];olb::lbm<D>::computeRhoU(cell,rho,u);
  olb::lbm<D>::computeStress(cell,rho,u,s.pi);
  s.piNorm=olb::lbm<D>::computePiNeqNormSqr(cell);
  for(int q=0;q<9;++q)s.populations[q]=cell[q];
  for(int j=0;j<24;++j)s.beforeBoundary[j]=cell.template getFieldComponent<feedback::BEFORE_BOUNDARY>(j);
  for(int j=0;j<16;++j)s.fd[j]=cell.template getFieldComponent<feedback::FD_INPUT>(j);out[i]=s;
}
struct Trace {
  olb::BlockLattice<T,D>&block;std::vector<Point>points;std::vector<std::string>names;
  Point*devicePoints=nullptr;Sample*deviceSamples=nullptr;std::ofstream file,fdFile;int completed=0;
  Trace(olb::BlockLattice<T,D>&b,olb::SuperGeometry<T,2>&geo):block(b),file(output("cell_trace.csv")),fdFile(output("fd_inputs.csv")){
    auto add=[&](int x,int y,const char*name,int expected){
      int m=geo.getBlockGeometry(0).get(x,y);if(m!=expected)throw std::runtime_error("Trace cell material mismatch");
      points.push_back({x,y,m});names.emplace_back(name);
    };
    add(2,50,"worst_interior",1);add(1,50,"upstream_neighbour",1);add(3,50,"downstream_neighbour",1);
    add(4,50,"second_downstream",1);add(2,49,"lower_neighbour",1);add(2,51,"upper_neighbour",1);
    add(0,50,"inlet_control",3);add(2000,50,"outlet_control",4);add(2,1,"near_wall_control",1);
    add(100,50,"straight_control",1);add(500,50,"pressure_upstream_control",1);
    add(800,50,"throat_control",1);add(1200,50,"downstream_control",1);
    add(1,49,"upstream_lower",1);add(1,51,"upstream_upper",1);add(3,49,"downstream_lower",1);add(3,51,"downstream_upper",1);
    add(0,49,"inlet_lower",3);add(0,51,"inlet_upper",3);
    auto directions=output("population_directions.csv");directions<<"population,cx,cy\n";
    for(int j=0;j<9;++j)directions<<j<<','<<olb::descriptors::c<D>(j,0)<<','<<olb::descriptors::c<D>(j,1)<<'\n';
    fdFile<<"window,step,time_s,cell,ix,iy,x_m,y_m,material,rho_lattice,ux_m_s,uy_m_s,dx_ux_per_s,dx_uy_per_s,dy_ux_per_s,dy_uy_per_s,FD_gamma_per_s,FD_mu_Pa_s,old_omega,new_omega,PiNeq_before_FD_xx_lattice,PiNeq_before_FD_xy_lattice,PiNeq_before_FD_yy_lattice\n";
    port::cudaCheck(cudaMalloc(&devicePoints,points.size()*sizeof(Point)),"Trace point allocation");
    port::cudaCheck(cudaMalloc(&deviceSamples,points.size()*sizeof(Sample)),"Trace sample allocation");
    port::cudaCheck(cudaMemcpy(devicePoints,points.data(),points.size()*sizeof(Point),cudaMemcpyHostToDevice),"Trace points upload");
    file<<"window,step,time_s,population_state_time_s,parity,stage,cell,ix,iy,x_m,y_m,material,rho_lattice,density_kg_m3,ux_m_s,uy_m_s,raw_rho_lattice,raw_ux_m_s,raw_uy_m_s,omega,mu_Pa_s,shear_from_current_populations_per_s,collision_record_gamma_per_s,collision_record_mu_Pa_s,collision_record_omega,PiNeq_xx_lattice,PiNeq_xy_lattice,PiNeq_yy_lattice,PiNeq_norm_squared_lattice,PiNeq_xx_scaled_Pa,PiNeq_xy_scaled_Pa,PiNeq_yy_scaled_Pa,end_apply_count,wall_apply_count,inlet_applied_factor";
    for(int q=0;q<9;++q)file<<",f"<<q;file<<'\n';
  }
  ~Trace(){if(devicePoints)cudaFree(devicePoints);if(deviceSamples)cudaFree(deviceSamples);}
  void save(int step,const char*stage){
    if(!window(step))return;
    // collideAndStream() in the pinned source is exactly collide(); stream().
    // Extra barriers/readbacks occur ONLY in the two sampling windows.
    port::synchronize();
    olb::gpu::cuda::DeviceBlockLattice<T,D>device(block.template asConcrete<olb::Platform::GPU_CUDA>());
    samplePoints<<<1,32>>>(device,devicePoints,deviceSamples,int(points.size()));
    port::cudaCheck(cudaGetLastError(),"Point trace kernel");std::vector<Sample>rows(points.size());
    port::cudaCheck(cudaMemcpy(rows.data(),deviceSamples,rows.size()*sizeof(Sample),cudaMemcpyDeviceToHost),"Point trace readback");
    const double stressScale=physical::RHO*port::DX*port::DX/(port::DT*port::DT);
    auto emit=[&](const char*stage,const std::vector<Sample>&rows){
    const double stateTime=(std::string(stage)=="before_collision"?step-1:step)*port::DT;
    for(std::size_t i=0;i<rows.size();++i){const auto&s=rows[i];const auto&r=s.state;const auto&p=points[i];
      file<<window(step)<<','<<step<<','<<step*port::DT<<','<<stateTime<<','<<(step%2?"odd":"even")<<','<<stage<<','<<names[i]<<','<<p.x<<','<<p.y<<','<<p.x*port::DX<<','<<p.y*port::DX<<','<<p.material
        <<','<<r.rho<<','<<r.rho*physical::RHO<<','<<r.ux<<','<<r.uy<<','<<r.rawRho<<','<<r.rawUx<<','<<r.rawUy<<','<<r.omega<<','<<r.mu<<','<<r.gamma<<','<<r.collisionGamma<<','<<r.collisionMu<<','<<r.collisionOmega;
      for(double v:s.pi)file<<','<<v;file<<','<<s.piNorm;for(double v:s.pi)file<<','<<v*stressScale;
      file<<','<<r.endCount<<','<<r.wallCount<<','<<r.appliedFactor;for(double v:s.populations)file<<','<<v;file<<'\n';
    }
    };
    if(std::string(stage)=="completed_after_boundaries"){
      auto streamed=rows;
      for(std::size_t i=0;i<rows.size();++i){
        auto&ss=streamed[i];auto&rr=ss.state;const auto&q=rows[i].beforeBoundary;
        if(q[0]!=step)throw std::runtime_error("Native pre-boundary observer did not execute at declared step");
        rr.rho=q[1];rr.ux=q[2]*port::DX/port::DT;rr.uy=q[3]*port::DX/port::DT;
        rr.rawRho=q[4];rr.rawUx=q[5]*port::DX/port::DT;rr.rawUy=q[6]*port::DX/port::DT;rr.omega=q[7];
        rr.collisionGamma=q[8]/port::DT;rr.collisionOmega=q[9];rr.collisionMu=(1/q[9]-.5)/3*physical::RHO*port::DX*port::DX/port::DT;
        rr.mu=(1/q[7]-.5)/3*physical::RHO*port::DX*port::DX/port::DT;
        for(int j=0;j<3;++j)ss.pi[j]=q[10+j];ss.piNorm=q[13];rr.gamma=olb::util::sqrt(2*olb::util::pow(1.5*rr.omega/rr.rho,2)*ss.piNorm)/port::DT;
        for(int j=0;j<9;++j)ss.populations[j]=q[14+j];rr.endCount=q[23];
        // Wall counters at this intermediate stage are not copied from a later stage.
        rr.wallCount=-1;rr.wallRatio=-1;
        if(points[i].material==3||points[i].material==4){
          const auto&v=rows[i].fd;if(v[0]!=step||v[15]!=1)throw std::runtime_error("FD input recorder not executed");const auto&p=points[i];
          fdFile<<window(step)<<','<<step<<','<<step*port::DT<<','<<names[i]<<','<<p.x<<','<<p.y<<','<<p.x*port::DX<<','<<p.y*port::DX<<','<<p.material
            <<','<<v[1]<<','<<v[2]*port::DX/port::DT<<','<<v[3]*port::DX/port::DT;
          for(int j=4;j<9;++j)fdFile<<','<<v[j]/port::DT;
          fdFile<<','<<v[9]*physical::RHO*port::DX*port::DX/port::DT<<','<<v[10]<<','<<v[11];
          for(int j=12;j<15;++j)fdFile<<','<<v[j];fdFile<<'\n';
        }
      }
      emit("after_stream_before_boundaries",streamed);fdFile.flush();
    }
    emit(stage,rows);
    file.flush();if(std::string(stage)=="completed_after_boundaries")++completed;
  }
};
}
