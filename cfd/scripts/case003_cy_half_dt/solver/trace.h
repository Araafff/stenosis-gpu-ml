#pragma once
// Read-only samples of completed timesteps. No boundary/collision state is changed.
namespace case003_trace {
inline bool window(int s){return (s>=1999937&&s<=2000000)||(s>=4999937&&s<=5000000)||(s>=14999937&&s<=15000000);}
inline bool windowStart(int s){return s==1999937||s==4999937||s==14999937;}
struct Sample {port::Row row;double pi[3],f[9];};
__global__ void sampleKernel(olb::gpu::cuda::DeviceBlockLattice<T,D>block,const int*indices,const int*materials,Sample*out,int count,int ny){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  int j=indices[i];auto cell=block.get(olb::LatticeR<2>{j/ny,j%ny});Sample value{};
  value.row=port::read(cell,materials[i]);
  double rho,u[2];olb::lbm<D>::computeRhoU(cell,rho,u);olb::lbm<D>::computeStress(cell,rho,u,value.pi);
  for(int q=0;q<9;++q)value.f[q]=cell[q];out[i]=value;
}
struct Trace {
  olb::BlockLattice<T,D>&block;const std::vector<int>&materials;int ny;
  std::vector<int>indices;std::vector<std::string>names;int*di=nullptr,*dm=nullptr;Sample*ds=nullptr;
  std::ofstream file;
  Trace(olb::BlockLattice<T,D>&b,const std::vector<int>&m):block(b),materials(m),ny(b.getNy()),file(output("consecutive_cells.csv")){
    const int coords[][2]={{1999,50},{2000,50},{1998,50},{1999,49},{1999,51},{1999,1},{0,50},{1,50},{2,50},{800,50},{400,50},{1200,50}};
    const char*labels[]={"saved_closure_hotspot","outlet_center","interior_upstream_neighbor","hotspot_lower","hotspot_upper","near_wall_outlet","inlet_center","first_interior_center","second_interior_center","throat_center","upstream_control","downstream_control"};
    for(int j=0;j<12;++j){indices.push_back(coords[j][0]*ny+coords[j][1]);names.emplace_back(labels[j]);}
    indices.push_back(indices[0]);names.emplace_back("window_max_adjacent_change");
    port::cudaCheck(cudaMalloc(&di,indices.size()*sizeof(int)),"Trace index allocation");
    port::cudaCheck(cudaMalloc(&dm,indices.size()*sizeof(int)),"Trace material allocation");
    port::cudaCheck(cudaMalloc(&ds,indices.size()*sizeof(Sample)),"Trace sample allocation");upload();
    file<<"step,time_s,stage,point,ix,iy,x_m,y_m,material,rho_lattice,ux_m_s,uy_m_s,shear_rate_poststream_per_s,viscosity_after_boundary_Pa_s,omega_after_boundary,shear_rate_last_collision_per_s,viscosity_last_collision_Pa_s,omega_last_collision,Pi_xx_lattice,Pi_xy_lattice,Pi_yy_lattice";
    for(int q=0;q<9;++q)file<<",f"<<q<<"_shifted_lattice";file<<'\n';
  }
  void upload(){std::vector<int>mat;for(int j:indices){if(j<0||j>=int(materials.size())||(materials[j]!=1&&materials[j]!=3&&materials[j]!=4))throw std::runtime_error("Trace point outside active fluid");mat.push_back(materials[j]);}
    port::cudaCheck(cudaMemcpy(di,indices.data(),indices.size()*sizeof(int),cudaMemcpyHostToDevice),"Trace indices upload");
    port::cudaCheck(cudaMemcpy(dm,mat.data(),mat.size()*sizeof(int),cudaMemcpyHostToDevice),"Trace materials upload");}
  void setWorst(int index){indices.back()=index;upload();}
  void save(int step){olb::gpu::cuda::DeviceBlockLattice<T,D>device(block.template asConcrete<olb::Platform::GPU_CUDA>());
    sampleKernel<<<1,32>>>(device,di,dm,ds,int(indices.size()),ny);port::cudaCheck(cudaGetLastError(),"Trace read-only kernel");
    std::vector<Sample>samples(indices.size());port::cudaCheck(cudaMemcpy(samples.data(),ds,samples.size()*sizeof(Sample),cudaMemcpyDeviceToHost),"Trace readback");
    for(int i=0;i<int(indices.size());++i){const auto&s=samples[i];const auto&r=s.row;int j=indices[i];
      file<<step<<','<<step*port::DT<<",completed_after_boundaries,"<<names[i]<<','<<j/ny<<','<<j%ny<<','<<(j/ny)*port::DX<<','<<(j%ny)*port::DX<<','<<r.material<<','<<r.rho<<','<<r.ux<<','<<r.uy<<','<<r.gamma<<','<<r.mu<<','<<r.omega<<','<<r.collisionGamma<<','<<r.collisionMu<<','<<r.collisionOmega;
      for(double v:s.pi)file<<','<<v;for(double v:s.f)file<<','<<v;file<<'\n';}
    file.flush();}
  ~Trace(){if(di)cudaFree(di);if(dm)cudaFree(dm);if(ds)cudaFree(ds);}
};
}
