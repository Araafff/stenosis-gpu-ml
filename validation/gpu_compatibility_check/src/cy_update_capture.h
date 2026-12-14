#pragma once
struct TraceRow {double v[86];};
static_assert(sizeof(TraceRow)==86*sizeof(double));
template<typename CELL>
TraceRow traceRead(CELL&cell) any_platform {
  TraceRow row{};auto q=steady::read(cell);double rawRho,rawU[2],pi[3];
  lbm<D>::computeRhoU(cell,rawRho,rawU);lbm<D>::computeStress(cell,rawRho,rawU,pi);
  row.v[0]=q.rho;row.v[1]=q.ux;row.v[2]=q.uy;row.v[3]=q.gamma;row.v[4]=q.mu;row.v[5]=q.omega;
  row.v[6]=q.rawRho;row.v[7]=q.rawUx;row.v[8]=q.rawUy;
  for(int j=0;j<3;++j)row.v[9+j]=pi[j];row.v[12]=lbm<D>::computePiNeqNormSqr(cell);
  for(int j=0;j<9;++j)row.v[13+j]=cell[j];
  auto c=cell.template getField<update_trace::COLLISION_RECORD>();auto b=cell.template getField<update_trace::BOUNDARY_RECORD>();
  for(int j=0;j<32;++j){row.v[22+j]=c[j];row.v[54+j]=b[j];}return row;
}
#ifdef EXPECT_GPU
__global__ void traceKernel(gpu::cuda::DeviceBlockLattice<T,D> block,TraceRow*rows,int nx,int ny){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nx*ny){auto cell=block.get(LatticeR<2>{i/ny,i%ny});rows[i]=traceRead(cell);}
}
#endif
struct TraceDump {
  BlockLattice<T,D>& block;int nx,ny;std::vector<TraceRow> rows;
#ifdef EXPECT_GPU
  TraceRow*deviceRows=nullptr;
#endif
  explicit TraceDump(BlockLattice<T,D>& b):block(b),nx(b.getNx()),ny(b.getNy()),rows(nx*ny){
#ifdef EXPECT_GPU
    steady::cudaCheck(cudaMalloc(&deviceRows,rows.size()*sizeof(TraceRow)),"Trace buffer allocation");
#endif
  }
  ~TraceDump(){
#ifdef EXPECT_GPU
    if(deviceRows)cudaFree(deviceRows);
#endif
  }
  void capture(int step,const char*phase){
    steady::synchronize();
#ifdef EXPECT_GPU
    gpu::cuda::DeviceBlockLattice<T,D> device(block.template asConcrete<Platform::GPU_CUDA>());
    traceKernel<<<(rows.size()+127)/128,128>>>(device,deviceRows,nx,ny);
    steady::cudaCheck(cudaGetLastError(),"Trace kernel launch");
    steady::cudaCheck(cudaMemcpy(rows.data(),deviceRows,rows.size()*sizeof(TraceRow),cudaMemcpyDeviceToHost),"Trace readback");
#else
    #pragma omp parallel for schedule(static)
    for(int i=0;i<nx*ny;++i){auto cell=block.get(i/ny,i%ny);rows[i]=traceRead(cell);}
#endif
    std::ofstream f("snapshot.bin",std::ios::binary|std::ios::trunc);f.exceptions(std::ios::failbit|std::ios::badbit);
    f.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(TraceRow));f.close();
    std::cout<<"@TRACE_READY "<<step<<' '<<phase<<std::endl;
  }
};
