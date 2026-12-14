// Algebra-only probe using saved stencils. No lattice, geometry, timestep loop
// or simulation. Passing this does not establish OpenLB GPU flow verification.
#include <olb.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <cmath>
using namespace olb;
constexpr double DX=.003/50,DT=.001/50,RHO=1060;
struct Input {int orientation;double gamma,u0[2],un1[2],un2[2],ym[2],yp[2];};
struct Output {double gamma,mu,omega,fdGamma,fdMu,fdOmega;};
// Read-only adapter to the exact get<FIELD>() interface consumed by the
// installed templated model. The law itself is never implemented here.
struct ModelParameters {
  template<typename F> any_platform double get() const {
    if constexpr(std::is_same_v<F,visco::MU_ZERO>)return .16/RHO*DT/(DX*DX);
    else if constexpr(std::is_same_v<F,visco::MU_INF>)return .0035/RHO*DT/(DX*DX);
    else if constexpr(std::is_same_v<F,visco::LAMBDA>)return 8.2/DT;
    else if constexpr(std::is_same_v<F,visco::A>)return .64;
    else {static_assert(std::is_same_v<F,visco::N>);return .2128;}
  }
};
any_platform inline Output evaluate(const Input& in){
  ModelParameters params;Output out{};out.gamma=in.gamma;
  double nu=visco::CarreauYasuda::computeViscosity(params,in.gamma*DT);
  out.mu=nu*RHO*DX*DX/DT;out.omega=1/(.5+3*nu);
  double normal[2],tangent[2];
  for(int k=0;k<2;++k){
    // Match installed FD evaluation on lattice velocities, including operation
    // ordering and the subtraction of nearly equal values.
    double u0=in.u0[k]*DT/DX,u1=in.un1[k]*DT/DX,u2=in.un2[k]*DT/DX;
    normal[k]=in.orientation?-in.orientation*fd::boundaryGradient(u0,u1,u2):fd::centralGradient(u2,u1);
    tangent[k]=fd::centralGradient(in.yp[k]*DT/DX,in.ym[k]*DT/DX);
  }
  double cross=normal[1]+tangent[0];
  double g=util::sqrt(2*normal[0]*normal[0]+2*tangent[1]*tangent[1]+cross*cross);
  out.fdGamma=g/DT;nu=visco::CarreauYasuda::computeViscosity(params,g);
  out.fdMu=nu*RHO*DX*DX/DT;out.fdOmega=1/(.5+3*nu);return out;
}
#ifdef EXPECT_GPU
__global__ void evaluateGPU(const Input* inputs,Output* outputs,int n){int j=threadIdx.x+blockIdx.x*blockDim.x;if(j<n)outputs[j]=evaluate(inputs[j]);}
void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
#endif
int main(int argc,char**argv){try{
  static_assert(sizeof(double)==8&&std::numeric_limits<double>::digits==53);
  if(argc!=3)throw std::runtime_error("Usage: probe inputs.csv output.csv (algebra only)");
  std::ifstream file(argv[1]);file.exceptions(std::ios::badbit);if(!file)throw std::runtime_error("Cannot open saved inputs");
  std::string line;std::getline(file,line);std::vector<Input> inputs;
  while(std::getline(file,line)){std::istringstream stream(line);std::string token;std::vector<std::string> values;
    while(std::getline(stream,token,','))values.push_back(token);
    if(values.size()!=15)throw std::runtime_error("Expected15 saved-stencil columns");
    Input q{};q.orientation=std::stoi(values[3]);q.gamma=std::stod(values[4]);
    double* vecs[]={q.u0,q.un1,q.un2,q.ym,q.yp};
    for(int j=0;j<5;++j)for(int k=0;k<2;++k){vecs[j][k]=std::stod(values[5+2*j+k]);if(!std::isfinite(vecs[j][k]))throw std::runtime_error("Nonfinite saved stencil");}
    if(!std::isfinite(q.gamma)||q.gamma<0||std::abs(q.orientation)>1)throw std::runtime_error("Invalid algebra input");
    inputs.push_back(q);if(inputs.size()>256)throw std::runtime_error("256-row probe bound exceeded");
  }
  if(inputs.empty())throw std::runtime_error("No inputs");std::vector<Output> output(inputs.size());
#ifdef EXPECT_GPU
  Input* deviceIn=nullptr;Output* deviceOut=nullptr;
  check(cudaMalloc(&deviceIn,inputs.size()*sizeof(Input)));check(cudaMalloc(&deviceOut,output.size()*sizeof(Output)));
  check(cudaMemcpy(deviceIn,inputs.data(),inputs.size()*sizeof(Input),cudaMemcpyHostToDevice));
  evaluateGPU<<<(inputs.size()+127)/128,128>>>(deviceIn,deviceOut,inputs.size());check(cudaGetLastError());check(cudaDeviceSynchronize());
  check(cudaMemcpy(output.data(),deviceOut,output.size()*sizeof(Output),cudaMemcpyDeviceToHost));check(cudaFree(deviceIn));check(cudaFree(deviceOut));
  std::cout<<"GPU_ALGEBRA_KERNEL_EXECUTED rows="<<inputs.size()<<"; NOT an OpenLB flow simulation\n";
#else
  for(size_t j=0;j<inputs.size();++j)output[j]=evaluate(inputs[j]);std::cout<<"CPU_ALGEBRA_EXECUTED rows="<<inputs.size()<<'\n';
#endif
  std::ofstream saved(argv[2]);saved.exceptions(std::ios::badbit|std::ios::failbit);saved<<std::setprecision(17)<<"row,gamma_s_1,mu_Pa_s,omega,FD_gamma_s_1,FD_mu_Pa_s,FD_omega\n";
  for(size_t j=0;j<output.size();++j){const auto&q=output[j];
    for(double value:{q.gamma,q.mu,q.omega,q.fdGamma,q.fdMu,q.fdOmega})if(!std::isfinite(value))throw std::runtime_error("Nonfinite algebra output");
    saved<<j<<','<<q.gamma<<','<<q.mu<<','<<q.omega<<','<<q.fdGamma<<','<<q.fdMu<<','<<q.fdOmega<<'\n';
  }return 0;
}catch(const std::exception& e){std::cerr<<"ALGEBRA_PROBE_STOP: "<<e.what()<<'\n';return 2;}}
