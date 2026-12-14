#pragma once
#include <array>
#include <cmath>
#include <vector>
#include <stdexcept>
#include "pilot_config.h"

namespace pilot {
inline double bump(double x,double reduction) {
  const double z=(x/physical::H-physical::CENTRE)/physical::HALFWIDTH;
  return std::abs(z)<1 ? reduction*physical::H/4*(1+std::cos(M_PI*z)) : 0.;
}
inline double slope(double x,double reduction) {
  const double z=(x/physical::H-physical::CENTRE)/physical::HALFWIDTH;
  return std::abs(z)<1 ? -reduction*M_PI/(4*physical::HALFWIDTH)*std::sin(M_PI*z) : 0.;
}
struct Shape : olb::IndicatorF2D<double> {
  double xmin,xmax,reduction;
  Shape(double lo,double hi,double s):xmin(lo),xmax(hi),reduction(s) {
    this->_myMin={lo,0.};this->_myMax={hi,physical::H};
  }
  double clearance(double x,double y) const {
    const double b=bump(x,reduction);return std::min(y-b,physical::H-b-y);
  }
  bool operator()(bool out[],const double p[]) override {
    out[0]=p[0]>=xmin-1e-13&&p[0]<=xmax+1e-13&&clearance(p[0],p[1])>1e-13;return true;
  }
  bool distance(double& value,const olb::Vector<double,2>& origin,const olb::Vector<double,2>& direction,int=-1) override {
    if(clearance(origin[0],origin[1])<0) return false;
    if(clearance(origin[0]+direction[0],origin[1]+direction[1])>1e-12)return false;
    double lo=0,hi=1;
    for(int i=0;i<60;++i){double t=.5*(lo+hi);if(clearance(origin[0]+t*direction[0],origin[1]+t*direction[1])>0)lo=t;else hi=t;}
    value=.5*(lo+hi)*std::hypot(direction[0],direction[1]);return true;
  }
};
struct Node {
  double rho=1,ux=0,uy=0,gamma=0,mu=0,omega=0,collisionGamma=0,collisionMu=0,collisionOmega=0;
  int material=0;
};
struct Wall {
  double x,y,slope,tx,ty,nx,ny,gamma,mu,signedTau,magnitude;
  int side,points;
};
inline double mu(double g,bool newtonian) {
  // Diagnostic/reconstruction equation only. Actual collision calls OpenLB.
  if(newtonian)return physical::MUN;
  return physical::MUINF+(physical::MU0-physical::MUINF)*std::pow(1+std::pow(physical::LAMBDA*g,physical::A),(physical::NEXP-1)/physical::A);
}
inline std::array<std::array<double,2>,5> solve(double a[5][5],double rhs[5][2]) {
  for(int k=0;k<5;++k) {
    int best=k;for(int i=k+1;i<5;++i)if(std::abs(a[i][k])>std::abs(a[best][k]))best=i;
    if(std::abs(a[best][k])<1e-12)throw std::runtime_error("Rank-deficient wall reconstruction");
    for(int j=0;j<5;++j)std::swap(a[k][j],a[best][j]);
    for(int j=0;j<2;++j)std::swap(rhs[k][j],rhs[best][j]);
    double pivot=a[k][k];for(int j=k;j<5;++j)a[k][j]/=pivot;
    for(int j=0;j<2;++j)rhs[k][j]/=pivot;
    for(int i=0;i<5;++i)if(i!=k){const double v=a[i][k];for(int j=k;j<5;++j)a[i][j]-=v*a[k][j];for(int j=0;j<2;++j)rhs[i][j]-=v*rhs[k][j];}
  }
  std::array<std::array<double,2>,5> c{};
  for(int i=0;i<5;++i)for(int j=0;j<2;++j)c[i][j]=rhs[i][j];return c;
}
inline std::vector<Wall> wallStress(const std::vector<Node>& field,int nx,int ny,double xmin,double dx,double reduction,bool newtonian) {
  std::vector<Wall> out;
  for(int side=0;side<2;++side)for(int sample=0;sample<=physical::WALL_INTERVALS;++sample) {
    const double x=physical::H*(physical::WALL_START+(physical::WALL_END-physical::WALL_START)*sample/physical::WALL_INTERVALS);
    const double b=bump(x,reduction),s=side?-slope(x,reduction):slope(x,reduction),y=side?physical::H-b:b;
    const double v=std::sqrt(1+s*s),tx=1/v,ty=s/v,nxw=side?-s/v:s/v,nyw=side?1/v:-1/v;
    double a[5][5]{},rhs[5][2]{};int count=0;
    int ix0=std::llround((x-xmin)/dx),iy0=std::llround(y/dx);
    for(int ix=std::max(0,ix0-4);ix<=std::min(nx-1,ix0+4);++ix)for(int iy=std::max(0,iy0-4);iy<=std::min(ny-1,iy0+4);++iy) {
      auto q=field[ix*ny+iy];if(q.material!=1&&q.material!=3&&q.material!=4)continue;
      const double xp=xmin+ix*dx-x,yp=iy*dx-y;
      const double xi=(xp*tx+yp*ty)/dx,eta=(xp*nxw+yp*nyw)/dx,r2=xi*xi+eta*eta;
      if(r2>3.5*3.5+1e-12)continue;
      double basis[5]={xi,eta,xi*xi,xi*eta,eta*eta};const double weight=1/(1+r2);
      for(int i=0;i<5;++i){for(int j=0;j<5;++j)a[i][j]+=weight*basis[i]*basis[j];rhs[i][0]+=weight*basis[i]*q.ux;rhs[i][1]+=weight*basis[i]*q.uy;}++count;
    }
    if(count<8)throw std::runtime_error("Insufficient fluid points at physical wall");
    auto c=solve(a,rhs);
    const double uxx=(c[0][0]*tx+c[1][0]*nxw)/dx,uxy=(c[0][0]*ty+c[1][0]*nyw)/dx;
    const double uyx=(c[0][1]*tx+c[1][1]*nxw)/dx,uyy=(c[0][1]*ty+c[1][1]*nyw)/dx;
    const double g=std::sqrt(2*uxx*uxx+2*uyy*uyy+(uxy+uyx)*(uxy+uyx)),m=mu(g,newtonian);
    const double signedTau=tx*(2*m*uxx*nxw+m*(uxy+uyx)*nyw)+ty*(m*(uxy+uyx)*nxw+2*m*uyy*nyw);
    if(!std::isfinite(signedTau))throw std::runtime_error("Nonfinite reconstructed WSS");
    out.push_back({x,y,s,tx,ty,nxw,nyw,g,m,signedTau,std::abs(signedTau),side,count});
  }
  return out;
}
}
