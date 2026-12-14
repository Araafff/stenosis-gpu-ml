"""Physical-wall quadratic velocity reconstruction and tensor projection."""
import numpy as np
from common import H,CONFIG,law,wall_geometry,wall_x


def project(gradient,normal,tangent,mu):
    D=.5*(gradient+gradient.T)
    traction=2*mu*D@normal
    tau=(np.eye(2)-np.outer(normal,normal))@traction
    return float(tangent@tau),float(np.linalg.norm(tau)),float(np.sqrt(2*np.sum(D*D)))


def reconstruct(points,velocities,origin,tangent,normal,dx,model):
    local=(points-origin)@np.column_stack((tangent,normal))/dx
    radius=np.linalg.norm(local,axis=1); use=radius<=3.5+1e-12
    s,r=local[use].T; weight=1/np.sqrt(1+s*s+r*r)
    A=np.column_stack((s,r,s*s,s*r,r*r))*weight[:,None]
    if len(A)<8 or np.linalg.matrix_rank(A)!=5:
        raise ValueError('Wall stencil does not support a full quadratic reconstruction')
    coef=np.linalg.lstsq(A,velocities[use]*weight[:,None],rcond=None)[0]
    gradient=coef[:2].T@np.column_stack((tangent,normal)).T/dx
    gamma=float(np.sqrt(2*np.sum((.5*(gradient+gradient.T))**2)))
    mu=float(law(gamma,model))
    signed,magnitude,_=project(gradient,normal,tangent,mu)
    return signed,magnitude,gamma,mu,gradient,len(A)


def rotated_test():
    # Fit the actual analytic velocities, so this checks both reconstruction
    # and the coordinate transform, rather than only a supplied tensor.
    maximum=0.
    for theta in (0.,.17,.55,1.1,1.9):
        t=np.array([np.cos(theta),np.sin(theta)]); inward=np.array([-t[1],t[0]])
        for side in (0,1):
            n=-inward if side==0 else inward
            origin=np.zeros(2); dx=H/100
            ss,rr=np.meshgrid(np.arange(-3,4)*dx,np.arange(1,4)*dx)
            points=ss.ravel()[:,None]*t+rr.ravel()[:,None]*(-n)
            distance=rr.ravel()
            speed=6*CONFIG['Umean_m_per_s']*(distance/H)*(1-distance/H)
            velocities=speed[:,None]*t
            signed,magnitude,_,_,_,_=reconstruct(points,velocities,origin,t,n,dx,'Newtonian')
            exact=6*CONFIG['newtonian_mu_Pa_s']*CONFIG['Umean_m_per_s']/H
            maximum=max(maximum,abs(signed+exact),abs(magnitude-exact))
    assert maximum<1e-12
    return maximum


def stencil_setup_checks():
    """Check every curved-wall fit stencil geometrically; no velocity output."""
    results=[]
    for N in CONFIG['resolutions']:
        dx=H/N; minimum=1000; worst=0.
        for wall in ('bottom','top'):
            for x in wall_x():
                y,_,t,n=wall_geometry(x,wall,CONFIG['geometry']['height_reduction_fraction'])
                ix=int(round(x/dx));iy=int(round(float(y)/dx))
                xx,yy=np.meshgrid(np.arange(ix-4,ix+5)*dx,np.arange(max(0,iy-4),min(N,iy+4)+1)*dx)
                bottom=wall_geometry(xx,'bottom',CONFIG['geometry']['height_reduction_fraction'])[0]
                top=H-bottom
                inside=(yy-bottom>1e-13)&(top-yy>1e-13)
                points=np.column_stack((xx[inside],yy[inside]))
                local=(points-np.array([x,y]))@np.column_stack((t,n))/dx
                r2=np.sum(local*local,axis=1); local=local[r2<=12.25+1e-12]
                s,r=local.T;A=np.column_stack((s,r,s*s,s*r,r*r))/np.sqrt(1+s*s+r*r)[:,None]
                if len(A)<8 or np.linalg.matrix_rank(A)!=5:raise ValueError(f'Invalid wall stencil: N={N} {wall} x={x}')
                condition=float(np.linalg.cond(A));minimum=min(minimum,len(A));worst=max(worst,condition)
                assert condition<1e5
        results.append({'N':N,'wall_samples_checked':2*len(wall_x()),'minimum_fluid_points':minimum,'maximum_design_matrix_condition_number':worst,'status':'PASS'})
    return results


if __name__=='__main__':print(f'Rotated analytical Poiseuille WSS check PASS; max absolute error {rotated_test():.6e} Pa')
