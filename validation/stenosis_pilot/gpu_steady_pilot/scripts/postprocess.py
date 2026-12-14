"""Recompute saved metrics and wall reconstruction from full numerical fields."""
import argparse,json
import numpy as np
import pandas as pd
from common import ROOT,CONFIG,H,Q,RHO,read_csv,dump,table,sha,law,arc_average,wall_geometry,wall_x
from reference import reference,profile
from wall_stress import reconstruct


def analyse(directory,model,control=False):
    directory=directory.resolve(); config=json.loads((directory/'run_configuration.json').read_text())
    status=json.loads((directory/'run_status.json').read_text())
    raw=read_csv(directory/'raw_field.csv').sort_values(['x_m','y_m'])
    nx,ny=int(config['nx']),int(config['ny']);dx=config['dx_m']
    assert len(raw)==nx*ny and not raw.duplicated(['x_m','y_m']).any()
    assert np.isfinite(raw.select_dtypes('number')).all().all()
    xs,ys=np.sort(raw.x_m.unique()),np.sort(raw.y_m.unique())
    assert len(xs)==nx and len(ys)==ny
    mat=raw.material.to_numpy().reshape(nx,ny)
    matrices={c:raw[c].to_numpy().reshape(nx,ny) for c in raw if c not in ('x_m','y_m')}
    mu_scale=CONFIG['newtonian_mu_Pa_s'] if model=='Newtonian' else CONFIG['mu0_Pa_s']
    fluid=raw.material.isin([1,3,4])
    same=np.max(abs(raw.loc[fluid,'viscosity_last_collision_Pa_s']-law(raw.loc[fluid,'shear_rate_last_collision_per_s'],model)))
    current=np.max(abs(raw.loc[fluid,'viscosity_after_boundary_Pa_s']-law(raw.loc[fluid,'shear_rate_poststream_per_s'],model)))/mu_scale
    assert same<1e-10
    omega=raw.loc[fluid,'omega_after_boundary']
    np.testing.assert_allclose(raw.loc[fluid,'viscosity_after_boundary_Pa_s'],(1/omega-.5)/3*RHO*dx**2/config['dt_s'],rtol=1e-13,atol=1e-15)
    walls=read_csv(directory/'wall_data.csv')
    independent=[]
    for w in walls.itertuples(index=False):
        y,s,t,n=wall_geometry(w.x_m,w.wall,config['reduction'])
        np.testing.assert_allclose([w.y_m,w.wall_slope,w.tangent_x,w.tangent_y,w.normal_x,w.normal_y],[y,s,*t,*n],atol=1e-12,rtol=1e-12)
        i=int(round((w.x_m-xs[0])/dx));j=int(round(w.y_m/dx))
        xi=np.arange(max(0,i-4),min(nx,i+5));yi=np.arange(max(0,j-4),min(ny,j+5))
        xx,yy=np.meshgrid(xi,yi,indexing='ij'); use=np.isin(mat[xx,yy],[1,3,4])
        points=np.column_stack((xs[xx[use]],ys[yy[use]]))
        velocities=np.column_stack((matrices['ux_m_per_s'][xx[use],yy[use]],matrices['uy_m_per_s'][xx[use],yy[use]]))
        signed,magnitude,gamma,mu,_,count=reconstruct(points,velocities,np.array([w.x_m,w.y_m]),t,n,dx,model)
        np.testing.assert_allclose([signed,magnitude,gamma,mu],[w.signed_WSS_Pa,w.WSS_magnitude_Pa,w.reconstructed_wall_shear_rate_per_s,w.reconstructed_wall_viscosity_Pa_s],rtol=2e-7,atol=2e-9)
        independent.append(signed)
    walls['independent_reconstruction_signed_WSS_Pa']=independent
    walls['reconstruction_absolute_difference_Pa']=abs(walls.signed_WSS_Pa-walls.independent_reconstruction_signed_WSS_Pa)
    ref=reference(model,True)
    if control:
        walls['reference_WSS_magnitude_Pa']=ref['wall_WSS_Pa']
        walls['absolute_difference_Pa']=abs(walls.WSS_magnitude_Pa-ref['wall_WSS_Pa'])
        walls['relative_error']=walls.absolute_difference_Pa/ref['wall_WSS_Pa']
    table(directory/'wall_comparison',walls)
    mass=read_csv(directory/'mass_flow.csv')
    for section,xindex in [('inlet',0),('outlet',nx-1)]:
        u=matrices['ux_m_per_s'][xindex].copy();rho=matrices['density_kg_per_m3'][xindex]
        np.testing.assert_allclose(mass.loc[mass.section==section,'volume_flow_m2_per_s'].item(),np.trapezoid(u,ys),rtol=1e-12,atol=1e-16)
        np.testing.assert_allclose(mass.loc[mass.section==section,'mass_flow_kg_per_m_s'].item(),np.trapezoid(u*rho,ys),rtol=1e-12,atol=1e-14)
    inlet,outlet=[mass.loc[mass.section==name].iloc[0] for name in ('inlet','outlet')]
    imbalance=abs(inlet.mass_flow_kg_per_m_s-outlet.mass_flow_kg_per_m_s)/(.5*(abs(inlet.mass_flow_kg_per_m_s)+abs(outlet.mass_flow_kg_per_m_s)))
    qerror=abs(inlet.volume_flow_m2_per_s-Q)/Q
    flux_comparison=mass.copy()
    flux_comparison['target_inlet_volume_flow_m2_per_s']=Q
    flux_comparison['volume_flow_difference_from_inlet_target_m2_per_s']=flux_comparison.volume_flow_m2_per_s-Q
    flux_comparison['inlet_outlet_mass_imbalance_fraction']=float(imbalance)
    table(directory/'mass_flux_comparison',flux_comparison)
    pressure=read_csv(directory/'pressure_data.csv')
    for row in pressure.itertuples(index=False):
        i=int(round((row.x_m-xs[0])/dx));p=matrices['gauge_pressure_Pa'][i]
        # Reproduce the physical-wall endpoint extrapolation used in C++:
        p0=2*p[1]-p[2];pH=2*p[-2]-p[-3]
        mean=(np.sum(p[1:-1])+.5*(p0+pH))*dx/H
        np.testing.assert_allclose(mean,row.mean_gauge_pressure_Pa,rtol=1e-12,atol=1e-10)
    p5=pressure.loc[np.isclose(pressure.x_m,5*H),'mean_gauge_pressure_Pa'].item()
    p14=pressure.loc[np.isclose(pressure.x_m,14*H),'mean_gauge_pressure_Pa'].item()
    dp=float(p5-p14)
    if control:
        pressure['reference_gauge_pressure_Pa']=(config['xmax_m']-pressure.x_m)*ref['pressure_gradient_Pa_per_m']
        pressure['absolute_difference_Pa']=abs(pressure.mean_gauge_pressure_Pa-pressure.reference_gauge_pressure_Pa)
    table(directory/'pressure_comparison',pressure)
    profiles=[];numerical={}
    for station in (4,5):
        i=int(round((station*H-xs[0])/dx));u=matrices['ux_m_per_s'][i];numerical[station]=u
        expected=profile(model,ref['pressure_gradient_Pa_per_m'],ys,True)
        for y,actual,truth in zip(ys,u,expected):
            profiles.append({'section':f'x/H={station}','x_m':station*H,'y_m':y,'numerical_velocity_m_per_s':actual,'independent_developed_reference_velocity_m_per_s':truth,'absolute_difference_m_per_s':abs(actual-truth),'difference_over_reference_Umax':abs(actual-truth)/ref['Umax_m_per_s']})
    table(directory/'upstream_profile_comparison',pd.DataFrame(profiles))
    development=float(np.linalg.norm(numerical[4]-numerical[5])/np.linalg.norm(numerical[5]))
    q5=float(np.trapezoid(numerical[5],ys))
    results={'model':model,'N':int(config['N']),'control':bool(control),'converged':bool(status['converged']),
             'pressure_drop_Pa':dp,'inlet_q_m2_per_s':float(inlet.volume_flow_m2_per_s),'outlet_q_m2_per_s':float(outlet.volume_flow_m2_per_s),
             'mass_imbalance':float(imbalance),'inlet_q_relative_error':float(qerror),'upstream_development_relative_L2_change':development,
             'inlet_mass_flux_kg_per_m_s':float(inlet.mass_flow_kg_per_m_s),'outlet_mass_flux_kg_per_m_s':float(outlet.mass_flow_kg_per_m_s),
             'same_phase_law_max_abs_Pa_s':float(same),'poststream_law_residual_over_mu0':float(current),
             'downstream_mean_WSS_Pa':arc_average(walls,'WSS_magnitude_Pa',CONFIG['downstream_comparison_region_over_H']),
             'maximum_monitored_Mach':status['maximum_monitored_Mach'],'physical_time_s':status['physical_time_s'],
             'raw_files_sha256':{name:sha(directory/name) for name in ('raw_field.csv','wall_data.csv','pressure_data.csv','mass_flow.csv','convergence_history.csv','run_configuration.json','run_status.json')}}
    results.update(density_min_kg_per_m3=float(raw.loc[fluid,'density_kg_per_m3'].min()),
                   density_max_kg_per_m3=float(raw.loc[fluid,'density_kg_per_m3'].max()),
                   viscosity_min_Pa_s=float(raw.loc[fluid,'viscosity_after_boundary_Pa_s'].min()),
                   viscosity_max_Pa_s=float(raw.loc[fluid,'viscosity_after_boundary_Pa_s'].max()),
                   relaxation_time_min=float((1/omega).min()),relaxation_time_max=float((1/omega).max()))
    checks={'steady_all_fields':bool(status['converged']),'positive_pressure_drop':dp>0,'mass_imbalance':imbalance<CONFIG['acceptance']['mass_imbalance'],
            'inlet_flow':qerror<CONFIG['acceptance']['inlet_q_relative_error'],
            'inlet_development':development<CONFIG['acceptance']['inlet_development_profile_relative_L2_change'],
            'same_phase_law':same<1e-10,'poststream_law':current<CONFIG['poststream_law_residual_over_mu0_tolerance']}
    if control:
        truth=profile(model,ref['pressure_gradient_Pa_per_m'],ys,True)
        verror=float(np.linalg.norm(numerical[5]-truth)/np.linalg.norm(truth))
        gradient=dp/(9*H);gerror=abs(gradient-ref['pressure_gradient_Pa_per_m'])/ref['pressure_gradient_Pa_per_m']
        werror=float(walls.relative_error.max())
        results.update(control_velocity_relative_L2_error=verror,control_pressure_gradient_relative_error=float(gerror),control_maximum_wall_WSS_relative_error=werror,control_mean_velocity_m_per_s=q5/H)
        checks.update(control_velocity=verror<CONFIG['acceptance']['control_velocity_relative_L2'],control_pressure_gradient=gerror<CONFIG['acceptance']['control_pressure_gradient_relative_error'],control_WSS=werror<CONFIG['acceptance']['control_wall_WSS_relative_error'])
    checks={key:bool(value) for key,value in checks.items()}
    results['checks']=checks;results['passed']=all(checks.values())
    dump(directory/'metrics.json',results)
    rows=[{'quantity':key,'numerical_value':value} for key,value in results.items() if isinstance(value,(int,float)) and not isinstance(value,bool)]
    table(directory/'recomputable_metrics',pd.DataFrame(rows))
    print(f"{directory.name}: {'PASS' if results['passed'] else 'FAIL / INCOMPLETE'}; "+json.dumps(checks))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('model',choices=['Newtonian','CY']);p.add_argument('--control',action='store_true');a=p.parse_args()
    m=analyse(__import__('pathlib').Path(a.directory),a.model,a.control)
    raise SystemExit(0 if m['passed'] else 2)
