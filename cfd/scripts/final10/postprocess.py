"""Accept saved final states only after independent numeric, boundary and WSS checks."""
import gzip
import hashlib
from pathlib import Path
import shutil
import re
import numpy as np
from common import ROOT,CONFIG,H,RHO,read,read_csv,dump,sha,law,wall_geometry,arc_average,LIMITS
from wall_stress import reconstruct


def compress_final(folder):
    folder=Path(folder);source=folder/'final_field.csv';target=folder/'final_field.csv.gz'
    if target.exists():raise FileExistsError('Existing final field will not be overwritten')
    expected=sha(source)
    with source.open('rb') as inp,gzip.open(target,'wb',compresslevel=6) as out:shutil.copyfileobj(inp,out)
    digest=hashlib.sha256()
    with gzip.open(target,'rb') as inp:
        for chunk in iter(lambda:inp.read(2**20),b''):digest.update(chunk)
    if digest.hexdigest()!=expected:raise ValueError('Final-field compression did not preserve original bytes')
    source.unlink()
    return {'uncompressed_sha256':expected,'compressed_sha256':sha(target),'lossless_verified':True}


def analyse(folder,model,signature,storage,native=None,write=True):
    Q=CONFIG['target_q_m2_per_s'];dt=CONFIG['dt_s'];ramp=CONFIG['ramp_steps'];monitor=CONFIG['monitor_steps']
    folder=Path(folder);native=read(folder/'metrics.json') if native is None else native;config=read(folder/'config.json')
    log=(folder/'logs/execution.log').read_text();alloc=re.findall(r'GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)',log)
    if config['backend']!='GPU_CUDA' or 'NON_VMM_BRANCHING_COMPILED' not in log or not alloc or not all(0<int(x)<=2048*1024**2 for x in alloc):raise ValueError('Actual GPU execution/non-VMM block allocation not confirmed')
    expected={'N':100,'nx':2001,'ny':101,'dx_m':3e-5,'dt_s':dt,'xmin_m':0.,'xmax_m':.06,'H_m':.003,'rho_kg_m3':1060.,
              'reduction_fraction':CONFIG['geometry']['height_reduction_fraction'],'target_q_m2_per_s':Q,'outlet_gauge_pressure_Pa':0.,
              'mu0_Pa_s':.0035 if model=='Newtonian' else .16,'muinf_Pa_s':.0035,
              'lambda_s':8.2,'a':.64,'n':.2128,'lambda_lattice':8.2/dt,'ramp_steps':ramp,'ramp_time_s':.131072,
              'maximum_steps':round(15/dt),'max_time_s':15.,'monitor_interval_s':.1,'required_consecutive_checks':5,'full_stenosis_length_m':CONFIG['full_stenosis_length_m'],'centre_x_m':.024,'Umean_m_per_s':CONFIG['Umean_m_per_s']}
    if config.get('case_id')!=CONFIG['case_id']:raise ValueError('Actual solver case ID mismatch')
    for key,value in expected.items():np.testing.assert_allclose(config[key],value,rtol=1e-14,atol=1e-16,err_msg=key)
    if config['model']!=model or config['double_precision'] is not True or config['body_force'] is not False or config['extended'] is not False:raise ValueError('Model/precision/force/domain changed')
    if config['source_version']!=CONFIG['openlb_version'] or config['callback_variant']!='ported_typed_callbacks':raise ValueError('OpenLB/boundary version changed')
    if config['initial_max_velocity_m_per_s']>1e-12 or config['host_wall_fraction_error']>1e-9 or config['device_wall_fraction_error']>1e-9:raise ValueError('Initialization/curved-wall audit failed')
    for key,mu in (('tau_min',.0035),('tau_max',.0035 if model=='Newtonian' else .16)):
        np.testing.assert_allclose(config[key],.5+3*mu/RHO*dt/(3e-5)**2,rtol=1e-14,atol=1e-16)
    history=read_csv(folder/'convergence.csv')
    if len(history)==0 or not np.isfinite(history.to_numpy()).all():raise ValueError('Invalid convergence history')
    np.testing.assert_array_equal(history.step,np.arange(1,len(history)+1)*monitor)
    np.testing.assert_allclose(history.time_s,history.step*dt,rtol=0,atol=1e-13)
    count=0
    for i,row in enumerate(history.itertuples(index=False)):
        eligible=i>0 and history.step.iloc[i-1]>=ramp
        count=count+1 if eligible and all(getattr(row,k)<limit for k,limit in LIMITS.items()) else 0
        if row.consecutive_checks!=count:raise ValueError('Convergence counter mismatch')
    if native['steps']!=int(history.step.iloc[-1]) or native['completed_states_checked']!=native['steps']+1 or native['consecutive_checks']!=count:raise ValueError('Completed state/convergence metadata mismatch')
    np.testing.assert_allclose(native['physical_time_s'],native['steps']*dt,rtol=0,atol=1e-13)
    for key in LIMITS:np.testing.assert_allclose(native[key],history[key].iloc[-1],rtol=1e-13,atol=1e-15)
    if native['converged']!=(count>=5):raise ValueError('Incorrect convergence declaration')
    raw=read_csv(folder/'final_field.csv.gz').sort_values(['x_m','y_m'])
    if len(raw)!=2001*101 or raw.duplicated(['x_m','y_m']).any() or not np.isfinite(raw.to_numpy()).all():raise ValueError('Incomplete/nonfinite/duplicate final field')
    xs=np.sort(raw.x_m.unique());ys=np.sort(raw.y_m.unique());np.testing.assert_allclose(xs,np.arange(2001)*3e-5,rtol=0,atol=1e-14);np.testing.assert_allclose(ys,np.arange(101)*3e-5,rtol=0,atol=1e-14)
    mat=raw.material.to_numpy().reshape(2001,101)
    matrices={name:raw[name].to_numpy().reshape(2001,101) for name in raw if name not in ('x_m','y_m')}
    active=raw.material.isin([1,3,4]);fluid=raw.loc[active]
    omega=fluid.omega_after_boundary.to_numpy()
    if np.any((omega<=0)|(omega>=2)):raise ValueError('Relaxation range failed')
    np.testing.assert_allclose(fluid.viscosity_after_boundary_Pa_s,(1/omega-.5)/3*RHO*(3e-5)**2/dt,rtol=1e-13,atol=1e-15)
    same=float(np.max(abs(fluid.viscosity_last_collision_Pa_s-law(fluid.shear_rate_last_collision_per_s,model))))
    current=float(np.max(abs(fluid.viscosity_after_boundary_Pa_s-law(fluid.shear_rate_poststream_per_s,model)))/(.0035 if model=='Newtonian' else .16))
    np.testing.assert_allclose(current,native['poststream_law_residual_over_mu0'],rtol=1e-10,atol=1e-12)
    rho=fluid.density_kg_per_m3.to_numpy()/RHO
    if np.any(rho<=0) or fluid.viscosity_after_boundary_Pa_s.min()<.0035-1e-12 or fluid.viscosity_after_boundary_Pa_s.max()>(.0035 if model=='Newtonian' else .16)+1e-12:raise ValueError('Density/viscosity law range failed')
    mach=float(np.hypot(fluid.ux_m_per_s,fluid.uy_m_per_s).max()*dt/3e-5*np.sqrt(3))
    density_span=float(np.ptp(rho))
    np.testing.assert_allclose(density_span,history.relative_density_range.iloc[-1],rtol=1e-10,atol=1e-14)
    walls=read_csv(folder/'wall_wss.csv')
    if len(walls)!=1522 or walls.duplicated(['wall','x_m']).any() or not np.isfinite(walls.select_dtypes(include='number').to_numpy()).all():raise ValueError('Incomplete wall data')
    independent_error=0.
    for w in walls.itertuples(index=False):
        y,s,t,n=wall_geometry(w.x_m,w.wall,CONFIG['geometry']['height_reduction_fraction'])
        np.testing.assert_allclose([w.y_m,w.wall_slope,w.tangent_x,w.tangent_y,w.normal_x,w.normal_y],[y,s,*t,*n],rtol=1e-12,atol=1e-12)
        i,j=int(round(w.x_m/3e-5)),int(round(w.y_m/3e-5))
        xx,yy=np.meshgrid(np.arange(max(0,i-4),min(2001,i+5)),np.arange(max(0,j-4),min(101,j+5)),indexing='ij')
        use=np.isin(mat[xx,yy],[1,3,4]);points=np.column_stack((xs[xx[use]],ys[yy[use]]));velocities=np.column_stack((matrices['ux_m_per_s'][xx[use],yy[use]],matrices['uy_m_per_s'][xx[use],yy[use]]))
        signed,magnitude,gamma,mu,_,count_fit=reconstruct(points,velocities,np.array([w.x_m,w.y_m]),t,n,3e-5,model)
        np.testing.assert_allclose([signed,magnitude,gamma,mu],[w.signed_WSS_Pa,w.WSS_magnitude_Pa,w.reconstructed_wall_shear_rate_per_s,w.reconstructed_wall_viscosity_Pa_s],rtol=2e-7,atol=2e-9)
        independent_error=max(independent_error,abs(signed-w.signed_WSS_Pa))
    pressure={}
    for station in (4,5,14):
        p=matrices['gauge_pressure_Pa'][station*100]
        pressure[str(station)]=float((p[1:-1].sum()+.5*(2*p[1]-p[2])+.5*(2*p[-2]-p[-3]))/100)
    dp=pressure['5']-pressure['14'];np.testing.assert_allclose(dp,history.pressure_drop_Pa.iloc[-1],rtol=1e-12,atol=1e-11)
    flux={}
    for name,ix in (('inlet',0),('outlet',2000)):
        if not np.isin(mat[ix,1:-1],[1,3,4]).all():raise ValueError('Missing endpoint fluid cells')
        u=matrices['ux_m_per_s'][ix].copy();density=matrices['density_kg_per_m3'][ix]
        u[[0,-1]]=0.;flux[name]={'q_m2_per_s':float(np.trapezoid(u,ys)),'mass_kg_per_m_s':float(np.trapezoid(u*density,ys))}
    a,b=[flux[name]['mass_kg_per_m_s'] for name in ('inlet','outlet')]
    imbalance=abs(a-b)/(.5*(abs(a)+abs(b)));qerror=abs(flux['inlet']['q_m2_per_s']-Q)/Q
    u4,u5=matrices['ux_m_per_s'][400],matrices['ux_m_per_s'][500]
    development=float(np.linalg.norm(u4-u5)/np.linalg.norm(u5))
    declared=np.loadtxt(ROOT/CONFIG['inlets']['newtonian' if model=='Newtonian' else 'carreau_yasuda']['path'])[:,1]
    np.testing.assert_allclose(matrices['ux_m_per_s'][0,1:-1],declared[1:-1],rtol=0,atol=1e-10)
    np.testing.assert_allclose(matrices['uy_m_per_s'][0,1:-1],0.,rtol=0,atol=1e-10)
    np.testing.assert_allclose(matrices['density_kg_per_m3'][2000,1:-1],RHO,rtol=0,atol=RHO*1e-12)
    checks={'five_consecutive_temporal_checks':bool(native['converged'] and native['consecutive_checks']>=5),
            'positive_pressure_drop':dp>0,'mass_imbalance':imbalance<.001,'inlet_flow':qerror<.001,
            'inlet_development':development<.01,'same_collision_law':same<1e-10,'poststream_law':current<1e-6,
            'Mach':mach<.05 and native['maximum_monitored_Mach']<.05,
            'density':density_span<.01 and native['maximum_density_span']<.01}
    result={'status':'PASS_MODEL' if all(checks.values()) else 'FAIL_MODEL_ACCEPTANCE','passed':all(checks.values()),'model':model,
            'provenance_signature':signature,'native_solver':native,'checks':checks,'physical_time_s':native['physical_time_s'],
            'completed_steps':native['steps'],'pressure_sections_Pa':pressure,'pressure_drop_Pa':dp,'flux':flux,
            'mass_imbalance':imbalance,'inlet_q_relative_error':qerror,'inlet_development_relative_L2_change':development,
            'downstream_mean_WSS_Pa':arc_average(walls,'WSS_magnitude_Pa',[9,14]),
            'same_collision_law_max_abs_Pa_s':same,'poststream_law_residual_over_mu0':current,
            'final_max_Mach':mach,'final_density_span':density_span,'independent_wall_reconstruction_max_abs_Pa':independent_error,
            'actual_GPU_execution_confirmed':True,'GPU_allocation_bytes':[int(x) for x in alloc],
            'storage':storage,'output_sha256':{name:sha(folder/name) for name in ('final_field.csv.gz','wall_wss.csv','convergence.csv','config.json')},
            'grid_domain_independence':'PENDING; provisional trial only'}
    if write:dump(folder/'metrics.json',result)
    return result
