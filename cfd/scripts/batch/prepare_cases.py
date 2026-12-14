"""Prepare authorized physical inputs and numerical policies; never execute CFD."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,BASE,ALLOWED,dump,read,sha,configure,law,wall_geometry
from wall_stress import stencil_setup_checks,rotated_test


def inlet(u,model):
    H=.003;Q=u*H;half=H/2;y=np.arange(101)*H/100
    if model=='newtonian':
        speed=6*u*(y/H)*(1-y/H);gradient=12*.0035*Q/H**3
    else:
        def gamma(gradient,r):
            if r==0:return 0.
            stress=gradient*r
            return brentq(lambda g:float(law(g))*g-stress,0,stress/.0035*(1+1e-12),xtol=1e-13,rtol=1e-13)
        def flux(gradient):return 2*quad(lambda r:r*gamma(gradient,r),0,half,epsabs=1e-15,epsrel=1e-11,limit=200)[0]
        gradient=brentq(lambda g:flux(g)-Q,1e-9,1e6,xtol=1e-10,rtol=1e-13)
        speed=np.array([quad(lambda r:gamma(gradient,r),abs(v-half),half,epsabs=1e-14,epsrel=1e-11,limit=200)[0] for v in y])
        np.testing.assert_allclose(flux(gradient),Q,rtol=1e-10,atol=1e-15)
    factor=Q/np.trapezoid(speed,y)
    if abs(factor-1)>=.001:raise ValueError('Required nodal flux normalization exceeds original .1% condition')
    speed*=factor;speed[[0,-1]]=0
    np.testing.assert_allclose(np.trapezoid(speed,y),Q,rtol=1e-13,atol=1e-17)
    return np.column_stack((y,speed)),{'source':'Independent 1D fully developed equal-flow profile; no OpenLB flow outputs used',
        'Umean_m_per_s':u,'q_m2_per_s':Q,'pressure_gradient_Pa_per_m':gradient,'nodal_flux_normalization':factor,
        'rheology_parameters':{'mu0_Pa_s':.16,'muinf_Pa_s':.0035,'lambda_s':8.2,'a':.64,'n':.2128}}


def main():
    root=ROOT/'config/batch';(root/'cases').mkdir(exist_ok=True);(root/'inlets').mkdir(exist_ok=True)
    policy={'scope':'Only cases 002 through 012; 11 sequential pairs; stop on first failure; no retries',
            'authorized_cases':list(ALLOWED),'models_in_order':['newtonian','carreau_yasuda'],
            'case_001':'Immutable accepted result; never executed or rewritten',
            'cases_013_through_060':'Not authorized; remain PLANNED',
            'authorization_note':'This batch authorization extends the original immutable study plan for cases 002--012 only; original trial authorization and plan are retained as historical provenance.',
            'base_dt_s':2e-6,'conservative_peak_velocity':'2*Umean/(1-S)',
            'design_Mach_limit':.03,'runtime_Mach_limit':.05,
            'timestep_rule':'Start at accepted 2e-6 s; halve until conservative_peak*dt/dx*sqrt(3)<=.03. This is an estimate, not a stability guarantee; actual fields checked every completed step.',
            'maximum_physical_time_s':15.,'wall_time_timeout':None,'startup_duration_s':.131072,
            'acceptance_tolerances':'Byte-identical to accepted trial; no tolerance relaxation',
            'resubmission':'Only matching verified accepted models/pairs are reused. Unstarted work may proceed. Existing failed/incomplete or mismatched work stops for review; no automatic retry or overwrite.'}
    dump(root/'authorization.json',policy)
    plan={p['case_id']:p for p in csv.DictReader((ROOT/'case_plan.csv').open())}
    profiles={}
    for u in (.01,.05,.1,.2):
        tag=format(u,'.2f').replace('.','p')
        for model in ('newtonian','carreau_yasuda'):
            path=root/'inlets'/f'flow_{tag}_{model}.dat'
            if u==.01:
                shutil.copy2(ROOT/f'config/inlet_{model}.dat',path);meta=read(ROOT/f'config/inlet_{model}.json')
            else:
                values,meta=inlet(u,model);np.savetxt(path,values,fmt='%.17g',header='y_m ux_m_per_s')
            dump(path.with_suffix('.json'),meta)
            profiles[u,model]={'path':str(path.relative_to(ROOT)),'sha256':sha(path)}
    contexts=[];pictures={};checks={}
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white'})
    for case_id in ALLOWED:
        feature=read(ROOT/'cases'/case_id/'config.json');row=plan[case_id]
        for key in ('S_height_reduction','full_stenosis_length_m','Umean_m_per_s','q_m2_per_s'):
            np.testing.assert_allclose(feature[key],float(row[key]),rtol=1e-14,atol=0)
        S=feature['S_height_reduction'];length=feature['full_stenosis_length_m'];u=feature['Umean_m_per_s'];q=u*.003
        peak=2*u/(1-S);scale=1
        while peak*(2e-6/scale)/3e-5*np.sqrt(3)>.03:scale*=2
        if scale not in (1,2) or scale!=(2 if u>.1 else 1):raise ValueError('Timestep policy differs from compiled variants')
        dt=2e-6/scale;cfg=json.loads(json.dumps(BASE))
        cfg.update(case_id=case_id,geometry_id=feature['geometry_id'],scope='Authorized sequential cases 002--012; provisional',
            authorized_cases=list(ALLOWED),Umean_m_per_s=u,target_q_m2_per_s=q,full_stenosis_length_m=length,
            dt_s=dt,dt_times_N_squared_s=dt*100**2,ramp_steps=round(.131072/dt),ramp_time_s=.131072,
            monitor_steps=round(.1/dt),maximum_steps=round(15/dt),timestep_scale=scale,
            solver_path=f'scripts/.build/batch/solver_{scale}_gpu',
            inlets={name:profiles[u,name] for name in ('newtonian','carreau_yasuda')})
        cfg['geometry']['height_reduction_fraction']=S;cfg['geometry']['half_length_over_H']=length/(2*.003)
        cfg['ramp_steps_by_N']={'100':cfg['ramp_steps']}
        cfg['geometry']['full_stenosis_length_m']=length
        cfg['geometry']['shape']='Symmetric raised cosine b=S*H/4*(1+cos(2*pi*(x-centre)/full_length)); min gap H*(1-S).'
        cfg['numerical_settings']={'dt_s':dt,'dx_m':3e-5,'reason':'Inherited accepted timestep' if scale==1 else 'Halved for higher flow to keep conservative estimated Mach below .03; runtime .05 limit unchanged',
            'conservative_peak_velocity_m_s':peak,'estimated_Mach':peak*dt/3e-5*np.sqrt(3),
            'tau_min':.5+3*.0035/1060*dt/(3e-5)**2,'CY_tau_max':.5+3*.16/1060*dt/(3e-5)**2,
            'Newtonian_tau':.5+3*.0035/1060*dt/(3e-5)**2,'lambda_lattice':8.2/dt,
            'nu_min_lattice':.0035/1060*dt/(3e-5)**2,'nu_max_lattice':.16/1060*dt/(3e-5)**2,
            'pressure_scale_Pa_per_rho_lattice':1060*(3e-5/dt)**2/3}
        if cfg['numerical_settings']['tau_min']<=.5:raise ValueError('Invalid complete-law relaxation interval')
        np.testing.assert_allclose([cfg['ramp_steps']*dt,cfg['monitor_steps']*dt,cfg['maximum_steps']*dt],[.131072,.1,15.],rtol=0,atol=1e-13)
        dump(root/'cases'/f'{case_id}.json',cfg)
        dump(ROOT/'cases'/case_id/'execution_config.json',cfg)
        configure(case_id)
        if feature['geometry_id'] not in checks:checks[feature['geometry_id']]={'stencils':stencil_setup_checks(),'rotated_max_abs_WSS_Pa':rotated_test()}
        figure=ROOT/'cases'/case_id/'geometry.png'
        if feature['geometry_id'] in pictures:shutil.copy2(pictures[feature['geometry_id']],figure)
        else:
            x=np.linspace(0,.06,2401);bottom=wall_geometry(x,'bottom')[0];top=wall_geometry(x,'top')[0]
            fig=plt.figure(figsize=(10,1.9));ax=fig.add_axes([.07,.48,.92,.27]);ax.fill_between(x*1000,bottom*1000,top*1000,color='#d9e5ef')
            ax.plot(x*1000,bottom*1000,'k-',lw=1.2);ax.plot(x*1000,top*1000,'k-',lw=1.2)
            ax.axvspan(12,15,color='#91c788',alpha=.28,label='Upstream WSS reference');ax.axvspan(27,42,color='#edc48a',alpha=.28,label='Downstream WSS comparison')
            ax.set(xlim=(0,60),ylim=(-.15,3.15),xlabel='x (mm)',ylabel='y (mm)',title=f"{feature['geometry_id']}: symmetric cosine — {S:.0%} height reduction, full length {length*1000:g} mm")
            ax.set_yticks([0,1.5,3]);ax.set_aspect('equal',adjustable='box');ax.grid(False,which='both');handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),ncol=2,frameon=False,fontsize=9)
            fig.savefig(figure,dpi=300,facecolor='white');plt.close(fig);pictures[feature['geometry_id']]=figure
        contexts.append({'case_id':case_id,'dt_s':dt,'ramp_steps':cfg['ramp_steps'],'estimated_Mach':cfg['numerical_settings']['estimated_Mach']})
    dump(root/'geometry_numerical_checks.json',{'cases':contexts,'geometry_checks':checks,'CFD_executed':False})
    print('Prepared 11 authorized cases, physical inlet profiles, geometry stencils and timestep conversions; no CFD executed.')


if __name__=='__main__':main()
