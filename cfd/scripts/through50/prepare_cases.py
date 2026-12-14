"""Prepare only cases 021--050; no simulations or changes to accepted inputs."""
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,BASE,ALLOWED,PRESERVED,EXCLUDED,read,dump,sha,configure,wall_geometry
from checks import check_case


def write_new_or_identical(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError('Existing configuration differs; refusing overwrite: '+str(path))
    else:dump(path,value)


def main():
    if set(ALLOWED)&set(PRESERVED) or bool(set(ALLOWED)&set(EXCLUDED)):raise ValueError('Scope overlaps preserved/excluded cases')
    plan=list(csv.DictReader((ROOT/'case_plan.csv').open(newline='')))
    by_id={p['case_id']:p for p in plan}
    if len(by_id)!=len(plan):raise ValueError('Duplicate planned IDs')
    auth={'scope':'ONLY case_021 through case_050; 30 sequential Newtonian/CY pairs; verified adjacent-only time-limit nonconvergence becomes pending review; every other failure stops; no retries or extra simulations',
          'authorized_cases':list(ALLOWED),'preserved_accepted_cases':list(PRESERVED),'excluded_pending_cases':list(EXCLUDED),
          'models_in_order':['newtonian','carreau_yasuda'],'physical_startup_duration_s':.131072,'maximum_physical_time_s':15.,'wall_time_timeout_s':None,
          'timestep_rule':'Existing production rule: start at 2e-6 s and repeatedly halve until (2*Umean/(1-S))*dt/dx*sqrt(3)<=0.03, using the actual case narrowing. Full viscosity range conversions recomputed. Runtime Mach<0.05 and all original checks unchanged.',
          'compiled_scales':[1,2,4],'reused_prepared_cases':[f'case_{i:03d}' for i in range(21,41)],'newly_prepared_cases':[f'case_{i:03d}' for i in range(41,51)],'unchanged_acceptance':'All criteria inherited from config/simulation.json, including both viscosity-change thresholds 1e-7 and five consecutive checks.',
          'resubmission':'Revalidate matching accepted results or explicit pending-review results; never rerun or promote pending. Failed/incomplete/nonmatching results stop. No retries.',
          'outcome_policy':{'ACCEPTED':'Both models pass original convergence and all model/pair checks; append accepted row once.',
                            'PENDING_REVIEW':'Exit 2 with exact native maximum-physical-time status, complete finite verified outputs, all physical/model checks except convergence pass; final five eligible checks fail only adjacent-step viscosity. Preserve native status and index separately. Mandatory physical pair evidence checks still apply.',
                            'STOP_BATCH':'Any crash, unexpected exit, invalid/nonfinite output, missing evidence, other convergence failure, law/conservation/Mach/density or pair-check failure, or unexpected error.'}}
    write_new_or_identical(ROOT/'config/through50/authorization.json',auth)
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white'})
    pictures={}
    for cid in ALLOWED:
        case=ROOT/'cases'/cid;f=read(case/'config.json');row=by_id[cid]
        if f['geometry_id']!=row['geometry_id']:raise ValueError('Geometry group mismatch')
        for k in ('S_height_reduction','full_stenosis_length_m','Umean_m_per_s','q_m2_per_s','H_m','domain_length_m','centre_x_m'):
            np.testing.assert_allclose(f[k],float(row[k]),rtol=1e-14,atol=0,err_msg=cid+' '+k)
        if int(cid[-3:])<=40:
            source='next20' if int(cid[-3:])<=32 else 'through40'
            old=read(ROOT/f'config/{source}/cases/{cid}.json')
            write_new_or_identical(ROOT/f'config/through50/cases/{cid}.json',old)
            check_case(cid)
            figure=case/'geometry.png';prior=read(ROOT/f'config/{source}/preparation.json')
            if sha(figure)!=prior['artifacts'][str(figure)]:raise ValueError('Preserved geometry changed: '+cid)
            pictures[f['geometry_id']]=figure
            print(cid,'REUSED_PRODUCTION_INPUTS','dt',old['dt_s'],'Mach',old['numerical_settings']['estimated_Mach'],flush=True)
            continue
        S=f['S_height_reduction'];u=f['Umean_m_per_s'];length=f['full_stenosis_length_m'];H=f['H_m'];dx=H/100;rho=BASE['density_kg_per_m3'];peak=2*u/(1-S);scale=1
        while peak*(2e-6/scale)/dx*np.sqrt(3)>.03:scale*=2
        if scale not in (1,2,4):raise ValueError('Unsuitable case: no planned compiled timestep')
        dt=2e-6/scale;c=json.loads(json.dumps(BASE));tag=format(u,'.2f').replace('.','p');inlets={}
        for model in ('newtonian','carreau_yasuda'):
            path=ROOT/f'config/batch/inlets/flow_{tag}_{model}.dat'
            if not path.is_file():raise ValueError('Required preserved inlet unavailable: '+str(path))
            inlets[model]={'path':str(path.relative_to(ROOT)),'sha256':sha(path)}
        c.update(case_id=cid,geometry_id=f['geometry_id'],scope='Authorized cases 021--050 GPU production batch; grid/domain sensitivity pending',authorized_cases=list(ALLOWED),
                 Umean_m_per_s=u,target_q_m2_per_s=u*H,full_stenosis_length_m=length,dt_s=dt,dx_m=dx,dt_times_N_squared_s=dt*100**2,
                 ramp_steps=round(.131072/dt),ramp_time_s=.131072,monitor_steps=round(.1/dt),maximum_steps=round(15/dt),timestep_scale=scale,
                 solver_path=f'scripts/.build/through50/solver_{scale}_gpu',inlets=inlets)
        c['geometry'].update(height_reduction_fraction=S,half_length_over_H=length/(2*H),full_stenosis_length_m=length,
                             shape='Symmetric raised cosine b=S*H/4*(1+cos(2*pi*(x-centre)/full_length)); min gap H*(1-S).')
        c['ramp_steps_by_N']={'100':c['ramp_steps']}
        c['time_policy']='No wall-clock timeout; original five-check convergence, immediate numerical failure stop and 15 s physical nonconvergence cap.'
        c['numerical_settings']={'dt_s':dt,'dx_m':dx,'reason':'Existing production Mach-based power-of-two rule evaluated with actual S/U; scale '+str(scale)+'. All physical conditions and startup duration preserved.',
            'conservative_peak_velocity_m_s':peak,'estimated_Mach':peak*dt/dx*np.sqrt(3),'tau_min':.5+3*.0035/rho*dt/dx**2,
            'CY_tau_max':.5+3*.16/rho*dt/dx**2,'Newtonian_tau':.5+3*.0035/rho*dt/dx**2,'lambda_lattice':8.2/dt,
            'nu_min_lattice':.0035/rho*dt/dx**2,'nu_max_lattice':.16/rho*dt/dx**2,'pressure_scale_Pa_per_rho_lattice':rho*(dx/dt)**2/3}
        np.testing.assert_allclose(f['minimum_height_m'],H*(1-S),rtol=1e-14,atol=0)
        write_new_or_identical(ROOT/f'config/through50/cases/{cid}.json',c);write_new_or_identical(case/'execution_config.json',c)
        check_case(cid)
        figure=case/'geometry.png'
        if figure.exists():raise ValueError('Existing geometry output preserved; review preparation before repeating')
        if f['geometry_id'] in pictures:shutil.copy2(pictures[f['geometry_id']],figure)
        else:
            x=np.linspace(0,.06,2401);bottom=wall_geometry(x,'bottom')[0];top=wall_geometry(x,'top')[0]
            fig=plt.figure(figsize=(10,1.9));ax=fig.add_axes([.07,.48,.92,.27]);ax.fill_between(x*1000,bottom*1000,top*1000,color='#d9e5ef')
            ax.plot(x*1000,bottom*1000,'k-',lw=1.2);ax.plot(x*1000,top*1000,'k-',lw=1.2)
            ax.axvspan(12,15,color='#91c788',alpha=.28,label='Upstream WSS reference');ax.axvspan(27,42,color='#edc48a',alpha=.28,label='Downstream WSS comparison')
            ax.set(xlim=(0,60),ylim=(-.15,3.15),xlabel='x (mm)',ylabel='y (mm)',title=f"{f['geometry_id']}: symmetric cosine — {S:.0%} height reduction, full length {length*1000:g} mm")
            ax.set_yticks([0,1.5,3]);ax.set_aspect('equal',adjustable='box');ax.grid(False,which='both');handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),ncol=2,frameon=False,fontsize=9)
            fig.savefig(figure,dpi=300,facecolor='white');plt.close(fig);pictures[f['geometry_id']]=figure
        print(cid,'S',S,'length',length,'Umean',u,'dt',dt,'tau_range',[c['numerical_settings']['tau_min'],c['numerical_settings']['CY_tau_max']],'estimated_Mach',c['numerical_settings']['estimated_Mach'],flush=True)
    print('Prepared exactly 30 cases with plan-checked inputs and existing physical inlet profiles. No simulations executed.')

if __name__=='__main__':main()
