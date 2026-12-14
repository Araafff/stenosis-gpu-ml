"""Offline workspace/provenance checks; no OpenLB executable or GPU query."""
import ast
import csv
import datetime
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,CONFIG,DATASET_COLUMNS,read,dump,sha,wall_geometry
from wall_stress import rotated_test,stencil_setup_checks

VALIDATION=Path('/home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot')


def main():
    plan=list(csv.DictReader((ROOT/'case_plan.csv').open()))
    combinations={(float(p['S_height_reduction']),float(p['full_stenosis_length_m']),float(p['Umean_m_per_s'])) for p in plan}
    expected=set(itertools.product([.2,.3,.4,.5,.6],[.003,.0045,.006],[.01,.05,.1,.2]))
    if len(plan)!=60 or combinations!=expected or [p['case_id'] for p in plan]!=[f'case_{i:03d}' for i in range(1,61)]:raise ValueError('Incomplete case plan')
    grouped={}
    for p in plan:
        key=(float(p['S_height_reduction']),float(p['full_stenosis_length_m']))
        grouped.setdefault(p['geometry_id'],set()).add(key)
        np.testing.assert_allclose(float(p['q_m2_per_s']),float(p['Umean_m_per_s'])*.003,rtol=1e-14,atol=0)
        if p['case_id']!='case_001' and p['status']!='PLANNED':raise ValueError('Unauthorized planned case')
        case_config=read(ROOT/'cases'/p['case_id']/'config.json')
        if case_config['case_id']!=p['case_id'] or case_config['geometry_id']!=p['geometry_id'] or case_config['launch_authorized']!=(p['case_id']=='case_001'):
            raise ValueError('Case authorization/group mismatch')
        for model in ('newtonian','carreau_yasuda'):
            if not (ROOT/'cases'/p['case_id']/model).is_dir():raise ValueError('Missing case folder')
            if p['case_id']!='case_001' and any((ROOT/'cases'/p['case_id']/model).iterdir()):raise ValueError('Planned model directory is not empty')
    if len(grouped)!=15 or any(len(v)!=1 for v in grouped.values()) or any(sum(p['geometry_id']==g for p in plan)!=4 for g in grouped):raise ValueError('Geometry grouping error')
    half=read(VALIDATION/'build/cy_half_dt/conversions.json')['half_dt']
    if (CONFIG['dt_s'],CONFIG['ramp_steps'],CONFIG['ramp_time_s'])!=(half['dt_s'],half['ramp_steps'],half['ramp_time_s']):raise ValueError('Stale half-dt/ramp settings')
    protected_manifest=read(VALIDATION/'build/cy_half_dt/preparation.json')
    protected={**protected_manifest['protected_sha256'],**protected_manifest['artifact_sha256']}
    protected[str(VALIDATION/'build/cy_half_dt/preparation.json')]=sha(VALIDATION/'build/cy_half_dt/preparation.json')
    interrupted=VALIDATION/'results/cy_half_dt_run_20261130T223403_315994Z'
    for path in interrupted.iterdir():
        if path.is_file():protected[str(path)]=sha(path)
    for name in ('case_plan.csv',):
        if not (ROOT/name).is_file():raise ValueError('Missing plan')
    for path,h in protected.items():
        if sha(path)!=h:raise ValueError('Existing validation artifact changed: '+path)
    for name in ('geometry_and_wss.h','pilot_dynamics.h','cuda_end_boundaries.h','audit_fields.h','field_capture.h'):
        original=VALIDATION/'src/grid_domain'/name
        if sha(ROOT/'scripts/solver'/name)!=sha(original):raise ValueError('Solver method changed: '+name)
    if sha(ROOT/'scripts/solver/startup_ramp.h')!=sha(VALIDATION/'src/cy_half_dt/startup_ramp.h'):raise ValueError('Startup changed')
    original=(VALIDATION/'config/cy_half_dt/pilot_config.h').read_text()
    if (ROOT/'config/pilot_config.h').read_text()!=original.replace('MAX_TIME=4.0','MAX_TIME=15.0'):raise ValueError('Unexpected physics/tolerance change')
    inlets={}
    for folder,model in (('newtonian','Newtonian'),('carreau_yasuda','CY')):
        path=ROOT/f'config/inlet_{folder}.dat';original=VALIDATION/f'config/grid_domain/inlets/{model}_N100.dat'
        if sha(path)!=sha(original):raise ValueError('Physical inlet changed')
        values=np.loadtxt(path);np.testing.assert_allclose(values[:,0],np.arange(101)*3e-5,rtol=0,atol=1e-13)
        np.testing.assert_allclose(np.trapezoid(values[:,1],values[:,0]),3e-5,rtol=1e-11,atol=0)
        inlets[folder]={'sha256':sha(path),'q_m2_per_s':float(np.trapezoid(values[:,1],values[:,0]))}
    for p in (ROOT/'scripts').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in [ROOT/'submit_trial.sh',*list((ROOT/'scripts').glob('*.sh'))]:subprocess.run(['bash','-n',str(p)],check=True)
    # One geometry PNG only; real physical channel proportions and height definition.
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white'})
    x=np.linspace(0,.06,2401);bottom=wall_geometry(x,'bottom')[0];top=wall_geometry(x,'top')[0]
    fig=plt.figure(figsize=(10,1.9));ax=fig.add_axes([.07,.48,.92,.27]);ax.fill_between(x*1000,bottom*1000,top*1000,color='#d9e5ef')
    ax.plot(x*1000,bottom*1000,color='black',lw=1.2);ax.plot(x*1000,top*1000,color='black',lw=1.2)
    ax.axvspan(12,15,color='#91c788',alpha=.28,label='Upstream WSS reference');ax.axvspan(27,42,color='#edc48a',alpha=.28,label='Downstream WSS comparison')
    ax.set(xlim=(0,60),ylim=(-.15,3.15),xlabel='x (mm)',ylabel='y (mm)',title='Case 001: symmetric cosine — 40% height reduction, full stenosis length 6 mm')
    ax.set_yticks([0,1.5,3]);ax.set_aspect('equal',adjustable='box');ax.grid(False,which='both')
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),ncol=2,frameon=False,fontsize=9)
    fig.savefig(ROOT/'cases/case_001/geometry.png',dpi=300,facecolor='white');plt.close(fig)
    error=rotated_test();stencils=stencil_setup_checks()
    binary=ROOT/'scripts/.build/solver_gpu';images=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
    if 'sm_80' not in images:raise ValueError('Compiled GPU image missing')
    if not (ROOT/'dataset.csv').exists():
        with (ROOT/'dataset.csv').open('x',newline='') as handle:csv.writer(handle).writerow(DATASET_COLUMNS)
    with (ROOT/'dataset.csv').open(newline='') as handle:
        reader=csv.reader(handle)
        if next(reader)!=DATASET_COLUMNS or list(reader):raise ValueError('dataset.csv must have headers only before the trial')
    conversion={'dx_m':3e-5,'dt_s':2e-6,'ramp_duration_s':.131072,'ramp_steps':65536,'monitor_interval_s':.1,'monitor_steps':50000,
                'rho_kg_m3':1060,'tau_min':half['tau_min'],'CY_tau_max':half['tau_max'],'Newtonian_tau':half['tau_min'],'lambda_lattice':4100000,
                'equations':{'nu_lattice':'(mu/rho)*dt/dx^2','gamma_lattice':'gamma_physical*dt','lambda_lattice':'lambda/dt','velocity_lattice':'velocity_physical*dt/dx','pressure_Pa':'rho_ref*(dx/dt)^2*(rho_lattice-1)/3'},
                'change_from_diagnostic':'Remove wall-clock timeout; retain original steady 15 s physical NONCONVERGED cap; stop promptly on convergence or declared failure.',
                'interrupted_diagnostic_reused_as_production':False}
    dump(ROOT/'config/conversions.json',conversion)
    source=[p for folder in ('scripts/solver','config') for p in (ROOT/folder).iterdir() if p.is_file() and p.name not in ('preparation.json','submission.json')]
    source += list((ROOT/'scripts').glob('*.py'))+list((ROOT/'scripts').glob('*.sh'))+[ROOT/'submit_trial.sh',binary,ROOT/'case_plan.csv',ROOT/'cases/case_001/config.json',ROOT/'cases/case_001/geometry.png']
    artifacts={str(p):sha(p) for p in source}
    signatures={}
    for model in ('newtonian','carreau_yasuda'):
        components={path:h for path,h in artifacts.items() if path.endswith(('.cpp','.h','.a')) or path==str(binary) or path.endswith(('simulation.json','conversions.json',f'inlet_{model}.dat'))}
        signatures[model]=hashlib.sha256(__import__('json').dumps(components,sort_keys=True).encode()).hexdigest()
    dump(ROOT/'config/preparation.json',{'status':'PREPARED_AND_COMPILED','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'simulations_executed_during_preparation':False,'GPU_queries_executed_during_preparation':False,
         'OpenLB_commit':CONFIG['openlb_version'],'CUDA_images':images.splitlines(),'model_signatures':signatures,'artifacts':artifacts,
         'protected_validation':protected,'inlets':inlets,'rotated_WSS_check_max_abs_Pa':error,'stencil_checks':stencils,
         'dataset_rows_before_trial':0,'authorized_cases':['case_001'],'wall_time_timeout':None,'physical_nonconvergence_limit_s':15.})
    dump(ROOT/'cases/case_001/provenance.json',{'preparation_sha256':sha(ROOT/'config/preparation.json'),'model_signatures':signatures,
         'source_half_dt_configuration':str(VALIDATION/'config/cy_half_dt/pilot_config.h'),
         'source_solver':str(VALIDATION/'src/grid_domain/steady_case.cpp'),'source_inlets':inlets,
         'OpenLB_commit':CONFIG['openlb_version'],'production_results_reused':False,
         'method_changes':'No collision, boundary, WSS or physical-law change. dt/ramp from actual half-dt configuration. Diagnostic observers/dumps removed; steady convergence stop restored. No wall-clock timeout.',
         'sampling_origin':'Our study design; geometry_id groups identical shapes across velocities.','provisional':True})
    print('PREPARATION PASS: 60 cases / 15 groups; only case_001 authorized; compiled CUDA double; all validation hashes unchanged; dataset has zero rows.')


if __name__=='__main__':main()
