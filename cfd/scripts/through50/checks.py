"""Narrow production continuation; validate existing inputs without changing them."""
import csv
import sys
from pathlib import Path
import numpy as np
from common import ROOT,CONFIG,BASE,MODELS,read,dump,sha,configure,DATASET_COLUMNS,PRESERVED,EXCLUDED

ALLOWED=tuple(f'case_{i:03d}' for i in range(21,51))


def verify(mapping):
    bad=[p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise ValueError('Provenance mismatch: '+repr(bad))


def protect_preserved(prepared):
    # Hash guards only: excluded cases 003/016/020 are neither analysed nor executed.
    verify(prepared['protected_existing'])
    with (ROOT/'dataset.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=DATASET_COLUMNS:raise ValueError('Dataset schema changed')
        rows=list(reader)
    ids=[r['case_id'] for r in rows]
    if len(set(ids))!=len(ids) or bool(set(ids)&set(EXCLUDED)):raise ValueError('Duplicate row or excluded pending case in dataset.csv')
    if set(ids)-set(ALLOWED)-set(PRESERVED):raise ValueError('Unexpected case in dataset.csv')
    for case_id,row in prepared['preserved_dataset_rows'].items():
        if [r for r in rows if r['case_id']==case_id]!=[row]:raise ValueError('Preserved accepted row changed: '+case_id)
    from pending_index import read_rows
    if set(ids)&{row['case_id'] for row in read_rows()}:raise ValueError('Pending case leaked into dataset.csv')
    for key,row in prepared.get('preserved_pending_rows',{}).items():
        if [v for v in read_rows() if v['case_id']+'/'+v['model']==key]!=[row]:raise ValueError('Historical pending index changed: '+key)
    for case_id in set(ids)&set(ALLOWED):
        m=read(ROOT/'cases'/case_id/'metrics.json')
        if m.get('status')!='PASS_BATCH_PAIR' or m.get('pair_checks',{}).get('passed') is not True:raise ValueError('Dataset row lacks accepted pair: '+case_id)


def check_case(case_id):
    if case_id not in ALLOWED:raise ValueError('Only case_021 through case_050 are authorized')
    c=configure(case_id);features=read(ROOT/'cases'/case_id/'config.json')
    with (ROOT/'case_plan.csv').open(newline='') as handle:
        planned=[r for r in csv.DictReader(handle) if r['case_id']==case_id]
    if len(planned)!=1:raise ValueError('Missing/duplicate planned case: '+case_id)
    plan=planned[0]
    if c!=read(ROOT/'cases'/case_id/'execution_config.json'):raise ValueError('Production execution configuration mismatch: '+case_id)
    if c['case_id']!=case_id or features['case_id']!=case_id or c['geometry_id']!=features['geometry_id'] or plan['geometry_id']!=c['geometry_id']:raise ValueError('Case/geometry identifier mismatch')
    physical={'S_height_reduction':c['geometry']['height_reduction_fraction'],'full_stenosis_length_m':c['full_stenosis_length_m'],'Umean_m_per_s':c['Umean_m_per_s'],'q_m2_per_s':c['target_q_m2_per_s'],'H_m':c['H_m'],'domain_length_m':.06,'centre_x_m':.024}
    for key,value in physical.items():
        np.testing.assert_allclose([features[key],float(plan[key])],value,rtol=1e-14,atol=0,err_msg=case_id+' '+key)
    # Existing power-of-two production Mach rule, evaluated with actual narrowing and flow.
    H=.003;dx=H/100;rho=1060.;u=c['Umean_m_per_s'];S=c['geometry']['height_reduction_fraction'];length=c['full_stenosis_length_m']
    np.testing.assert_allclose(c['target_q_m2_per_s'],u*H,rtol=1e-14,atol=0)
    if not (0<S<1) or length<=0 or u<=0:raise ValueError('Invalid physical geometry/flow')
    scale=1;peak=2*u/(1-S)
    while peak*(2e-6/scale)/dx*np.sqrt(3)>.03:scale*=2
    if scale not in (1,2,4):raise ValueError('No compiled production timestep suitable for this case')
    dt=2e-6/scale;estimated=peak*dt/dx*np.sqrt(3)
    if c['resolutions']!=[100] or c['timestep_scale']!=scale or c['solver_path']!=f"scripts/.build/{'next20' if int(case_id[-3:])<=32 else 'through40' if int(case_id[-3:])<=40 else 'through50'}/solver_{scale}_gpu":raise ValueError('Wrong production binary/resolution')
    np.testing.assert_allclose([c['dt_s'],c['dx_m'],c['density_kg_per_m3'],c['dt_times_N_squared_s']],[dt,dx,rho,dt*100**2],rtol=1e-14,atol=0)
    np.testing.assert_allclose([c['geometry']['centre_x_over_H'],c['geometry']['half_length_over_H'],c['geometry']['full_stenosis_length_m']],[8,length/(2*H),length],rtol=1e-14,atol=0)
    if c['geometry']['base_x_limits_over_H']!=[0.,20.]:raise ValueError('Physical domain changed')
    for key in ('newtonian_mu_Pa_s','mu0_Pa_s','muinf_Pa_s','lambda_s','a','n','openlb_root','openlb_version','backend','velocity_relative_L2_tolerance','wss_relative_L2_tolerance','pressure_drop_relative_tolerance','viscosity_relative_L2_tolerance','single_step_viscosity_relative_L2_tolerance','poststream_law_residual_over_mu0_tolerance','required_consecutive_checks','maximum_Mach','maximum_relative_density_range','acceptance','E_label','pressure_sections_over_H','upstream_reference_region_over_H','downstream_comparison_region_over_H','grid_wss_region_over_H','wall_sampling'):
        if c[key]!=BASE[key]:raise ValueError('Production physics/method/acceptance changed: '+key)
    if c['wall_time_timeout_s'] is not None or c['maximum_time_s']!=15 or c['monitor_interval_s']!=.1 or c['ramp_time_s']!=.131072:raise ValueError('Stopping or physical startup policy changed')
    np.testing.assert_allclose([c['ramp_steps']*dt,c['monitor_steps']*dt,c['maximum_steps']*dt],[.131072,.1,15.],rtol=0,atol=1e-13)
    if c['ramp_steps_by_N']!={'100':round(.131072/dt)}:raise ValueError('Startup resolution mapping changed')
    numerical={'dt_s':dt,'dx_m':dx,'conservative_peak_velocity_m_s':peak,'estimated_Mach':estimated,'tau_min':.5+3*.0035/rho*dt/dx**2,'CY_tau_max':.5+3*.16/rho*dt/dx**2,'Newtonian_tau':.5+3*.0035/rho*dt/dx**2,'lambda_lattice':8.2/dt,'nu_min_lattice':.0035/rho*dt/dx**2,'nu_max_lattice':.16/rho*dt/dx**2,'pressure_scale_Pa_per_rho_lattice':rho*(dx/dt)**2/3}
    for key,value in numerical.items():np.testing.assert_allclose(c['numerical_settings'][key],value,rtol=1e-14,atol=1e-16,err_msg=case_id+' '+key)
    if estimated>.03+1e-15 or numerical['tau_min']<=.5 or H*(1-S)/dx<8 or length/dx<8:raise ValueError('Unsuitable production Mach, relaxation or geometry resolution')
    for model in MODELS:
        path=ROOT/c['inlets'][model]['path']
        if sha(path)!=c['inlets'][model]['sha256']:raise ValueError('Production inlet changed: '+str(path))
        values=np.loadtxt(path)
        if values.shape!=(101,2) or not np.isfinite(values).all() or (values[:,1]<0).any() or values[0,1]!=0 or values[-1,1]!=0:raise ValueError('Invalid physical inlet')
        np.testing.assert_allclose(values[:,0],np.arange(101)*dx,rtol=0,atol=1e-14)
        np.testing.assert_allclose(np.trapezoid(values[:,1],values[:,0]),u*H,rtol=1e-11,atol=0)
        if values[:,1].max()*dt/dx*np.sqrt(3)>=.05:raise ValueError('Inlet violates runtime Mach limit')
    return c


def check_existing(case_id,prepared):
    case=ROOT/'cases'/case_id
    pair_path=case/'metrics.json'
    if pair_path.exists() and read(pair_path).get('status') not in ('PASS_BATCH_PAIR','PENDING_REVIEW'):raise ValueError('Existing failed/incomplete case preserved; no automatic retry: '+case_id)
    for name in MODELS:
        folder=case/name;p=folder/'metrics.json'
        if not p.exists():
            if any(folder.iterdir()):raise ValueError('Existing incomplete model preserved: '+case_id+' '+name)
            if pair_path.exists():raise ValueError('Accepted pair missing model: '+case_id)
            continue
        m=read(p)
        if m.get('provenance_signature')!=prepared['model_signatures'][case_id][name]:raise ValueError('Existing model configuration/build differs: '+case_id+' '+name)
        accepted=m.get('passed') is True and m.get('solver_exit_code')==0
        pending=m.get('execution_classification')=='PENDING_REVIEW' and m.get('passed') is False and m.get('solver_exit_code')==2
        if not (accepted or pending):raise ValueError('Existing failed/incomplete model preserved; no retry: '+case_id+' '+name)
        verify({str(folder/n):h for n,h in m['output_sha256'].items()})


def preflight():
    if Path(sys.prefix).name!='farzana':raise ValueError('Existing farzana Conda environment required')
    p=read(ROOT/'config/through50/preparation.json');verify(p['artifacts']);protect_preserved(p)
    auth=read(ROOT/'config/through50/authorization.json')
    if tuple(p['authorized_cases'])!=ALLOWED or tuple(auth['authorized_cases'])!=ALLOWED:raise ValueError('Continuation scope changed')
    for case_id in ALLOWED:check_case(case_id);check_existing(case_id,p)
    return p
