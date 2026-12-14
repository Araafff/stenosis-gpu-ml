"""User-launched GPU grid/domain checks. --check-only never launches CFD."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,re,shutil,subprocess,time,traceback
import numpy as np
from common import ROOT,CONFIG,H,Q,sha,read_csv,dump
from postprocess import analyse
from compare import case_dir,pair,grid,domain
from plot_results import plots

PREPARATION=ROOT/'build/grid_domain/preparation.json'
LEDGER=ROOT/'build/grid_domain/completed_cases.json'
RAW=('raw_field.csv','wall_data.csv','pressure_data.csv','mass_flow.csv','convergence_history.csv','run_configuration.json','run_status.json','execution.log','command.json','geometry.csv','wall_link_audit.csv')
MODELS=('Newtonian','CY')
class SolverFailure(RuntimeError):pass
class Nonconvergence(RuntimeError):pass
class AcceptanceFailure(RuntimeError):pass
class SensitivityFailure(RuntimeError):pass


def read(path):return json.loads(Path(path).read_text())
def changed(mapping):return [p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]
def binary(n):
    if n not in (100,200):raise ValueError('N50 execution is forbidden in grid/domain launcher')
    return ROOT/f'build/grid_domain/N{n}/steady_gpu'


def validate(folder,n,model,kind):
    c=read(folder/'run_configuration.json');s=read(folder/'run_status.json');dt=.04/n**2;dx=H/n
    xmin,xmax=(-4*H,28*H) if kind=='extended' else (0.,20*H)
    log=(folder/'execution.log').read_text();alloc=re.findall(r'GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)',log)
    cap=(512 if n==50 else CONFIG['GPU_block_allocation_limit_MiB'])*1024**2
    if c['backend']!='GPU_CUDA' or 'NON_VMM_BRANCHING_COMPILED' not in log or not alloc or not all(0<int(v)<=cap for v in alloc):raise ValueError('Actual GPU_CUDA block/non-VMM allocation not confirmed; fallback refused')
    expected={'N':n,'nx':round((xmax-xmin)/dx)+1,'ny':n+1,'dx_m':dx,'dt_s':dt,'xmin_m':xmin,'xmax_m':xmax,'H_m':H,'rho_kg_m3':1060,'reduction_fraction':.4,'target_q_m2_per_s':Q,'outlet_gauge_pressure_Pa':0,'mu0_Pa_s':.0035 if model=='Newtonian' else .16,'muinf_Pa_s':.0035,'lambda_s':8.2,'a':.64,'n':.2128,'ramp_steps':round(.131072/dt)}
    for k,v in expected.items():np.testing.assert_allclose(c[k],v,rtol=1e-14,atol=1e-16,err_msg=k)
    assert c['model']==model and c['double_precision'] is True and c['body_force'] is False
    assert c['callback_variant']=='ported_typed_callbacks' and c['source_version']==CONFIG['openlb_version']
    assert c['ramp_law']=='quintic_C2_10s3-15s4+6s5' and c.get('extended',False)==(kind=='extended')
    np.testing.assert_allclose(c['ramp_time_s'],.131072,rtol=0,atol=1e-14)
    assert c['initial_max_velocity_m_per_s']<1e-12 and c['host_wall_fraction_error']<=1e-9 and c['device_wall_fraction_error']<=1e-9
    assert s['completed_states_checked']==s['steps']+1 and 0<s['steps']<=round(15/dt)
    np.testing.assert_allclose(s['physical_time_s'],s['steps']*dt,rtol=0,atol=1e-13)
    assert s['maximum_monitored_Mach']<CONFIG['maximum_Mach'] and s['maximum_density_span']<CONFIG['maximum_relative_density_range']
    h=read_csv(folder/'convergence_history.csv');msteps=round(.1/dt);ramp=round(.131072/dt)
    assert len(h)>0 and np.isfinite(h.to_numpy()).all()
    np.testing.assert_array_equal(h.step,np.arange(1,len(h)+1)*msteps);np.testing.assert_allclose(h.time_s,h.step*dt,rtol=0,atol=1e-13)
    limits={'velocity_relative_L2_change':CONFIG['velocity_relative_L2_tolerance'],'WSS_relative_L2_change':CONFIG['wss_relative_L2_tolerance'],'pressure_drop_relative_change':CONFIG['pressure_drop_relative_tolerance'],'viscosity_relative_L2_change':CONFIG['viscosity_relative_L2_tolerance'],'single_step_viscosity_relative_L2_change':CONFIG['single_step_viscosity_relative_L2_tolerance'],'poststream_law_residual_over_mu0':CONFIG['poststream_law_residual_over_mu0_tolerance'],'same_phase_law_max_abs_Pa_s':1e-10}
    count=0
    for i,row in enumerate(h.itertuples(index=False)):
        eligible=i>0 and h.step.iloc[i-1]>=ramp
        count=count+1 if eligible and all(getattr(row,k)<v for k,v in limits.items()) else 0
        assert row.consecutive_checks==count
    assert h.step.iloc[-1]==s['steps'] and count==s['consecutive_checks']
    for k in limits:np.testing.assert_allclose(s[k],h[k].iloc[-1],rtol=1e-13,atol=1e-15)
    if s['converged']:assert count>=5
    else:
        assert s['steps']==round(15/dt) and count<5
    return {'actual_GPU_execution_confirmed':True,'GPU_block_allocation_bytes':[int(v) for v in alloc],'convergence_history_rechecked':True,'physical_time_s':s['physical_time_s'],'completed_steps':s['steps']}


def preflight():
    p=read(PREPARATION);bad=changed(p['artifact_sha256'])+changed(p['protected_sha256'])
    if bad:raise ValueError('Preparation/protected input mismatch: '+repr(bad))
    accepted=Path(CONFIG['accepted_N50_run']);saved=read(accepted/'result.json')
    if saved['status']!='PASS_N50_STEADY_PILOT_PAIR_GRID_SENSITIVITY_PENDING':raise ValueError('N50 pair is not accepted; N50 will not be rerun')
    for model in MODELS:
        assert saved['cases'][model]['metrics']['passed'] is True
        assert read(accepted/model/'metrics.json')['passed'] is True
        validate(accepted/model,50,model,'base')
    assert CONFIG['ramp_duration_s']==.131072 and CONFIG['resolutions']==[50,100,200]
    return p


def ledger_entry(p,kind,model,n):
    if not LEDGER.is_file():return None
    record=read(LEDGER).get(f'{kind}/{model}/N{n}')
    if not record or record['solver_signature']!=p['solver_signatures'][str(n)]:return None
    source=Path(record['source']).resolve()
    if not source.is_relative_to(ROOT/'results'):raise ValueError('Reuse source outside project results')
    for name,h in record['raw_sha256'].items():
        if not (source/name).is_file() or sha(source/name)!=h:raise ValueError('Previously completed raw result changed: '+str(source/name))
    status=read(source/'run_status.json');command=read(source/'command.json')
    if status['converged'] is not True or command['exit_code']!=0 or command['solver_sha256']!=sha(binary(n)):return None
    validate(source,n,model,kind);return record


def remember(p,kind,model,n,folder):
    records=read(LEDGER) if LEDGER.is_file() else {}
    records[f'{kind}/{model}/N{n}']={'source':str(folder),'solver_signature':p['solver_signatures'][str(n)],'raw_sha256':{name:sha(folder/name) for name in RAW}}
    temporary=LEDGER.with_suffix('.tmp');dump(temporary,records);temporary.replace(LEDGER)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-only',action='store_true');args=ap.parse_args();p=preflight()
    if args.check_only:
        print('CHECK_ONLY: accepted N50 pair reused; no N50 execution path exists.')
        print('Plan: base N100 Newtonian/CY, base N200 Newtonian/CY; grid gate; extended N200 Newtonian/CY; domain gate.')
        print('Ramp .131072s at all grids; dt100=4e-6s,dt200=1e-6s; unchanged convergence/validity/acceptance limits.')
        print('No simulation, GPU query or monitoring performed.');return 0
    lock=(ROOT/'build/execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=ROOT/'results'/('grid_domain_run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(exist_ok=False)
    result={'status':'PREPARING','scope':'GPU grid/domain sensitivity only','full_pilot_verified':False,'convergence_order_claimed':False,'cases':{},'grid_status':'NOT_RUN','domain_status':'NOT_RUN'}
    phase='PREPARATION';active=None;reused_protected={}
    def save():dump(out/'result.json',result)
    def run_case(kind,model,n):
        nonlocal phase,active
        if n not in (100,200) or (kind=='extended' and n!=200):raise ValueError('Forbidden solver case')
        active=f'{kind}/{model}/N{n}';info={'simulation_status':'NOT_RUN','pipeline_status':'PREPARING'};result['cases'][active]=info
        folder=case_dir(out,kind,model,n);folder.mkdir(parents=True,exist_ok=False);record=ledger_entry(p,kind,model,n)
        if record:
            phase='REUSE_COMPLETED_FINE_GRID';source=Path(record['source'])
            for name,h in record['raw_sha256'].items():
                shutil.copy2(source/name,folder/name)
                if sha(folder/name)!=h:raise ValueError('Reuse copy changed: '+name)
                reused_protected[str(source/name)]=h
            dump(folder/'reuse.json',record);code=0;info.update(origin='REUSED_COMPLETED_GPU_RESULT',source=str(source),new_solver_wall_s=0)
            print(active+': reusing completed/converged matching GPU result',flush=True)
        else:
            phase='SOLVER_EXECUTION';limit=CONFIG['per_case_timeout_s_by_N'][str(n)]*(CONFIG['extended_timeout_multiplier'] if kind=='extended' else 1)
            cmd=['timeout','--signal=TERM','--kill-after=10s',str(round(limit)),str(binary(n)),model,kind,str(ROOT/f'config/grid_domain/inlets/{model}_N{n}.dat')]
            command={'command':cmd,'cwd':str(folder),'solver_sha256':sha(binary(n)),'double_precision':True,'source_signature':p['solver_signatures'][str(n)]}
            dump(folder/'command.json',command);info.update(origin='NEW_GPU_RUN',simulation_status='RUNNING');save();print(active+': GPU steady check, maximum15physical seconds; no convergence promise.',flush=True)
            start=time.perf_counter();env=dict(os.environ,OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_MAX_ACTIVE_LEVELS='1')
            with (folder/'execution.log').open('w') as log:code=subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            command.update(exit_code=code,total_process_wall_s=time.perf_counter()-start);dump(folder/'command.json',command);info['new_solver_wall_s']=command['total_process_wall_s']
        if not (folder/'run_status.json').is_file():
            info['simulation_status']='STOPPED_OR_INCOMPLETE';raise SolverFailure(active+': no complete export; inspect log/first_invalid.csv')
        s=read(folder/'run_status.json');info.update(simulation_status='COMPLETED_CONVERGED' if s['converged'] else 'COMPLETED_NONCONVERGED',physical_time_s=s['physical_time_s'],completed_steps=s['steps']);save()
        phase='SAVED_STATE_VALIDATION';validation=validate(folder,n,model,kind)
        if s['converged'] and code==0:remember(p,kind,model,n,folder)
        phase='POSTPROCESSING';start=time.perf_counter();metrics=analyse(folder,model,False)
        metrics.update(**validation,scope='GPU grid/domain sensitivity only',domain=kind,result_origin=info['origin'],postprocessing_wall_s=time.perf_counter()-start,
            gpu_advancement_synchronized_wall_s=s['gpu_advancement_synchronized_wall_s'],every_step_diagnostic_wall_s=s['every_step_diagnostic_wall_s'],monitoring_wall_s=s['monitoring_wall_s'],final_output_wall_s=s['final_output_wall_s'])
        metrics['checks'].update(actual_GPU_execution=True,process_exit_zero=code==0,hydrodynamic_limits=s['maximum_monitored_Mach']<.05 and s['maximum_density_span']<.01)
        metrics['passed']=all(metrics['checks'].values());dump(folder/'metrics.json',metrics);info.update(pipeline_status='POSTPROCESSING_COMPLETED',metrics=metrics);save()
        if not s['converged']:raise Nonconvergence(active+': physical-time cap without convergence')
        if code:raise SolverFailure(active+': nonzero solver exit'+str(code))
        if not metrics['passed']:raise AcceptanceFailure(active+': acceptance check failed')
        info['pipeline_status']='PASS_STEADY_CASE_ONLY';save()
    try:
        p=preflight();shutil.copy2(PREPARATION,out/'preparation.json');shutil.copytree(ROOT/'config/grid_domain',out/'configuration')
        source=Path(CONFIG['accepted_N50_run'])
        for model in MODELS:
            folder=case_dir(out,'base',model,50);folder.mkdir(parents=True)
            for name in RAW+('metrics.json',):shutil.copy2(source/model/name,folder/name)
            origin={'source':str(source/model),'raw_sha256':{name:sha(source/model/name) for name in RAW},'new_solver_steps':0,'new_solver_wall_s':0}
            dump(folder/'reuse.json',origin);result['cases'][f'base/{model}/N50']={'simulation_status':'REUSED_ACCEPTED_CONVERGED','pipeline_status':'PASS_SAVED_RESULT','source':str(source/model),'new_solver_steps':0}
        save()
        with (out/'hardware.log').open('w') as log:code=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],stdout=log,stderr=subprocess.STDOUT,timeout=15).returncode
        if code:raise RuntimeError('GPU hardware query failed; no fine-grid case started')
        for n in (100,200):
            for model in MODELS:run_case('base',model,n)
            phase='MODEL_COMPARISON';active=None;pair(out,'base',n)
        phase='GRID_COMPARISON';active=None;g=grid(out);result['grid_status']='PASS' if g['passed'] else 'FAIL';result['grid_comparison']=g;result['figures']=plots(out);save()
        if not g['passed']:raise SensitivityFailure('Grid sensitivity targets failed; extended domain not launched')
        for model in MODELS:run_case('extended',model,200)
        phase='DOMAIN_COMPARISON';active=None;d=domain(out);result['domain_status']='PASS' if d['passed'] else 'FAIL';result['domain_comparison']=d;result['figures']=plots(out,True);save()
        if not d['passed']:raise SensitivityFailure('Domain sensitivity targets failed; retain outputs and reassess')
        result['status']='PASS_GPU_GRID_AND_DOMAIN_SENSITIVITY_ONLY'
    except Exception as error:
        status='SIMULATION_NONCONVERGED' if isinstance(error,Nonconvergence) else 'SIMULATION_STOPPED_OR_INCOMPLETE' if isinstance(error,SolverFailure) else 'SAVED_DATA_ACCEPTANCE_FAILURE' if isinstance(error,AcceptanceFailure) else 'SENSITIVITY_TARGETS_FAILED' if isinstance(error,SensitivityFailure) else 'PIPELINE_ERROR'
        result.update(status=status,error_phase=phase,reason=f'{type(error).__name__}: {error}')
        if active is not None:result['cases'][active]['pipeline_status']=status
        (out/'error.log').write_text(traceback.format_exc())
    finally:
        bad=changed(p['protected_sha256'])+changed(p['artifact_sha256'])+changed(reused_protected);result['protected_inputs_unchanged']=not bad
        if bad:result.update(status='FAIL_PROVENANCE_OR_PRESERVATION',changed_paths=bad)
        save();lock.close();print('\nStatus:',result['status'],'\nResults:',out,'\nFigures:',result.get('figures','NOT GENERATED'),flush=True)
        if 'reason' in result:print('Reason:',result['reason'],flush=True)
        print('No N50 rerun, CPU simulation or dataset generation. Full pilot verification is not claimed.',flush=True)
    return 0 if result['status']=='PASS_GPU_GRID_AND_DOMAIN_SENSITIVITY_ONLY' else 2


if __name__=='__main__':raise SystemExit(main())
