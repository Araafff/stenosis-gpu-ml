"""User-launched N50 GPU steady pilot pair; default is the only flow launch path."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,re,shutil,subprocess,time,traceback
import numpy as np
from common import ROOT,CONFIG,H,Q,read_csv,sha,dump
from postprocess import analyse
from pair_comparison import pair
from plot_results import plots


def changed(mapping):return [p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]


def preflight():
    prep=json.loads((ROOT/'build/preparation.json').read_text())
    bad=changed(prep['artifact_sha256'])+changed(prep['protected_sha256'])
    if bad:raise RuntimeError('Prepared source/build/configuration or protected evidence changed: '+repr(bad))
    assert CONFIG['resolutions']==[50] and CONFIG['backend'].startswith('GPU_CUDA')
    assert CONFIG['maximum_time_s']==15 and CONFIG['monitor_interval_s']==.1 and CONFIG['ramp_steps']==8192
    return prep


def verify_completed(directory,model):
    c=json.loads((directory/'run_configuration.json').read_text());s=json.loads((directory/'run_status.json').read_text())
    log=(directory/'execution.log').read_text();allocations=re.findall(r'GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)',log)
    if c['backend']!='GPU_CUDA' or 'NON_VMM_BRANCHING_COMPILED' not in log or not allocations or not all(0<int(v)<=512*1024**2 for v in allocations):raise RuntimeError('Actual non-VMM OpenLB GPU allocation/execution not confirmed; fallback refused')
    expected={'N':50,'nx':1001,'ny':51,'dx_m':H/50,'dt_s':.04/50**2,'xmin_m':0,'xmax_m':20*H,'H_m':H,'rho_kg_m3':1060,'reduction_fraction':.4,'target_q_m2_per_s':Q,'outlet_gauge_pressure_Pa':0,'mu0_Pa_s':.0035 if model=='Newtonian' else .16,'muinf_Pa_s':.0035,'lambda_s':8.2,'a':.64,'n':.2128,'ramp_steps':8192}
    for k,v in expected.items():np.testing.assert_allclose(c[k],v,rtol=1e-14,atol=1e-16,err_msg=k)
    assert c['model']==model and c['double_precision'] is True and c['body_force'] is False and c['callback_variant']=='ported_typed_callbacks'
    assert c['initial_max_velocity_m_per_s']<1e-12 and c['device_wall_fraction_error']<=1e-9 and c['host_wall_fraction_error']<=1e-9
    assert 0<s['physical_time_s']<=15 and s['steps']<=937500
    np.testing.assert_allclose(s['physical_time_s'],s['steps']*c['dt_s'],rtol=0,atol=1e-13)
    assert s['maximum_monitored_Mach']<.05 and s['maximum_density_span']<.01
    h=read_csv(directory/'convergence_history.csv')
    assert np.isfinite(h.select_dtypes('number')).all().all() and len(h)>0 and not h.step.duplicated().any()
    np.testing.assert_array_equal(h.step,np.arange(1,len(h)+1)*6250)
    np.testing.assert_allclose(h.time_s,h.step*c['dt_s'],rtol=0,atol=1e-13)
    limits={'velocity_relative_L2_change':CONFIG['velocity_relative_L2_tolerance'],'WSS_relative_L2_change':CONFIG['wss_relative_L2_tolerance'],'pressure_drop_relative_change':CONFIG['pressure_drop_relative_tolerance'],'viscosity_relative_L2_change':CONFIG['viscosity_relative_L2_tolerance'],'single_step_viscosity_relative_L2_change':CONFIG['single_step_viscosity_relative_L2_tolerance'],'poststream_law_residual_over_mu0':CONFIG['poststream_law_residual_over_mu0_tolerance'],'same_phase_law_max_abs_Pa_s':1e-10}
    count=0
    for i,row in enumerate(h.itertuples(index=False)):
        previous_step=0 if i==0 else int(h.step.iloc[i-1])
        okay=previous_step>=8192 and all(getattr(row,k)<v for k,v in limits.items())
        count=count+1 if okay else 0
        assert row.consecutive_checks==count
    if s['converged']:
        assert count>=5 and s['consecutive_checks']==count and h.step.iloc[-1]==s['steps']
    else:
        assert s['steps']==937500 and s['physical_time_s']==15 and s['consecutive_checks']<5
    for key in limits:np.testing.assert_allclose(s[key],h[key].iloc[-1],rtol=1e-13,atol=1e-15)
    return {'actual_GPU_execution_confirmed':True,'GPU_block_allocation_bytes':[int(v) for v in allocations],
            'all_completed_states_valid':True,'convergence_history_rechecked':True,'N50_only':True,'grid_sensitivity':'PENDING'}


class SolverExecutionFailure(RuntimeError):pass
class SolverNonconvergence(RuntimeError):pass
class AcceptanceFailure(RuntimeError):pass


def reuse_decisions():
    """Explicit saved locations only; no output-directory search or CFD execution."""
    spec=json.loads((ROOT/'config/reuse_completed.json').read_text())
    decisions={m:{'eligible':False,'reason':'No explicit completed result configured; GPU run required'} for m in ('Newtonian','CY')}
    for model in ('Newtonian','CY'):
        item=spec['models'].get(model)
        if item is None:
            decisions[model]={'eligible':False,'reason':'No completed saved case designated; matched GPU run required'};continue
        source=Path(item['source_directory']);reasons=[]
        for path,digest in item['solver_source_build_config_sha256'].items():
            if not Path(path).is_file() or sha(path)!=digest:reasons.append('Solver source/build/configuration mismatch: '+path)
        for name,digest in item['source_files_sha256'].items():
            if not (source/name).is_file() or sha(source/name)!=digest:reasons.append('Saved file mismatch: '+name)
        validation={}
        if not reasons:
            try:
                command=json.loads((source/'command.json').read_text());status=json.loads((source/'run_status.json').read_text())
                if command['exit_code']!=0 or command['solver_sha256']!=sha(ROOT/'build/steady_gpu'):raise ValueError('Saved solver command/binary did not complete identically')
                if command['command'][4:]!=[str(ROOT/'build/steady_gpu'),model,'stenosis40',str(ROOT/f'config/inlets/{model}_N50.dat')]:raise ValueError('Saved command uses different case/input')
                if status['converged'] is not True:raise ValueError('Saved solver is not converged')
                validation=verify_completed(source,model)
            except Exception as error:reasons.append(f'{type(error).__name__}: {error}')
        decisions[model]={'eligible':not reasons,'reasons':reasons,'source_directory':str(source),
                          'source_files_sha256':item['source_files_sha256'],'validation':validation}
    return decisions


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    prep=preflight();decisions=reuse_decisions()
    if args.check_only:
        print('PREPARED: N50 GPU only. Newtonian reuse eligible:',decisions['Newtonian']['eligible'])
        for model,decision in decisions.items():print(model, 'reuse saved completed solver result' if decision['eligible'] else 'GPU run required',decision.get('reasons',decision.get('reason','')))
        print('Unchanged physics/ramp/convergence/validity limits. No simulation or GPU query executed.');return 0
    lock=(ROOT/'build/execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp='run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out=ROOT/'results'/stamp;out.mkdir(exist_ok=False)
    result={'status':'PREPARING','scope':'N50 steady GPU pilot only','grid_sensitivity':'PENDING','domain_sensitivity':'PENDING','full_pilot_verified':False,
            'cases':{m:{'simulation_status':'NOT_RUN','pipeline_status':'NOT_RUN'} for m in ('Newtonian','CY')}}
    phase='PREPARATION';current=None
    def save():dump(out/'result.json',result)
    try:
        prep=preflight();decisions=reuse_decisions();dump(out/'reuse_decisions.json',decisions)
        shutil.copy2(ROOT/'build/preparation.json',out/'preparation.json');shutil.copytree(ROOT/'config',out/'configuration')
        with (out/'hardware.log').open('w') as log:
            code=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],stdout=log,stderr=subprocess.STDOUT,timeout=15).returncode
        if code:raise RuntimeError('GPU hardware query failed; no new flow started')
        for model in ('Newtonian','CY'):
            current=model;folder=out/model;folder.mkdir();case=result['cases'][model];decision=decisions[model]
            if decision['eligible']:
                phase='COPY_COMPLETED_RESULT';source=Path(decision['source_directory'])
                for name,digest in decision['source_files_sha256'].items():
                    shutil.copy2(source/name,folder/name)
                    if sha(folder/name)!=digest:raise RuntimeError('Saved result changed while copying: '+name)
                case.update(origin='REUSED_COMPLETED_GPU_RESULT',source_directory=str(source),new_solver_wall_s=0)
                dump(folder/'reuse.json',decision);code=0
                print(f'{model}: reuse completed/converged GPU result; no CFD rerun.',flush=True)
            else:
                phase='SOLVER_EXECUTION';case.update(origin='NEW_GPU_RUN',simulation_status='RUNNING');save()
                cmd=['timeout','--signal=TERM','--kill-after=10s',str(CONFIG['per_case_timeout_s']),str(ROOT/'build/steady_gpu'),model,'stenosis40',str(ROOT/f'config/inlets/{model}_N50.dat')]
                command={'command':cmd,'cwd':str(folder),'precision':'double','solver_sha256':sha(ROOT/'build/steady_gpu')};dump(folder/'command.json',command)
                print(f'N50 {model}: GPU steady pilot, maximum15physical seconds.',flush=True);start=time.perf_counter()
                env=dict(os.environ,OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_MAX_ACTIVE_LEVELS='1')
                with (folder/'execution.log').open('w') as log:code=subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                command.update(exit_code=code,total_process_wall_s=time.perf_counter()-start);dump(folder/'command.json',command)
                case.update(exit_code=code,new_solver_wall_s=command['total_process_wall_s']);save()
            if not (folder/'run_status.json').is_file():
                case['simulation_status']='STOPPED_OR_INCOMPLETE';raise SolverExecutionFailure(f'{model} stopped before final export (exit{code}); inspect execution.log/first_invalid.csv')
            status=json.loads((folder/'run_status.json').read_text())
            case['simulation_status']='COMPLETED_CONVERGED' if status['converged'] else 'COMPLETED_NONCONVERGED'
            case.update(completed_steps=status['steps'],physical_time_s=status['physical_time_s'],pipeline_status='VALIDATING');save()
            phase='SAVED_STATE_VALIDATION';validation=verify_completed(folder,model)
            phase='POSTPROCESSING';case['pipeline_status']='POSTPROCESSING';save()
            start=time.perf_counter();metrics=analyse(folder,model,False);post_time=time.perf_counter()-start
            metrics.update(scope='N50 steady GPU pilot; grid sensitivity pending',**validation,postprocessing_wall_s=post_time,
                           result_origin=case['origin'],timing_origin='original saved execution' if decision['eligible'] else 'current execution',
                           gpu_advancement_synchronized_wall_s=status['gpu_advancement_synchronized_wall_s'],every_step_diagnostic_wall_s=status['every_step_diagnostic_wall_s'],monitoring_wall_s=status['monitoring_wall_s'],final_output_wall_s=status['final_output_wall_s'])
            checks=metrics['checks'];checks.update(hydrodynamic_limits=status['maximum_monitored_Mach']<.05 and status['maximum_density_span']<.01,actual_GPU_execution=True,process_exit_zero=code==0)
            metrics['passed']=all(checks.values());dump(folder/'metrics.json',metrics)
            case.update(pipeline_status='POSTPROCESSING_COMPLETED',metrics=metrics);save()
            if not status['converged']:raise SolverNonconvergence(f'{model}: saved solver states confirm physical-time cap reached without convergence')
            if code:raise SolverExecutionFailure(f'{model}: solver exit{code} despite final export')
            if not metrics['passed']:raise AcceptanceFailure(f'{model}: saved-data acceptance check failed; next case not started')
            case['pipeline_status']='PASS_N50_STEADY_PILOT_ONLY';save()
        phase='PAIR_POSTPROCESSING_AND_PLOTTING';current=None;start=time.perf_counter()
        result['model_comparison']=pair(out);result['figures']=plots(out);result['pair_postprocessing_and_plotting_wall_s']=time.perf_counter()-start
        result['status']='PASS_N50_STEADY_PILOT_PAIR_GRID_SENSITIVITY_PENDING'
    except Exception as error:
        classification=('SIMULATION_NONCONVERGED' if isinstance(error,SolverNonconvergence) else
                        'SIMULATION_STOPPED_OR_INCOMPLETE' if isinstance(error,SolverExecutionFailure) else
                        'SAVED_DATA_ACCEPTANCE_FAILURE' if isinstance(error,AcceptanceFailure) else 'PIPELINE_ERROR')
        result.update(status=classification,error_phase=phase,reason=f'{type(error).__name__}: {error}')
        if current is not None:result['cases'][current]['pipeline_status']=classification
        (out/'error.log').write_text(traceback.format_exc())
    finally:
        bad=changed(prep['protected_sha256'])+changed(prep['artifact_sha256']);result['protected_inputs_and_prepared_artifacts_unchanged']=not bad
        if bad:result.update(status='FAIL_PRESERVATION_OR_PROVENANCE',changed_paths=bad)
        save();lock.close();print('\nResult:',result['status'],'\nResults:',out,flush=True)
        if 'reason' in result:print('Reason:',result['reason'],flush=True)
        print('Figures:',result.get('figures','NOT GENERATED: two accepted steady cases required'),flush=True)
        print('N50 pilot only. Grid/domain sensitivity remains pending.',flush=True)
    return 0 if result['status']=='PASS_N50_STEADY_PILOT_PAIR_GRID_SENSITIVITY_PENDING' else 2


if __name__=='__main__':raise SystemExit(main())
