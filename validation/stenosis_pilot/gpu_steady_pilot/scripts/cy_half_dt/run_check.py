"""User-launched single N100 CY half-dt GPU sensitivity. --check-only never runs CFD."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import traceback
import numpy as np
from common import ROOT,read,sha,dump,csv
from analyse_trace import analyse
from compare_results import compare,compress_final

MANIFEST=ROOT/'build/cy_half_dt/preparation.json'
LIMITS={'velocity_relative_L2_change':1e-8,'WSS_relative_L2_change':1e-6,
        'pressure_drop_relative_change':1e-7,'viscosity_relative_L2_change':1e-7,
        'single_step_viscosity_relative_L2_change':1e-7,'poststream_law_residual_over_mu0':1e-6,
        'same_phase_law_max_abs_Pa_s':1e-10}


def check_hashes(mapping):
    bad=[path for path,h in mapping.items() if not Path(path).is_file() or sha(path)!=h]
    if bad:raise ValueError('Provenance mismatch: '+repr(bad))


def preflight():
    p=read(MANIFEST);check_hashes(p['artifact_sha256']);check_hashes(p['protected_sha256'])
    c=read(ROOT/'config/cy_half_dt/diagnostic.json')
    if c!=p['diagnostic'] or c['N']!=100 or c['dt_s']!=2e-6 or c['diagnostic_maximum_steps']!=2000000:
        raise ValueError('Unexpected case or prepared configuration')
    if not shutil.which('timeout'):raise ValueError('GNU timeout required')
    return p,c


def validate_execution(folder,c):
    actual=read(folder/'run_configuration.json');status=read(folder/'run_status.json')
    baseline=read(ROOT/c['baseline_run']/'run_configuration.json')
    conv=read(ROOT/'build/cy_half_dt/conversions.json')['half_dt']
    changed={'dt_s':2e-6,'tau_min':conv['tau_min'],'tau_max':conv['tau_max'],
             'lambda_lattice':4100000.,'ramp_steps':65536,'maximum_steps':2000000,'max_time_s':4.}
    for key,old in baseline.items():
        if key=='scope':continue
        expected=changed.get(key,old)
        if isinstance(expected,(int,float)) and not isinstance(expected,bool):
            np.testing.assert_allclose(actual[key],expected,rtol=1e-14,atol=1e-16,err_msg=key)
        elif actual.get(key)!=expected:raise ValueError('Physical setting mismatch: '+key)
    if status['steps']!=2000000 or status['completed_states_checked']!=2000001 or status['captured_completed_steps']!=128:
        raise ValueError('Incomplete bounded execution or validity checks')
    np.testing.assert_allclose(status['physical_time_s'],4.,rtol=0,atol=1e-13)
    if status['status']!='DIAGNOSTIC_LIMIT_REACHED_NOT_STEADY_VERIFIED':raise ValueError('Incorrect terminal solver status')
    if status['maximum_Mach']>=.05 or status['maximum_density_span']>=.01:raise ValueError('Hydrodynamic limit failed')
    text=(folder/'execution.log').read_text();alloc=re.findall(r'GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)',text)
    if actual['backend']!='GPU_CUDA' or actual['double_precision'] is not True or 'NON_VMM_BRANCHING_COMPILED' not in text or not alloc or not all(0<int(a)<2048*1024**2 for a in alloc):
        raise ValueError('Actual GPU CUDA allocation/double precision not confirmed; fallback refused')
    history=csv(folder/'convergence_history.csv')
    if not np.isfinite(history.to_numpy()).all():raise ValueError('Nonfinite convergence diagnostics')
    np.testing.assert_array_equal(history.step,np.arange(50000,2000001,50000))
    np.testing.assert_allclose(history.time_s,history.step*2e-6,rtol=0,atol=1e-13)
    count=0
    for i,row in enumerate(history.itertuples(index=False)):
        eligible=i>0 and history.step.iloc[i-1]>=65536
        count=count+1 if eligible and all(getattr(row,key)<limit for key,limit in LIMITS.items()) else 0
        if row.consecutive_checks!=count:raise ValueError('Incorrect unchanged convergence counter')
    for key in ('single_step_viscosity_relative_L2_change','poststream_law_residual_over_mu0','same_phase_law_max_abs_Pa_s'):
        np.testing.assert_allclose(status[key],history[key].iloc[-1],rtol=1e-13,atol=1e-15)
    if status['converged_at_last_standard_monitor']!=(count>=5):raise ValueError('Incorrect temporal convergence declaration')
    return {'actual_GPU_execution_confirmed':True,'GPU_allocation_bytes':[int(v) for v in alloc],
            'physical_settings_unchanged_and_conversions_checked':True,'completed_steps':2000000,'physical_time_s':4.,
            'maximum_Mach':status['maximum_Mach'],'maximum_density_span':status['maximum_density_span'],
            'consecutive_temporal_checks':count,'all_temporal_criteria_for_five_checks':bool(count>=5),
            'last_monitor':{key:float(history[key].iloc[-1]) for key in LIMITS},
            'last_monitor_passes':{key:bool(history[key].iloc[-1]<limit) for key,limit in LIMITS.items()},
            'same_acceptance_limits':LIMITS,'steady_verification_passed':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-only',action='store_true');args=ap.parse_args()
    p,c=preflight()
    if args.check_only:
        print('CHECK_ONLY: compiled N100 CY GPU half-dt case and preserved baselines verified.')
        print('dt=2e-6 s, dx=3e-5 m; ramp=65536 steps/.131072 s; 2000000-step physical cap=4 s; wall cap=5400 s.')
        print('64 consecutive odd/even steps ENDING at 2 and 4 s; baseline reused; Newtonian never executed.')
        print('Full wall/velocity/flux baseline is at 15 s: unmatched-time comparisons will be labelled explicitly.')
        print('No simulation, GPU query or job monitoring performed.');return 0
    with (ROOT/'build/execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=ROOT/'results'/('cy_half_dt_run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(exist_ok=False)
        result={'status':'PREPARING','scope':c['scope'],'simulation_status':'NOT_STARTED','steady_verification_passed':False,
                'baseline_rerun':False,'Newtonian_executed':False,'configuration':c,'output':str(out)}
        started=time.monotonic();child=None;code=2
        def interrupt(sig,frame):raise InterruptedError('Received signal '+str(sig))
        for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupt)
        try:
            for name in ('diagnostic.json','pilot_config.h'):shutil.copy2(ROOT/'config/cy_half_dt'/name,out/name)
            shutil.copy2(MANIFEST,out/'preparation.json');shutil.copy2(ROOT/'build/cy_half_dt/conversions.json',out/'conversions.json')
            command=['timeout','--signal=TERM','--kill-after=10s',str(c['wall_timeout_s']),
                     str(ROOT/'build/cy_half_dt/half_dt_gpu'),'CY','base',str(ROOT/'config/grid_domain/inlets/CY_N100.dat')]
            dump(out/'command.json',{'command':command,'cwd':str(out),'solver_sha256':sha(command[4]),'physical_time_limit_s':4.})
            result.update(status='RUNNING_HALF_DT_DIAGNOSTIC',simulation_status='RUNNING');dump(out/'result.json',result)
            print('N100 CY GPU half-dt diagnostic only: dt=2e-6 s; stop at 4 s / 5400 wall seconds.',flush=True)
            print('Saved baseline reused; no Newtonian run. Output: '+str(out),flush=True)
            env=os.environ.copy();env.update(OMP_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
            with (out/'execution.log').open('w') as log:
                child=subprocess.Popen(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);returncode=child.wait()
            result['solver_exit_code']=returncode
            if returncode:
                result.update(status='STOPPED_WALL_TIMEOUT' if returncode in (124,137) else 'STOPPED_INVALID_OR_SOLVER_FAILURE',simulation_status='INCOMPLETE')
                if (out/'failure.json').is_file():result['solver_failure']=read(out/'failure.json')
            else:
                result['simulation_status']='COMPLETED_BOUNDED_4_S'
                result['execution_checks']=validate_execution(out,c)
                result['final_field_storage']=compress_final(out)
                result['oscillation_analysis']=analyse(out,c)
                result['comparisons']=compare(out,c)
                checks=result['execution_checks'];sections=result['comparisons']['matched_time_section_metrics']
                result['bounded_acceptance_checks_satisfied']=bool(checks['all_temporal_criteria_for_five_checks'] and all(m['mass_imbalance_pass'] and m['inlet_flow_pass'] for m in sections))
                result['status']='COMPLETED_HALF_DT_DIAGNOSTIC_NOT_STEADY_VERIFIED'
                code=0
        except (KeyboardInterrupt,InterruptedError) as exc:result.update(status='INTERRUPTED',error=str(exc))
        except Exception as exc:
            result.update(status='PIPELINE_ERROR',error=type(exc).__name__+': '+str(exc));(out/'pipeline_error.log').write_text(traceback.format_exc())
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            try:check_hashes(p['protected_sha256']);result['originals_unchanged_verified']=True
            except Exception as exc:result.update(status='PROVENANCE_CHANGED',preservation_error=str(exc));code=2
            result['total_pipeline_wall_s']=time.monotonic()-started;dump(out/'result.json',result)
            print('Result: '+result['status'],flush=True)
            if 'execution_checks' in result:
                checks=result['execution_checks'];m=checks['last_monitor']
                print('Adjacent viscosity change: %.9g (limit 1e-7); closure/mu0: %.9g (limit 1e-6).'%(m['single_step_viscosity_relative_L2_change'],m['poststream_law_residual_over_mu0']),flush=True)
                print('Existing bounded acceptance checks: '+('SATISFIED' if result.get('bounded_acceptance_checks_satisfied') else 'NOT SATISFIED'),flush=True)
            print('Output: '+str(out),flush=True)
            print('Bounded sensitivity test only; no steady verification claimed.',flush=True)
        return code


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:print('PREPARATION/LOCK ERROR: '+str(exc),flush=True);raise SystemExit(2)
