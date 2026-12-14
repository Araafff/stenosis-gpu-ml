"""User-launched N100 CY diagnostic ONLY. --check-only never executes CFD."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import traceback
import numpy as np
import pandas as pd
from prepare import ROOT,sha,dump
from analyse_trace import analyse
from attribute_feedback import attribute

MANIFEST=ROOT/'build/cy_feedback/preparation.json'


def read(path):return json.loads(Path(path).read_text())


def check_hashes(mapping):
    bad=[p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise ValueError('Provenance mismatch; no simulation allowed: '+repr(bad))


def preflight():
    manifest=read(MANIFEST)
    check_hashes(manifest['artifact_sha256']);check_hashes(manifest['protected_sha256'])
    config=read(ROOT/'config/cy_feedback/diagnostic.json')
    if config!=manifest['diagnostic']:raise ValueError('Prepared diagnostic configuration changed')
    if config['N']!=100 or config['diagnostic_maximum_steps']!=1000063 or config['trace_windows']!=[[500000,500063],[1000000,1000063]]:
        raise ValueError('Forbidden grid/case/schedule')
    for command in ('timeout',):
        if not shutil.which(command):raise RuntimeError('Missing dependency: '+command)
    return manifest,config


def validate_execution(folder,config):
    saved=read(folder/'run_configuration.json');status=read(folder/'run_status.json')
    old=read(ROOT/config['prior_run']/'run_configuration.json')
    # Compare actual physical values and settings, not descriptive metadata or hashes.
    for key,value in old.items():
        if key=='scope':continue
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            np.testing.assert_allclose(saved[key],value,rtol=1e-14,atol=1e-16,err_msg=key)
        elif saved.get(key)!=value:raise ValueError('Configuration mismatch: '+key)
    if status['steps']!=config['diagnostic_maximum_steps'] or status['completed_states_checked']!=status['steps']+1:
        raise ValueError('Incomplete execution or completed-state validity checks')
    np.testing.assert_allclose(status['physical_time_s'],status['steps']*saved['dt_s'],rtol=0,atol=1e-13)
    if status['status']!='DIAGNOSTIC_LIMIT_REACHED_NOT_STEADY_VERIFIED' or status['captured_completed_steps']!=128:
        raise ValueError('Incomplete diagnostic')
    if status['maximum_Mach']>=.05 or status['maximum_density_span']>=.01:
        raise ValueError('Hydrodynamic limits failed')
    log=(folder/'execution.log').read_text()
    allocations=re.findall(r'GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)',log)
    if 'NON_VMM_BRANCHING_COMPILED' not in log or not allocations or not all(0<int(a)<2048*1024**2 for a in allocations):
        raise ValueError('Actual GPU_CUDA/non-VMM allocation not confirmed')
    if saved['backend']!='GPU_CUDA' or saved['double_precision'] is not True:
        raise ValueError('GPU double precision required')
    history=pd.read_csv(folder/'convergence_history.csv',float_precision='round_trip')
    if not np.isfinite(history.to_numpy()).all():raise ValueError('Nonfinite convergence history')
    np.testing.assert_array_equal(history.step,np.arange(25000,1000001,25000))
    np.testing.assert_allclose(history.time_s,history.step*config['dt_s'],rtol=0,atol=1e-13)
    limits={'velocity_relative_L2_change':1e-8,'WSS_relative_L2_change':1e-6,
            'pressure_drop_relative_change':1e-7,'viscosity_relative_L2_change':1e-7,
            'single_step_viscosity_relative_L2_change':1e-7,'poststream_law_residual_over_mu0':1e-6,
            'same_phase_law_max_abs_Pa_s':1e-10}
    count=0
    for i,row in enumerate(history.itertuples(index=False)):
        eligible=i>0 and history.step.iloc[i-1]>=32768
        count=count+1 if eligible and all(getattr(row,k)<v for k,v in limits.items()) else 0
        if row.consecutive_checks!=count:raise ValueError('Convergence counter mismatch')
    for key in ('single_step_viscosity_relative_L2_change','poststream_law_residual_over_mu0','same_phase_law_max_abs_Pa_s'):
        np.testing.assert_allclose(status[key],history[key].iloc[-1],rtol=1e-13,atol=1e-15)
    if status['converged_at_last_standard_monitor']!=(count>=5):raise ValueError('Incorrect convergence declaration')
    prior_history=pd.read_csv(ROOT/config['prior_run']/'convergence_history.csv',float_precision='round_trip')
    regime=[]
    for step in (500000,1000000):
        a=history.loc[history.step.eq(step)].iloc[0]
        b=prior_history.loc[prior_history.step.eq(step)].iloc[0]
        fields=('single_step_viscosity_relative_L2_change','poststream_law_residual_over_mu0')
        regime.append({'step':step,'time_s':step*config['dt_s'],
                       'new_saved_values':{k:float(a[k]) for k in fields},
                       'old_saved_values':{k:float(b[k]) for k in fields},
                       'absolute_differences':{k:abs(float(a[k]-b[k])) for k in fields},
                       'same_two_existing_checks_fail':bool(all(a[k]>=limits[k] for k in fields))})
    return {'actual_GPU_execution_confirmed':True,'GPU_block_allocation_bytes':[int(v) for v in allocations],
            'physics_grid_dt_precision_and_checks_match_prior':True,'completed_steps':status['steps'],
            'physical_time_s':status['physical_time_s'],'maximum_Mach':status['maximum_Mach'],
            'maximum_density_span':status['maximum_density_span'],
            'converged_at_last_standard_monitor':bool(count>=5),
            'failure_regime_comparison':regime,
            'last_monitor':{k:float(history[k].iloc[-1]) for k in limits},
            'last_monitor_passes':{k:bool(history[k].iloc[-1]<v) for k,v in limits.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();manifest,config=preflight()
    if args.check_only:
        print('CHECK_ONLY: provenance/dependencies OK; N100 CY only, no checkpoint; fresh rest replay.')
        print('Unchanged dt=4e-6 s, dx=3e-5 m, physics, double precision, ramp and tolerances.')
        print('19 cells: 64 consecutive steps near 2 s and 4 s; native pre-boundary and actual FD capture; stop at step 1000063 (4.000252 s); wall cap 3600 s.')
        print('No CFD, GPU query or job monitoring performed.');return 0
    # Cooperate with the existing steady/grid launcher; never stop another process.
    with (ROOT/'build/execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=ROOT/'results'/('cy_feedback_run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
        out.mkdir(exist_ok=False)
        result={'status':'PREPARING','scope':config['scope'],'steady_verification_passed':False,
                'accepted_Newtonian':config['accepted_newtonian'],'Newtonian_executed':False,
                'original_CY_preserved':True,'output':str(out),'configuration':config}
        child=None;started=time.monotonic();exit_code=2
        def interrupted(sig,frame):raise InterruptedError('Received signal '+str(sig))
        for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
        try:
            for name in ('diagnostic.json','pilot_config.h'):shutil.copy2(ROOT/'config/cy_feedback'/name,out/name)
            shutil.copy2(MANIFEST,out/'preparation.json')
            shutil.copy2(ROOT/'build/cy_feedback/saved_evidence.json',out/'saved_evidence.json')
            command=['timeout','--signal=TERM','--kill-after=10s',str(config['wall_timeout_s']),
                     str(ROOT/'build/cy_feedback/feedback_gpu'),'CY','base',
                     str(ROOT/'config/grid_domain/inlets/CY_N100.dat')]
            dump(out/'command.json',{'command':command,'cwd':str(out),'solver_sha256':sha(command[4]),
                                    'explicit_physical_time_limit_s':config['diagnostic_maximum_physical_time_s']})
            print('N100 CY GPU streaming/FD feedback attribution ONLY. Fresh replay; no numerical fix applied.',flush=True)
            print('Capture: 64 consecutive odd/even steps at 2 s and 4 s, 19 cells, four stages plus actual FD inputs.',flush=True)
            print('Limits: 4.000252 physical seconds / 3600 wall seconds. Output: '+str(out),flush=True)
            result['status']='RUNNING_N100_CY_DIAGNOSTIC';dump(out/'result.json',result)
            env=os.environ.copy();env.update(OMP_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
            with (out/'execution.log').open('w') as log:
                child=subprocess.Popen(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                returncode=child.wait()
            result['solver_exit_code']=returncode
            if returncode:
                result['status']='STOPPED_WALL_TIMEOUT' if returncode in (124,137) else 'STOPPED_INVALID_OR_SOLVER_FAILURE'
                if (out/'failure.json').is_file():result['solver_failure']=read(out/'failure.json')
            else:
                result['execution_checks']=validate_execution(out,config)
                result['analysis']=analyse(out,config)
                result['feedback_attribution']=attribute(out,ROOT/config['baseline_run'],config)
                result['status']='DIAGNOSTIC_COMPLETE_FEEDBACK_STAGES_CAPTURED'
                result['numerical_correction_applied']=False
                exit_code=0
        except (KeyboardInterrupt,InterruptedError) as exc:
            result.update(status='INTERRUPTED',error=str(exc))
        except Exception as exc:
            result.update(status='PIPELINE_ERROR',error=type(exc).__name__+': '+str(exc))
            (out/'pipeline_error.log').write_text(traceback.format_exc())
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            try:check_hashes(manifest['protected_sha256']);result['originals_unchanged_verified']=True
            except Exception as exc:
                result.update(status='PROVENANCE_CHANGED',preservation_error=str(exc));exit_code=2
            result['total_pipeline_wall_s']=time.monotonic()-started
            dump(out/'result.json',result)
            print('Result: '+result['status'],flush=True)
            print('Output: '+str(out),flush=True)
            print('Diagnostic only; no steady/full-pilot verification claimed.',flush=True)
        return exit_code


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:print('PREPARATION/LOCK ERROR: '+str(exc),flush=True);raise SystemExit(2)
