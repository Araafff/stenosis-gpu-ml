"""One isolated GPU CY timestep test. No batch transition or dataset acceptance."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from common import ROOT,CONFIG,read,dump,sha,LIMITS
from postprocess import analyse,compress_final
from analyse_test import diagnostics

PREP=ROOT/'config/case003_cy_half_dt/preparation.json'


def verify(mapping):
    bad=[p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise ValueError('Protected data or preparation changed: '+repr(bad))


def preflight():
    if Path(sys.prefix).name!='farzana':raise ValueError('farzana environment required')
    prepared=read(PREP);verify(prepared['artifacts']);verify(prepared['protected_originals'])
    baseline=read(ROOT/CONFIG['baseline_model']/'config.json')
    for k in ('N','dx_m','xmin_m','xmax_m','H_m','rho_kg_m3','reduction_fraction','target_q_m2_per_s','outlet_gauge_pressure_Pa','mu0_Pa_s','muinf_Pa_s','lambda_s','a','n','ramp_time_s','max_time_s','monitor_interval_s','required_consecutive_checks','full_stenosis_length_m','centre_x_m','Umean_m_per_s'):
        expected={'rho_kg_m3':CONFIG['density_kg_per_m3'],'N':100,'xmin_m':0.,'xmax_m':.06,'reduction_fraction':CONFIG['geometry']['height_reduction_fraction'],'outlet_gauge_pressure_Pa':0.,'max_time_s':15.,'centre_x_m':.024}.get(k,CONFIG.get(k))
        np.testing.assert_allclose(baseline[k],expected,rtol=1e-14,atol=1e-16,err_msg=k)
    dt=CONFIG['dt_s'];dx=CONFIG['dx_m'];rho=CONFIG['density_kg_per_m3'];num=CONFIG['numerical_settings']
    np.testing.assert_allclose([baseline['dt_s']/2,CONFIG['ramp_steps']*dt,CONFIG['monitor_steps']*dt,CONFIG['maximum_steps']*dt],[dt,.131072,.1,15.],rtol=0,atol=1e-13)
    for k,expected in {'tau_min':.5+3*.0035/rho*dt/dx**2,'CY_tau_max':.5+3*.16/rho*dt/dx**2,'lambda_lattice':8.2/dt,'nu_min_lattice':.0035/rho*dt/dx**2,'nu_max_lattice':.16/rho*dt/dx**2,'pressure_scale_Pa_per_rho_lattice':rho*(dx/dt)**2/3}.items():
        np.testing.assert_allclose(num[k],expected,rtol=1e-14,atol=1e-16,err_msg=k)
    if CONFIG['authorized_cases']!=['case_003'] or CONFIG['authorized_models']!=['CY'] or CONFIG['diagnostic_minimum_time_s']!=5 or CONFIG['wall_time_timeout_s'] is not None:raise ValueError('Test scope changed')
    inlet=ROOT/CONFIG['inlets']['carreau_yasuda']['path']
    if sha(inlet)!=CONFIG['inlets']['carreau_yasuda']['sha256']:raise ValueError('Inlet changed')
    values=np.loadtxt(inlet);np.testing.assert_allclose(np.trapezoid(values[:,1],values[:,0]),CONFIG['target_q_m2_per_s'],rtol=1e-11,atol=0)
    return prepared


def execute(folder,prepared):
    folder=Path(folder);state={'status':'STARTING','case_id':'case_003','model':'CY','production_accepted':False,'dataset_row_added':False,'solver_exit_code':None,'pipeline_exit_code':None,'wall_clock_timeout_s':None}
    started=time.monotonic();phase='SETUP';solver_code=None
    def save():
        state['elapsed_wall_s']=time.monotonic()-started;dump(folder/'result.json',state)
    try:
        logs=folder/'logs';logs.mkdir(exist_ok=False)
        dump(folder/'requested_config.json',CONFIG);dump(folder/'provenance.json',prepared);save()
        inlet=ROOT/CONFIG['inlets']['carreau_yasuda']['path']
        command=[str(ROOT/CONFIG['solver_path']),'CY','base',str(inlet),str(CONFIG['geometry']['height_reduction_fraction']),str(CONFIG['full_stenosis_length_m']),str(CONFIG['Umean_m_per_s']),'case_003']
        dump(logs/'command.json',{'command':command,'cwd':str(logs),'wall_timeout':None,'restart':CONFIG['restart'],'source_signature':prepared['signature']})
        print('ONE CY-ONLY TEST: dt=1e-6 s; unchanged case_003 physics/tolerances. Equal-interval diagnostics: 2e-6 s and 0.1 s. Minimum diagnostic endpoint 5 s; original maximum 15 s. No wall timeout.',flush=True)
        state['status']='RUNNING';phase='EXECUTION';save();env=os.environ.copy();env['OMP_NUM_THREADS']='8'
        with (logs/'execution.log').open('x') as log:
            # Exactly one solver invocation; no retries, other models or batch transitions.
            with subprocess.Popen(command,cwd=logs,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
                for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                solver_code=child.wait()
        state['solver_exit_code']=solver_code;state['status']='POSTPROCESSING';save();phase='POSTPROCESS'
        if not (folder/'metrics.json').exists():raise RuntimeError('Solver stopped without a final completed state; inspect logs and first_invalid.csv')
        native=read(folder/'metrics.json');dump(folder/'native_solver_status.json',native)
        storage=compress_final(folder)
        model=analyse(folder,'CY',prepared['signature'],storage,native=native,write=False)
        model.update(production_accepted=False,dataset_row_added=False,solver_exit_code=solver_code,
                     status='PASS_UNCHANGED_MODEL_CHECKS_TEST_ONLY' if model['passed'] else 'FAIL_UNCHANGED_MODEL_CHECKS_TEST_ONLY')
        dump(folder/'metrics.json',model)
        comparison=diagnostics(folder)
        if native['physical_time_s']<5:raise ValueError('Required plateau-regime diagnostic endpoint was not reached')
        state.update(status='PASS_CY_TIMESTEP_TEST_ONLY' if solver_code==0 and model['passed'] else 'FAIL_CY_TIMESTEP_TEST',
                     pipeline_exit_code=0 if solver_code==0 and model['passed'] else 2,
                     simulation_status=native['status'],converged=native['converged'],physical_time_s=native['physical_time_s'],completed_steps=native['steps'],
                     checks=model['checks'],comparison_metrics='comparison_metrics.json',reason='Original acceptance checks retained; no production pair accepted.')
        print('Equal 2-us interval comparison in plateau regime: '+str(comparison.get('plateau_regime_comparison')),flush=True)
    except BaseException as error:
        state.update(status='PIPELINE_ERROR' if phase=='POSTPROCESS' else 'FAILED_EXECUTION_OR_SETUP',pipeline_exit_code=2,solver_exit_code=solver_code,reason=type(error).__name__+': '+str(error),error_phase=phase)
        (folder/'error.log').write_text(traceback.format_exc());print(state['reason'],flush=True)
    finally:
        try:verify(prepared['protected_originals']);state['original_data_and_dataset_unchanged']=True
        except Exception as error:state.update(status='PROTECTED_DATA_CHANGED',pipeline_exit_code=2,reason=str(error))
        save();print('FINAL '+state['status']+'; pipeline_exit_code='+str(state['pipeline_exit_code'])+'; output='+str(folder),flush=True)
    return state['pipeline_exit_code']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-only',action='store_true');ap.add_argument('--run-dir',type=Path);args=ap.parse_args()
    p=preflight()
    if args.check_only:print('OFFLINE CHECK PASS: only case_003 CY, dt halved, physics/ramp/limits preserved, original files hashed, no CFD executed.');return 0
    if not os.environ.get('TMUX'):raise ValueError('Detached tmux required')
    folder=args.run_dir.resolve() if args.run_dir else None
    parent=ROOT/'cases/case_003/cy_half_dt_test'
    if folder is None or folder.parent!=parent or not folder.name.startswith('run_') or not folder.is_dir():raise ValueError('Invalid isolated output directory')
    # Share the existing exclusion locks without modifying any validation artifact.
    with (ROOT/'scripts/.build/run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with Path('/home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock').open('r') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return execute(folder,p)

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('PREPARATION/LOCK FAILURE: '+str(error),flush=True)
        if '--run-dir' in sys.argv:
            try:
                folder=Path(sys.argv[sys.argv.index('--run-dir')+1]).resolve()
                if folder.parent==ROOT/'cases/case_003/cy_half_dt_test' and folder.is_dir():dump(folder/'result.json',{'status':'PREPARATION_OR_LOCK_FAILURE','pipeline_exit_code':2,'reason':str(error),'production_accepted':False,'dataset_row_added':False})
            except Exception:pass
        raise SystemExit(2)
