"""Run only case_001 in tmux: fresh Newtonian, fresh CY, saved-data pair checks."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from common import ROOT,CONFIG,MODELS,read,dump,sha,read_csv
from postprocess import compress_final,analyse
from pair_checks import pair,append_dataset

PREPARATION=ROOT/'config/preparation.json'


def verify(mapping):
    bad=[p for p,h in mapping.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise ValueError('Provenance changed: '+repr(bad))


def preflight():
    p=read(PREPARATION);verify(p['artifacts']);verify(p['protected_validation'])
    if CONFIG['authorized_cases']!=['case_001'] or read(ROOT/'config/authorization.json')['authorized_cases']!=['case_001']:raise ValueError('Authorization changed')
    c=read(ROOT/'cases/case_001/config.json')
    if c['case_id']!='case_001' or c['launch_authorized'] is not True or (c['S_height_reduction'],c['full_stenosis_length_m'],c['Umean_m_per_s'],c['q_m2_per_s'])!=(.4,.006,.01,3e-5):raise ValueError('Trial features changed')
    plan=read_csv(ROOT/'case_plan.csv')
    if len(plan)!=60 or not plan.loc[plan.case_id.ne('case_001'),'status'].eq('PLANNED').all():raise ValueError('Other cases must stay PLANNED')
    dataset=read_csv(ROOT/'dataset.csv')
    if len(dataset):raise ValueError('Dataset already contains an accepted trial; duplicate submission refused')
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    prepared=preflight()
    if args.check_only:
        print('CHECK_ONLY PASS: all 60 planned combinations; only case_001 authorized; exact half-dt/ramp/rheology and seven convergence limits verified.')
        print('Newtonian -> CY -> pair checks. No wall-clock timeout; maximum 15 physical seconds per model is a declared NONCONVERGED failure.')
        print('Only an accepted pair can append dataset.csv. No simulation or GPU query performed.');return 0
    if not os.environ.get('TMUX'):raise ValueError('Execution requires detached tmux through submit_trial.sh')
    case=ROOT/'cases/case_001';state={'status':'RUNNING_TRIAL','case_id':'case_001','provisional':True,'models':{},'pair_checks':'NOT_RUN','dataset_row_added':False}
    with (ROOT/'scripts/.build/run.lock').open('a') as own_lock:
        fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Cooperate with the existing validation launcher without changing any file.
        with Path('/home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock').open('r') as shared_lock:
            fcntl.flock(shared_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            start=time.monotonic();child=None;active=None;phase='PREPARATION'
            try:
                dump(case/'metrics.json',state)
                for folder_name,model in MODELS.items():
                    active=folder_name;phase='EXECUTION';folder=case/folder_name;signature=prepared['model_signatures'][folder_name]
                    if (folder/'metrics.json').is_file():
                        old=read(folder/'metrics.json')
                        if old.get('passed') is True and old.get('provenance_signature')==signature:
                            verify({str(folder/name):h for name,h in old['output_sha256'].items()})
                            state['models'][folder_name]={'status':'REUSED_MATCHING_ACCEPTED_DATASET_MODEL','metrics':old};dump(case/'metrics.json',state);continue
                        raise ValueError('Existing incomplete/nonmatching model files preserved; inspect before a new attempt')
                    if (folder/'final_field.csv').exists() or (folder/'final_field.csv.gz').exists():raise ValueError('Existing final field preserved; overwrite refused')
                    logs=folder/'logs';logs.mkdir(exist_ok=True)
                    command=[str(ROOT/'scripts/.build/solver_gpu'),model,'base',str(ROOT/f'config/inlet_{folder_name}.dat')]
                    dump(logs/'command.json',{'command':command,'cwd':str(logs),'provenance_signature':signature,'wall_timeout':None})
                    state['models'][folder_name]={'status':'RUNNING','command':command};state['status']='RUNNING_'+folder_name.upper();dump(case/'metrics.json',state)
                    print('\nSTART case_001 '+folder_name+'; GPU; dt=2e-6 s; ramp=.131072 s; no wall-clock timeout.',flush=True)
                    env=os.environ.copy();env['OMP_NUM_THREADS']='8';model_start=time.monotonic()
                    with (logs/'execution.log').open('x') as log:
                        child=subprocess.Popen(command,cwd=logs,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                        for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                        code=child.wait()
                    model_wall=time.monotonic()-model_start;child=None
                    native=read(folder/'metrics.json') if (folder/'metrics.json').is_file() else None
                    state['models'][folder_name].update(solver_exit_code=code,solver_wall_s=model_wall,
                        simulation_status=('COMPLETED_CONVERGED' if native and native.get('converged') else 'COMPLETED_NONCONVERGED' if native else 'FAILED_WITHOUT_FINAL_STATE'))
                    dump(case/'metrics.json',state);phase='POSTPROCESS'
                    if (folder/'final_field.csv').exists():
                        storage=compress_final(folder)
                    else:storage=None
                    if not (folder/'metrics.json').exists():raise RuntimeError(f'{folder_name} failed before a completed final state; executable exit {code}; see logs')
                    result=analyse(folder,model,signature,storage);result['launcher_model_wall_s']=model_wall;result['solver_exit_code']=code;dump(folder/'metrics.json',result)
                    state['models'][folder_name]={'status':result['status'],'metrics':result};dump(case/'metrics.json',state)
                    if code!=0 or result['passed'] is not True:raise RuntimeError(folder_name+' failed convergence/acceptance; subsequent work stopped')
                    print('PASS '+folder_name+'; physical t='+str(result['physical_time_s'])+' s',flush=True)
                active=None;phase='PAIR_CHECKS';state['status']='PAIR_CHECKS';dump(case/'metrics.json',state)
                verify(prepared['artifacts'])
                result=pair(case);state['pair_checks']=result
                verify(prepared['protected_validation'])
                phase='APPEND_DATASET';row=append_dataset(case,result);state.update(status='PASS_PROVISIONAL_TRIAL_PAIR',dataset_row_added=True,dataset_row=row,
                    limitations='N100 trial only; grid/domain independence and case_002 through case_060 remain pending/unexecuted.')
                print('PASS provisional case_001 pair; E=%.9g%%; label=%d; dataset.csv row added.'%(result['E_percent'],result['label_non_newtonian_effect_above_10pct']),flush=True)
            except BaseException as error:
                if child is not None and child.poll() is None:child.terminate();child.wait()
                state.update(status='FAILED_TRIAL',error=type(error).__name__+': '+str(error),active_model=active,error_phase=phase)
                if active and not (case/active/'metrics.json').exists():dump(case/active/'metrics.json',{'status':'FAILED_BEFORE_ACCEPTED_FINAL_STATE','passed':False,'reason':str(error)})
                (ROOT/'logs/pipeline_error.log').write_text(traceback.format_exc());print('TRIAL STOP: '+str(error),flush=True)
            finally:
                try:verify(prepared['protected_validation']);state['validation_unchanged_verified']=True
                except Exception as error:state.update(status='PROTECTED_INPUT_CHANGED',protection_error=str(error))
                state['total_pipeline_wall_s']=time.monotonic()-start;dump(case/'metrics.json',state)
                print('Final status: '+state['status'],flush=True)
            return 0 if state['status']=='PASS_PROVISIONAL_TRIAL_PAIR' else 2


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:print('PREPARATION/LOCK FAILURE: '+str(error),flush=True);raise SystemExit(2)
