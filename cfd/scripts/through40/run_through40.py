"""Production continuation cases 017--040 only; accepted cases and case_003 immutable; stop on first failure; no retries."""
import argparse
import csv
import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from common import ROOT,CONFIG,MODELS,read,dump,sha,configure,read_csv,PRESERVED,EXCLUDED
from checks import ALLOWED,preflight,check_case,protect_preserved
from postprocess import analyse,compress_final
from pair_checks import pair,append_dataset


def verify(mapping):
    bad=[path for path,h in mapping.items() if not Path(path).is_file() or sha(path)!=h]
    if bad:raise ValueError('Provenance mismatch: '+repr(bad))


def reuse_model(folder,model,signature):
    metrics=folder/'metrics.json'
    if not metrics.exists():
        if any(folder.iterdir()):raise ValueError('Existing incomplete model files preserved; no automatic retry')
        return None
    old=read(metrics)
    if old.get('passed') is not True or old.get('solver_exit_code')!=0 or old.get('provenance_signature')!=signature:raise ValueError('Existing failed/incomplete/nonmatching result preserved; no automatic retry')
    verify({str(folder/name):h for name,h in old['output_sha256'].items()})
    refreshed=analyse(folder,model,signature,old['storage'],native=old['native_solver'],write=False)
    if refreshed['passed'] is not True:raise ValueError('Saved accepted result failed independent revalidation')
    return old


class BatchFailure(RuntimeError):
    def __init__(self,message,solver_exit_code=None):super().__init__(message);self.solver_exit_code=solver_exit_code


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-only',action='store_true');args=ap.parse_args();prepared=preflight()
    if args.check_only:
        for case_id in ALLOWED:check_case(case_id)
        print('CHECK_ONLY PASS: exactly case_017--case_040; 24 pairs/48 simulations before verified reuse; unchanged limits; no wall-clock timeout.')
        print('dt selected from 2, 1, 0.5 microseconds using actual S/U and the existing design Mach <= .03 rule; .131072 s ramp and 15 s physical cap unchanged.')
        print('All accepted cases preserved; cases 003/016 excluded/pending and hash-protected, no investigation. No CFD/GPU query executed.');return 0
    if not os.environ.get('TMUX'):raise ValueError('Submit only through detached tmux: submit_through40.sh')
    submission=read(ROOT/'config/through40/submission.json');status_path=Path(submission['status_log'])
    state={'status':'STARTING','excluded_pending_cases':list(EXCLUDED),'preserved_accepted_cases':list(PRESERVED),'authorized_cases':list(ALLOWED),'completed_cases':[],'cases':{},'current_case':None,'current_model':None,
           'master_log':submission['master_log'],'status_log':str(status_path),'pipeline_exit_code':None,'solver_exit_code':None,'reason':None}
    with (ROOT/'scripts/.build/run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with Path('/home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock').open('r') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
            started=time.monotonic();child=None;case=None;case_state=None;phase='PREFLIGHT';solver_code=None
            def save():
                state['elapsed_wall_s']=time.monotonic()-started
                dump(status_path,state);dump(ROOT/'config/through40/status.json',state)
            def interrupted(sig,frame):raise BatchFailure('Interrupted by signal '+str(sig),solver_exit_code=128+sig)
            for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
            try:
                save()
                for case_id in ALLOWED:
                    case=None;case_state=None
                    state.update(status='RUNNING',current_case=case_id,current_model=None,solver_exit_code=None);save();phase='CASE_PREFLIGHT';solver_code=None
                    c=check_case(case_id);case=ROOT/'cases'/case_id;signatures=prepared['model_signatures'][case_id];case_start=time.monotonic()
                    print('\nCASE_PREFLIGHT '+case_id+' '+__import__('json').dumps(c['numerical_settings'],sort_keys=True),flush=True)
                    existing_pair=read(case/'metrics.json') if (case/'metrics.json').exists() else None
                    if existing_pair and existing_pair.get('status')=='PASS_BATCH_PAIR':
                        phase='VERIFY_ACCEPTED_PAIR'
                        for name,model in MODELS.items():
                            if reuse_model(case/name,model,signatures[name]) is None:raise ValueError('Accepted pair is missing a model')
                        accepted=pair(case);append_dataset(case,accepted)
                        state['cases'][case_id]={'status':'SKIPPED_VERIFIED_ACCEPTED_PAIR','verification_wall_s':time.monotonic()-case_start}
                        state['completed_cases'].append(case_id);save();print('SKIP verified accepted pair '+case_id,flush=True);continue
                    case_state={'status':'RUNNING_BATCH_CASE','case_id':case_id,'models':{},'pair_checks':'NOT_RUN','dataset_row_added':False}
                    dump(case/'metrics.json',case_state)
                    for name,model in MODELS.items():
                        solver_code=None
                        state['current_model']=name;state['solver_exit_code']=None;phase='VERIFY_OR_EXECUTE_MODEL';save();folder=case/name
                        old=reuse_model(folder,model,signatures[name])
                        if old is not None:
                            case_state['models'][name]={'status':'REUSED_VERIFIED_ACCEPTED_MODEL','metrics':old};dump(case/'metrics.json',case_state)
                            print('REUSE verified '+case_id+' '+name,flush=True);continue
                        logs=folder/'logs';logs.mkdir();command=[str(ROOT/c['solver_path']),model,'base',str(ROOT/c['inlets'][name]['path']),
                            str(c['geometry']['height_reduction_fraction']),str(c['full_stenosis_length_m']),str(c['Umean_m_per_s']),case_id]
                        dump(logs/'command.json',{'command':command,'cwd':str(logs),'provenance_signature':signatures[name],'wall_timeout':None,'numerical_settings':c['numerical_settings'],'authorization':str(ROOT/'config/through40/authorization.json')})
                        case_state['models'][name]={'status':'RUNNING','command':command};dump(case/'metrics.json',case_state)
                        print('START '+case_id+' '+name+' dt='+str(c['dt_s'])+' '+datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
                        phase='EXECUTION';model_start=time.monotonic();env=os.environ.copy();env['OMP_NUM_THREADS']='8'
                        with (logs/'execution.log').open('x') as log:
                            child=subprocess.Popen(command,cwd=logs,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                            for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                            solver_code=child.wait()
                        child=None;model_wall=time.monotonic()-model_start
                        native=read(folder/'metrics.json') if (folder/'metrics.json').exists() else None
                        case_state['models'][name].update(solver_exit_code=solver_code,solver_wall_s=model_wall,
                            simulation_status='COMPLETED_CONVERGED' if native and native.get('converged') else 'NONCONVERGED' if native else 'FAILED_WITHOUT_FINAL_STATE')
                        dump(case/'metrics.json',case_state);state['solver_exit_code']=solver_code;save();phase='POSTPROCESS'
                        storage=compress_final(folder) if (folder/'final_field.csv').exists() else None
                        if native is None:
                            phase='EXECUTION'
                            tail='\n'.join((logs/'execution.log').read_text(errors='replace').splitlines()[-8:])
                            dump(folder/'metrics.json',{'status':'FAILED_SOLVER','passed':False,'solver_exit_code':solver_code,'reason':tail})
                            raise BatchFailure('Solver did not produce a completed final state: '+tail,solver_code)
                        result=analyse(folder,model,signatures[name],storage)
                        result.update(launcher_model_wall_s=model_wall,solver_exit_code=solver_code)
                        if solver_code!=0:result.update(passed=False,status='FAIL_SOLVER_EXIT')
                        result['output_sha256'].update({f'logs/{file}':sha(logs/file) for file in ('execution.log','command.json')})
                        dump(folder/'metrics.json',result)
                        case_state['models'][name]={'status':result['status'],'metrics':result};dump(case/'metrics.json',case_state)
                        if solver_code!=0 or result['passed'] is not True:
                            phase='SOLVER_NONCONVERGENCE_OR_FAILURE' if solver_code!=0 else 'MODEL_ACCEPTANCE'
                            raise BatchFailure('Model failed convergence or unchanged acceptance checks',solver_code)
                        print('PASS '+case_id+' '+name+' solver_wall_s='+str(model_wall),flush=True)
                    state['current_model']=None;phase='PAIR_CHECKS';save()
                    verify(prepared['artifacts']);protect_preserved(prepared)
                    accepted=pair(case);case_state['pair_checks']=accepted;phase='APPEND_DATASET'
                    row=append_dataset(case,accepted)
                    case_state.update(status='PASS_BATCH_PAIR',dataset_row_added=True,dataset_row=row,case_pipeline_wall_s=time.monotonic()-case_start,
                                      verification_status='PROVISIONAL_BATCH_GRID_DOMAIN_INDEPENDENCE_PENDING')
                    dump(case/'metrics.json',case_state)
                    state['cases'][case_id]={'status':'PASS_BATCH_PAIR','case_wall_s':case_state['case_pipeline_wall_s'],'E_percent':accepted['E_percent']}
                    state['completed_cases'].append(case_id);save()
                    print('ACCEPTED '+case_id+' E='+str(accepted['E_percent'])+'%; dataset row saved.',flush=True)
                state.update(status='COMPLETED',current_case=None,current_model=None,pipeline_exit_code=0,reason='All 24 requested pairs accepted or verified/reused.')
            except BaseException as error:
                if child is not None and child.poll() is None:child.terminate();solver_code=child.wait()
                reason=type(error).__name__+': '+str(error)
                state.update(status='FAILED',pipeline_exit_code=2,reason=reason,error_phase=phase,
                             solver_exit_code=getattr(error,'solver_exit_code',None) if getattr(error,'solver_exit_code',None) is not None else solver_code)
                if case_state is not None:
                    case_state.update(status='FAILED_BATCH_CASE',reason=reason,error_phase=phase,solver_exit_code=state['solver_exit_code'])
                    dump(case/'metrics.json',case_state)
                (status_path.with_suffix('.error.log')).write_text(traceback.format_exc())
                print('BATCH STOP '+str(state['current_case'])+' '+str(state['current_model'])+' phase='+phase+' solver_exit='+str(state['solver_exit_code'])+' reason='+reason,flush=True)
            finally:
                try:protect_preserved(prepared);state['accepted_and_pending_cases_unchanged']=True
                except Exception as error:state.update(status='FAILED',pipeline_exit_code=2,reason='Protected accepted data changed: '+str(error))
                save();print('FINAL BATCH STATUS: '+state['status']+'; pipeline_exit_code='+str(state['pipeline_exit_code'])+'; accepted='+str(len(state['completed_cases']))+'/24',flush=True)
            return state['pipeline_exit_code']


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('BATCH PREPARATION/LOCK FAILURE: '+type(error).__name__+': '+str(error),flush=True)
        try:
            if '--check-only' not in sys.argv and os.environ.get('TMUX'):
                sub=read(ROOT/'config/through40/submission.json');dump(Path(sub['status_log']),{'status':'FAILED','pipeline_exit_code':2,'solver_exit_code':None,'reason':str(error),'error_phase':'PREPARATION_OR_LOCK'});dump(ROOT/'config/through40/status.json',read(Path(sub['status_log'])))
        except Exception:pass
        raise SystemExit(2)
