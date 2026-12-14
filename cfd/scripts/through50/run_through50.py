"""Cases 021--050 only: accepted, explicitly pending review, or stop. No retries."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT,MODELS,PRESERVED,EXCLUDED,read,dump,sha
from checks import ALLOWED,preflight,check_case,protect_preserved,verify
from postprocess import analyse,compress_final
from review_policy import classify,PolicyFailure
from pending_index import record_case,read_rows
from pair_checks import pair,append_dataset

class BatchFailure(RuntimeError):
    def __init__(self,message,solver_exit_code=None):super().__init__(message);self.solver_exit_code=solver_exit_code


def validated_result(folder,model,signature,storage,native,code):
    result=analyse(folder,model,signature,storage,native=native,write=False)
    result.update(verification_complete=True,solver_exit_code=code)
    classified=classify(folder,check_case(result_case_id(folder)),result,code)
    result.update(execution_classification=classified['classification'],pending_evidence=classified['pending_evidence'])
    if classified['classification']=='PENDING_REVIEW':result.update(status='PENDING_REVIEW_MODEL',passed=False)
    result['output_sha256'].update({name:sha(folder/name) for name in ('logs/execution.log','logs/command.json','native_solver_status.json')})
    return result


def result_case_id(folder):
    cid=Path(folder).parent.name
    if cid not in ALLOWED:raise ValueError('Output path outside authorized cases')
    return cid


def reuse_model(folder,model,signature):
    path=folder/'metrics.json'
    if not path.exists():
        if any(folder.iterdir()):raise ValueError('Incomplete existing output preserved; no retry: '+str(folder))
        return None
    old=read(path)
    if old.get('provenance_signature')!=signature:raise ValueError('Existing model provenance/configuration differs')
    if old.get('execution_classification') not in ('ACCEPTED','PENDING_REVIEW'):raise ValueError('Existing failed/unknown result preserved; no automatic retry')
    verify({str(folder/name):h for name,h in old['output_sha256'].items()})
    native=read(folder/'native_solver_status.json')
    if native!=old['native_solver']:raise ValueError('Original native solver status changed')
    refreshed=validated_result(folder,model,signature,old['storage'],native,old['solver_exit_code'])
    if refreshed['execution_classification']!=old['execution_classification']:raise ValueError('Saved classification no longer supported')
    return old


def finish_pair(case,results,state,started,existing=None):
    pending=any(m['execution_classification']=='PENDING_REVIEW' for m in results.values())
    evidence=pair(case,require_accepted=not pending)
    if evidence.get('evidence_checks_passed') is not True:raise BatchFailure('Pair evidence checks failed')
    if pending:
        if evidence['passed'] is not False:raise BatchFailure('Pending pair was incorrectly accepted')
        outcome={'status':'PENDING_REVIEW','case_id':case.name,'models':{name:{'status':m['status'],'metrics':m} for name,m in results.items()},
                 'pair_checks':evidence,'dataset_row_added':False,'pending_models':{name:m['pending_evidence'] for name,m in results.items() if m['execution_classification']=='PENDING_REVIEW'},
                 'case_pipeline_wall_s':time.monotonic()-started,'reason':'Only adjacent-step viscosity blocks convergence at declared physical cap; original NONCONVERGED solver status preserved. Review is not acceptance.'}
        if existing is None:dump(case/'metrics.json',outcome)
        elif existing.get('status')!='PENDING_REVIEW':raise BatchFailure('Existing final case classification differs')
        record_case(case.name,results)
        state['pending_review_cases'].append(case.name)
        print('PENDING_REVIEW '+case.name+'; excluded from dataset.csv; '+str(outcome['pending_models']),flush=True)
    else:
        if evidence['passed'] is not True or not all(m['passed'] is True for m in results.values()):raise BatchFailure('Accepted pair lacks passing models/checks')
        if any(row['case_id']==case.name for row in read_rows()):raise BatchFailure('A pending-index case cannot enter dataset.csv')
        outcome={'status':'PASS_BATCH_PAIR','case_id':case.name,'models':{name:{'status':m['status'],'metrics':m} for name,m in results.items()},
                 'pair_checks':evidence,'dataset_row_added':False,'case_pipeline_wall_s':time.monotonic()-started,
                 'verification_status':'PROVISIONAL_BATCH_GRID_DOMAIN_INDEPENDENCE_PENDING'}
        if existing is None:dump(case/'metrics.json',outcome)
        elif existing.get('status')!='PASS_BATCH_PAIR':raise BatchFailure('Existing final case classification differs')
        row=append_dataset(case,evidence)
        if existing is None:outcome.update(dataset_row_added=True,dataset_row=row);dump(case/'metrics.json',outcome)
        state['accepted_cases'].append(case.name)
        print('ACCEPTED '+case.name+' E='+str(evidence['E_percent'])+'%; one accepted row recorded.',flush=True)
    state['processed_cases'].append(case.name)
    state['cases'][case.name]={'status':outcome['status'],'case_wall_s':outcome['case_pipeline_wall_s'],'E_percent':evidence['E_percent'],'pending_models':outcome.get('pending_models',{}),'reused':existing is not None}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-only',action='store_true');args=ap.parse_args();prepared=preflight()
    if args.check_only:
        print('CHECK_ONLY PASS: exactly cases 021--050, 30 pairs/60 simulations before verified reuse. No CFD executed.')
        print('N100; original thresholds, physical startup .131072 s and 15 s cap; no wall timeout. Strict pending classifier and mandatory pair evidence; original solver status retained.')
        return 0
    if not os.environ.get('TMUX'):raise ValueError('Use detached submit_through50.sh')
    sub=read(ROOT/'config/through50/submission.json');status_path=Path(sub['status_log'])
    state={'status':'STARTING','authorized_cases':list(ALLOWED),'excluded_pending_cases':list(EXCLUDED),'preserved_accepted_cases':list(PRESERVED),
           'accepted_cases':[],'pending_review_cases':[],'processed_cases':[],'cases':{},'current_case':None,'current_model':None,'master_log':sub['master_log'],
           'pending_index':str(ROOT/'pending_review.csv'),'pipeline_exit_code':None,'solver_exit_code':None,'reason':None}
    with (ROOT/'scripts/.build/run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with Path('/home/exouser/project/validation/stenosis_pilot/gpu_steady_pilot/build/execution.lock').open('r') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
            started=time.monotonic();child=None;case=None;case_state=None;phase='PREFLIGHT';solver_code=None
            def save():
                state['elapsed_wall_s']=time.monotonic()-started;dump(status_path,state);dump(ROOT/'config/through50/status.json',state)
            def interrupted(sig,frame):raise BatchFailure('Interrupted by signal '+str(sig),128+sig)
            for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,interrupted)
            try:
                save()
                for cid in ALLOWED:
                    case_state=None;case=None;solver_code=None;state.update(status='RUNNING',current_case=cid,current_model=None,solver_exit_code=None);phase='CASE_PREFLIGHT';save()
                    c=check_case(cid);case=ROOT/'cases'/cid;signatures=prepared['model_signatures'][cid];case_start=time.monotonic();results={}
                    print('CASE_PREFLIGHT '+cid+' '+str(c['numerical_settings']),flush=True)
                    existing=read(case/'metrics.json') if (case/'metrics.json').exists() else None
                    if existing:
                        if existing.get('status') not in ('PASS_BATCH_PAIR','PENDING_REVIEW'):raise BatchFailure('Existing failed/incomplete case preserved; no retry')
                        phase='VERIFY_COMPLETED_CASE'
                        for name,model in MODELS.items():
                            result=reuse_model(case/name,model,signatures[name])
                            if result is None:raise BatchFailure('Final case is missing completed model evidence')
                            results[name]=result
                        finish_pair(case,results,state,case_start,existing);save();continue
                    case_state={'status':'RUNNING_BATCH_CASE','case_id':cid,'models':{},'pair_checks':'NOT_RUN','dataset_row_added':False};dump(case/'metrics.json',case_state)
                    for name,model in MODELS.items():
                        state['current_model']=name;state['solver_exit_code']=None;solver_code=None;phase='VERIFY_OR_EXECUTE_MODEL';save();folder=case/name
                        result=reuse_model(folder,model,signatures[name])
                        if result is None:
                            logs=folder/'logs';logs.mkdir();command=[str(ROOT/c['solver_path']),model,'base',str(ROOT/c['inlets'][name]['path']),str(c['geometry']['height_reduction_fraction']),str(c['full_stenosis_length_m']),str(c['Umean_m_per_s']),cid]
                            dump(logs/'command.json',{'command':command,'cwd':str(logs),'provenance_signature':signatures[name],'wall_timeout':None,'numerical_settings':c['numerical_settings'],'authorization':str(ROOT/'config/through50/authorization.json')})
                            print('START '+cid+' '+name+' '+datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True);phase='EXECUTION';model_start=time.monotonic()
                            case_state['models'][name]={'status':'RUNNING','command':command};dump(case/'metrics.json',case_state)
                            env=os.environ.copy();env['OMP_NUM_THREADS']='8'
                            with (logs/'execution.log').open('x') as log:
                                child=subprocess.Popen(command,cwd=logs,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                                for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                                solver_code=child.wait()
                            child=None;state['solver_exit_code']=solver_code;phase='POSTPROCESS';save()
                            if not (folder/'metrics.json').exists():raise BatchFailure('Solver produced no terminal metrics; inspect execution/failure logs',solver_code)
                            native=read(folder/'metrics.json');dump(folder/'native_solver_status.json',native)
                            storage=compress_final(folder) if (folder/'final_field.csv').exists() else None
                            try:result=validated_result(folder,model,signatures[name],storage,native,solver_code)
                            except Exception as error:
                                dump(folder/'classification_failure.json',{'classification':'STOP_BATCH','solver_exit_code':solver_code,'original_solver_status':native.get('status'),'reason':type(error).__name__+': '+str(error)})
                                raise BatchFailure('Model evidence/policy failure: '+str(error),solver_code)
                            result['launcher_model_wall_s']=time.monotonic()-model_start;dump(folder/'metrics.json',result)
                        results[name]=result;case_state['models'][name]={'status':result['status'],'metrics':result};dump(case/'metrics.json',case_state)
                        print(result['execution_classification']+' MODEL '+cid+' '+name+' solver_exit='+str(result['solver_exit_code']),flush=True)
                    state['current_model']=None;phase='PAIR_CHECKS';verify(prepared['artifacts']);protect_preserved(prepared)
                    finish_pair(case,results,state,case_start);save()
                state.update(status='COMPLETED_WITH_PENDING_REVIEW' if state['pending_review_cases'] else 'COMPLETED',current_case=None,current_model=None,pipeline_exit_code=0,
                             reason='All 30 cases processed under explicit accepted/pending policy; pending cases excluded from accepted training data.')
            except BaseException as error:
                if child is not None and child.poll() is None:child.terminate();solver_code=child.wait()
                reason=type(error).__name__+': '+str(error);state.update(status='FAILED',pipeline_exit_code=2,solver_exit_code=getattr(error,'solver_exit_code',None) or solver_code,reason=reason,error_phase=phase)
                if case_state is not None:case_state.update(status='FAILED_BATCH_CASE',reason=reason,error_phase=phase,solver_exit_code=state['solver_exit_code']);dump(case/'metrics.json',case_state)
                status_path.with_suffix('.error.log').write_text(traceback.format_exc());print('STOP BATCH '+str(state['current_case'])+' '+str(state['current_model'])+' '+reason,flush=True)
            finally:
                try:protect_preserved(prepared);state['accepted_and_historical_pending_unchanged']=True
                except Exception as error:state.update(status='FAILED',pipeline_exit_code=2,reason='Preservation check failed: '+str(error))
                save();print('FINAL '+state['status']+' processed='+str(len(state['processed_cases']))+'/30 accepted='+str(len(state['accepted_cases']))+' pending_review='+str(len(state['pending_review_cases']))+' pipeline_exit_code='+str(state['pipeline_exit_code']),flush=True)
            return state['pipeline_exit_code']

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('PREPARATION/LOCK FAILURE: '+str(error),flush=True)
        if '--check-only' not in sys.argv:
            try:
                sub=read(ROOT/'config/through50/submission.json');s={'status':'FAILED','pipeline_exit_code':2,'reason':str(error),'error_phase':'PREPARATION_OR_LOCK'};dump(Path(sub['status_log']),s);dump(ROOT/'config/through50/status.json',s)
            except Exception:pass
        raise SystemExit(2)
