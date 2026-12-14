"""Offline classification checks on immutable saved results and adverse fixtures; no CFD."""
import copy
import json
import numpy as np
from common import ROOT,CONFIG,read,read_csv,sha,dump
from postprocess import analyse
from review_policy import decide,classify,PolicyFailure,ADJACENT
from pair_checks import append_dataset
from checks import check_case


def main():
    outcomes=[];baseline=None;accepted=None
    dataset_before=sha(ROOT/'dataset.csv')
    for cid,expected in [('case_019','ACCEPTED'),('case_020','PENDING_REVIEW')]:
        folder=ROOT/'cases'/cid/'carreau_yasuda';old=read(folder/'metrics.json');config=read(ROOT/'cases'/cid/'execution_config.json')
        protected={p:sha(p) for p in folder.rglob('*') if p.is_file()}
        CONFIG.clear();CONFIG.update(config)
        result=analyse(folder,'CY',old['provenance_signature'],old['storage'],native=old['native_solver'],write=False);result['verification_complete']=True
        classified=classify(folder,config,result,old['solver_exit_code'])
        assert classified['classification']==expected
        h=read_csv(folder/'convergence.csv');fixture=(result,config,old['solver_exit_code'],h,old['native_solver']['status'],False)
        if expected=='PENDING_REVIEW':baseline=fixture
        else:accepted=fixture
        for p,digest in protected.items():assert sha(p)==digest
        outcomes.append('saved_'+cid+'_'+expected)
    def reject(name,change):
        result,config,code,h,terminal,invalid=copy.deepcopy(baseline)
        result,config,code,h,terminal,invalid=change(result,config,code,h,terminal,invalid)
        try:decide(result,config,code,h,terminal,invalid)
        except Exception:outcomes.append(name);return
        raise AssertionError('Unsafe pending promotion: '+name)
    for code in [1,139,-9]:reject('reject_exit_'+str(code),lambda r,c,e,h,t,i,code=code:(r,c,code,h,t,i))
    reject('reject_missing_verification',lambda r,c,e,h,t,i:({**r,'verification_complete':False},c,e,h,t,i))
    reject('reject_invalid_field_artifact',lambda r,c,e,h,t,i:(r,c,e,h,t,True))
    reject('reject_missing_terminal_marker',lambda r,c,e,h,t,i:(r,c,e,h,'CUDA failure',i))
    reject('reject_unverified_storage',lambda r,c,e,h,t,i:({**r,'storage':None},c,e,h,t,i))
    def bad_status(r,c,e,h,t,i):r['native_solver']['status']='STOPPED_INVALID_OR_SETUP_FAILURE';return r,c,e,h,'STOPPED_INVALID_OR_SETUP_FAILURE',i
    reject('reject_wrong_native_status',bad_status)
    def short(r,c,e,h,t,i):r['native_solver']['physical_time_s']-=.1;return r,c,e,h,t,i
    reject('reject_short_physical_duration',short)
    for key in ['mass_imbalance','inlet_flow','inlet_development','same_collision_law','poststream_law','Mach','density','positive_pressure_drop']:
        def change(r,c,e,h,t,i,key=key):r['checks'][key]=False;return r,c,e,h,t,i
        reject('reject_'+key,change)
    for key in ['velocity_relative_L2_change','WSS_relative_L2_change','pressure_drop_relative_change','viscosity_relative_L2_change','poststream_law_residual_over_mu0','same_phase_law_max_abs_Pa_s']:
        def change(r,c,e,h,t,i,key=key):h.loc[h.index[-3],key]=1.;return r,c,e,h,t,i
        reject('reject_other_window_failure_'+key,change)
    def missing(r,c,e,h,t,i):del r['checks']['density'];return r,c,e,h,t,i
    reject('reject_missing_required_check',missing)
    def nonfinite(r,c,e,h,t,i):h.loc[h.index[-2],ADJACENT]=np.nan;return r,c,e,h,t,i
    reject('reject_nonfinite_history',nonfinite)
    def no_adj_failure(r,c,e,h,t,i):h.loc[h.index[-5:],ADJACENT]=1e-9;r['native_solver'][ADJACENT]=1e-9;return r,c,e,h,t,i
    reject('reject_no_adjacent_failure',no_adj_failure)
    # Boundary equality fails the unchanged strict (<) numerical threshold.
    r,c,e,h,t,i=copy.deepcopy(baseline);h.loc[h.index[-5:],ADJACENT]=1e-7;r['native_solver'][ADJACENT]=1e-7
    assert decide(r,c,e,h,t,i)['classification']=='PENDING_REVIEW';outcomes.append('unchanged_strict_threshold_equality')
    try:append_dataset(ROOT/'cases/case_021',{'passed':False})
    except ValueError:outcomes.append('pending_cannot_append_dataset')
    else:raise AssertionError('Pending pair reached dataset append')
    for cid in ['case_003','case_016','case_020','case_051']:
        try:check_case(cid)
        except ValueError:outcomes.append('scope_refuses_'+cid)
        else:raise AssertionError('Launch guard accepted '+cid)
    # Exercise the coordinator branches entirely in memory: no subprocess or file I/O.
    import run_through50 as coordinator
    from unittest.mock import patch
    from pathlib import Path
    def exercise(pending=False,broken_pair=False):
        writes=[];appends=[];pending_records=[]
        state={'accepted_cases':[],'pending_review_cases':[],'processed_cases':[],'cases':{}}
        good={'execution_classification':'ACCEPTED','status':'PASS_MODEL','passed':True,'pending_evidence':None}
        waiting={'execution_classification':'PENDING_REVIEW','status':'PENDING_REVIEW_MODEL','passed':False,'pending_evidence':{'failed_value':2e-7,'threshold':1e-7}}
        results={'newtonian':good,'carreau_yasuda':waiting if pending else good}
        def pair_stub(case,require_accepted=True):
            if broken_pair:raise ValueError('Deliberate mismatched pair fixture')
            assert require_accepted is (not pending)
            return {'passed':not pending,'evidence_checks_passed':True,'E_percent':12.}
        with patch.multiple(coordinator,pair=pair_stub,dump=lambda p,v:writes.append((p,v)),append_dataset=lambda *args:appends.append(args) or {},read_rows=lambda:[],record_case=lambda *args:pending_records.append(args)):
            try:coordinator.finish_pair(Path('/in_memory/case_021'),results,state,coordinator.time.monotonic())
            except ValueError:
                assert broken_pair and not appends and not pending_records and not state['processed_cases'];return
        assert not broken_pair and state['processed_cases']==['case_021']
        if pending:assert not appends and len(pending_records)==1 and state['pending_review_cases']==['case_021'] and not state['accepted_cases']
        else:assert len(appends)==1 and not pending_records and state['accepted_cases']==['case_021']
    exercise(False);outcomes.append('accepted_pair_appends_once')
    exercise(True);outcomes.append('pending_pair_continues_without_training_row')
    exercise(False,True);outcomes.append('accepted_pair_failure_stops')
    exercise(True,True);outcomes.append('pending_pair_failure_stops')
    assert sha(ROOT/'dataset.csv')==dataset_before
    result={'status':'PASS_OFFLINE_POLICY_CHECKS','checks':outcomes,'count':len(outcomes),'CFD_executed':False,'saved_results_unchanged':True,'dataset_unchanged':True}
    dump(ROOT/'logs/through50/policy_tests.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
