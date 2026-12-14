"""Explicit terminal classification; no tolerance or solver-status changes."""
from pathlib import Path
import numpy as np
from common import CONFIG,LIMITS,read_csv

ADJACENT='single_step_viscosity_relative_L2_change'
REQUIRED_CHECKS={'five_consecutive_temporal_checks','positive_pressure_drop','mass_imbalance','inlet_flow','inlet_development','same_collision_law','poststream_law','Mach','density'}

class PolicyFailure(RuntimeError):pass


def decide(result,config,exit_code,history,terminal_line,has_failure_artifact=False):
    """Only call with independently verified complete results from postprocess.analyse."""
    if result.get('verification_complete') is not True or result.get('actual_GPU_execution_confirmed') is not True:raise PolicyFailure('Missing complete-field/numerical/GPU verification')
    if result.get('storage',{}).get('lossless_verified') is not True:raise PolicyFailure('Missing verified raw field storage')
    checks=result.get('checks',{})
    if set(checks)!=REQUIRED_CHECKS:raise PolicyFailure('Missing or unexpected required model-check evidence')
    if has_failure_artifact:raise PolicyFailure('Invalid-field/setup/crash artifact exists')
    n=result['native_solver']
    if len(history)<5 or not np.isfinite(history.to_numpy()).all():raise PolicyFailure('Incomplete/nonfinite convergence history')
    if n.get('completed_states_checked')!=n.get('steps',-2)+1:raise PolicyFailure('Incomplete completed-state safety checks')
    if not (0<n['steps']<=config['maximum_steps']):raise PolicyFailure('Completed steps outside declared solver bounds')
    if result.get('completed_steps')!=n.get('steps') or not np.isclose(result.get('physical_time_s'),n.get('physical_time_s'),rtol=0,atol=1e-13):raise PolicyFailure('Final model/native state metadata disagree')
    if not np.isclose(n['steps']*config['dt_s'],n['physical_time_s'],rtol=0,atol=1e-13):raise PolicyFailure('Physical time does not match completed steps')
    if int(history.step.iloc[-1])!=n['steps']:raise PolicyFailure('Final history/native steps differ')
    for key in LIMITS:
        if not np.isfinite(n[key]) or not np.isclose(n[key],history[key].iloc[-1],rtol=1e-13,atol=1e-15):raise PolicyFailure('Native/final metric mismatch: '+key)
    if n['consecutive_checks']!=int(history.consecutive_checks.iloc[-1]):raise PolicyFailure('Native/final convergence counter mismatch')
    if terminal_line!=n.get('status'):raise PolicyFailure('Missing exact executable terminal marker')
    if exit_code==0:
        if n['status']!='CONVERGED_TEMPORAL_CHECKS' or n['converged'] is not True or n['consecutive_checks']<5 or result.get('passed') is not True or not all(v is True for v in checks.values()):raise PolicyFailure('Exit zero without all accepted model evidence')
        tail=history.tail(config['required_consecutive_checks'])
        if len(tail)!=5 or tail.step.iloc[0]-config['monitor_steps']<config['ramp_steps'] or not np.all(np.diff(tail.step)==config['monitor_steps']):raise PolicyFailure('Incomplete accepted convergence window')
        if not all((tail[k]<v).all() for k,v in LIMITS.items()):raise PolicyFailure('Accepted final window violates a numerical criterion')
        return {'classification':'ACCEPTED','pending_evidence':None}
    # Exit 2 alone is never a pending waiver: every condition below is mandatory.
    if exit_code!=2:raise PolicyFailure('Unexpected/nonconvergence-incompatible solver exit: '+str(exit_code))
    if n['status']!='NONCONVERGED_MAX_PHYSICAL_TIME' or n['converged'] is not False or result.get('passed') is not False:raise PolicyFailure('Nonzero exit is not the declared time-limit nonconvergence')
    if n['steps']!=config['maximum_steps'] or not np.isclose(n['physical_time_s'],config['maximum_time_s'],rtol=0,atol=1e-13):raise PolicyFailure('Did not complete declared maximum physical time')
    failed={k for k,v in checks.items() if v is not True}
    if failed!={'five_consecutive_temporal_checks'}:raise PolicyFailure('Another required physical/model check failed: '+repr(sorted(failed)))
    tail=history.tail(config['required_consecutive_checks'])
    if len(tail)!=5 or tail.step.iloc[0]-config['monitor_steps']<config['ramp_steps']:raise PolicyFailure('Insufficient eligible final convergence checks')
    if not np.all(np.diff(tail.step)==config['monitor_steps']):raise PolicyFailure('Final check spacing differs')
    other=[k for k in LIMITS if k!=ADJACENT]
    bad=[k for k in other if not (tail[k]<LIMITS[k]).all()]
    if bad:raise PolicyFailure('Other convergence failure in final five checks: '+repr(bad))
    failures=tail.loc[tail[ADJACENT]>=LIMITS[ADJACENT]]
    if failures.empty or n['consecutive_checks']>=5:raise PolicyFailure('Adjacent-step viscosity does not explain nonconvergence')
    peak=failures.loc[failures[ADJACENT].idxmax()]
    evidence={'failed_metric':ADJACENT,'failed_value':float(peak[ADJACENT]),'threshold':LIMITS[ADJACENT],
              'failed_time_s':float(peak.time_s),'failed_check_times_s':[float(v) for v in failures.time_s],
              'final_value':float(tail[ADJACENT].iloc[-1]),'other_final_five_checks_passed':True,
              'normalization':'L2(mu_now-mu_previous_step)/L2(mu_now), active materials 1/3/4',
              'original_solver_status':n['status'],'solver_exit_code':exit_code,'physical_time_s':n['physical_time_s']}
    return {'classification':'PENDING_REVIEW','pending_evidence':evidence}


def classify(folder,config,result,exit_code):
    folder=Path(folder)
    lines=[line.strip() for line in (folder/'logs/execution.log').read_text().splitlines() if line.strip()]
    invalid=any((folder/name).exists() for name in ('logs/failure.json','logs/first_invalid.csv','logs/error.log','failure.json'))
    value=decide(result,config,exit_code,read_csv(folder/'convergence.csv'),lines[-1] if lines else '',invalid)
    if value['pending_evidence'] is not None:value['pending_evidence']['output_path']=str(folder)
    return value
