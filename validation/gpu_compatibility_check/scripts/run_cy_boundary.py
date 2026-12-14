"""Track pressure reconstruction and the next step; retain completed/interior checks."""
from pathlib import Path
import datetime,fcntl,hashlib,json,subprocess,time,sys,math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];BUILD=ROOT/'build/cy_boundary';ALT=ROOT/'alternative_openlb/build'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)) and not math.isfinite(value):return 'NaN' if math.isnan(value) else ('+Inf' if value>0 else '-Inf')
    return value

def main():
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=ROOT/'output'/('cy_boundary_run_'+stamp);out.mkdir(parents=True,exist_ok=False)
    result={'status':'RUNNING','physics_changed':False,'method_fix_applied':False,'diagnostic_scope_corrected':True,'double_precision':True,'stages':[],'baseline':{},'diagnostics':{},'compatibility_success':False,'full_flow_verification':False,'limitations':['Diagnostics synchronize CUDA before/after each phase. Unchanged baselines are also run to detect instrumentation-sensitive behavior.','Streaming is split only for this one-block, nonperiodic, statistics-disabled case using the inspected public phase sequence.','Shear and stored omega are stage-labelled; same-time constitutive agreement is not assumed after collision/streaming.']}
    def save():
        (out/'result.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')
    def run(label,exe):
        d=out/label;d.mkdir();stage={'name':label,'command':[str(exe)],'cwd':str(d),'timeout_s':120};result['stages'].append(stage);save();start=time.perf_counter()
        print('Stage:',label,flush=True)
        with (out/(label+'.log')).open('w') as log:
            code=subprocess.run(['timeout','--signal=TERM','--kill-after=5s','120',str(exe)],cwd=d,stdout=log,stderr=subprocess.STDOUT).returncode
        stage.update(exit_code=code,wall_s=time.perf_counter()-start);save();return d,code
    def table(path):
        columns=pd.read_csv(path,nrows=0).columns
        return pd.read_csv(path,converters={c:float for c in columns if c not in ('phase',)})
    def compare(a,b,with_diagnostics=False):
        if not np.array_equal(a[['ix','iy']].to_numpy(),b[['ix','iy']].to_numpy()):raise RuntimeError('Coordinate/row mismatch')
        av=a[['ux_m_per_s','uy_m_per_s']].to_numpy();bv=b[['ux_m_per_s','uy_m_per_s']].to_numpy();den=np.linalg.norm(av)
        if den<=1e-15:raise RuntimeError('Zero flow cannot establish compatibility')
        d={'velocity_relative_L2':float(np.linalg.norm(av-bv)/den),'velocity_max_absolute_m_s':float(abs(av-bv).max()),'density_max_absolute_lattice':float(abs(a.rho_lattice-b.rho_lattice).max()),'viscosity_max_absolute_Pa_s':float(abs(a.mu_Pa_s-b.mu_Pa_s).max())}
        if with_diagnostics:
            d.update(omega_max_absolute=float(abs(a.omega-b.omega).max()),shear_rate_max_absolute_s_1=float(abs(a.shear_rate_s_1-b.shear_rate_s_1).max()))
        d['passed']=all(value<=criteria['CPU_GPU_criteria'][key] for key,value in d.items())
        return d
    try:
        with (BUILD/'execution.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prep=json.loads((BUILD/'preparation.json').read_text());criteria=json.loads((BUILD/'criteria.json').read_text())
            for p,digest in prep['executable_source_hashes'].items():
                if not Path(p).is_file() or sha(p)!=digest:raise RuntimeError('Prepared artifact changed: '+p)
            (out/'criteria.json').write_bytes((BUILD/'criteria.json').read_bytes())
            (out/'source_inspection.json').write_bytes((BUILD/'source_inspection.json').read_bytes())
            baseline={};instrumented={}
            # Expected NaNs are diagnostic evidence, so both backends are tested
            # even if one stops at its first invalid cell. No later long run.
            for backend in ('cpu','gpu'):
                d,code=run('baseline_'+backend,ALT/('channel_'+backend))
                info={'exit_code':code,'finite':False}
                if code==0 and (d/'field.csv').exists():
                    data=table(d/'field.csv');info['finite']=bool(np.isfinite(data).all().all());info['rows']=len(data)
                    if info['finite']:baseline[backend]=data
                    else:info['nonfinite_values']=int((~np.isfinite(data.select_dtypes('number'))).sum().sum())
                if backend=='gpu' and 'GPU_BLOCK_ALLOCATION_CONFIRMED' not in (out/('baseline_'+backend+'.log')).read_text():info['GPU_backend_confirmed']=False
                else:info['GPU_backend_confirmed']=backend=='gpu'
                result['baseline'][backend]=info;save()
            for backend in ('cpu','gpu'):
                d,code=run('diagnostic_'+backend,BUILD/('boundary_'+backend))
                status=json.loads((d/'diagnostic_status.json').read_text()) if (d/'diagnostic_status.json').exists() else {'status':'ERROR_OR_TIMEOUT','exit_code':code}
                status['exit_code']=code
                if (d/'first_invalid.csv').exists():
                    cell=table(d/'first_invalid.csv').iloc[0].to_dict();status['first_invalid_cell']=cell
                    reasons=[key+' is nonfinite' for key,value in cell.items() if isinstance(value,(float,np.floating)) and not math.isfinite(value)]
                    for key in ('rho_lattice','raw_rho_lattice'):
                        if math.isfinite(cell[key]) and cell[key]<=0:reasons.append(key+' <= 0')
                    if math.isfinite(cell['omega']) and not 0<cell['omega']<2:reasons.append('OMEGA outside (0,2)')
                    if math.isfinite(cell['mu_Pa_s']) and not .0035-1e-12<=cell['mu_Pa_s']<=.16+1e-12:reasons.append('Viscosity outside unchanged CY range')
                    status['invalid_reasons']=reasons
                if code==0 and status['status']=='FINITE':
                    data=table(d/'final_compact.csv')
                    if not np.isfinite(data.select_dtypes('number')).all().all():raise RuntimeError('Nonfinite diagnostic data despite finite status')
                    instrumented[backend]=data
                if backend=='gpu':
                    status['GPU_backend_confirmed']='GPU_BLOCK_ALLOCATION_CONFIRMED' in (out/('diagnostic_'+backend+'.log')).read_text()
                    if not status['GPU_backend_confirmed']:raise RuntimeError('Diagnostic GPU block not confirmed; CPU fallback refused')
                if (d/'boundary_trace.csv').exists():
                    trace=table(d/'boundary_trace.csv')
                    watch=trace[(trace.ix==0)&(trace.iy==1)]
                    status['watched_pressure_cell_trace']=watch.to_dict(orient='records')
                    def point(step,phase):
                        selected=watch[(watch.step==step)&(watch.phase==phase)]
                        return selected.iloc[0].to_dict() if len(selected) else None
                    before=point(37,'after_stream_before_boundaries');after=point(37,'after_boundaries')
                    status['step37_raw_density_repaired_by_reconstruction']=(bool(before['raw_rho_lattice']<=0 and math.isfinite(after['raw_rho_lattice']) and after['raw_rho_lattice']>0) if before is not None and after is not None else None)
                    status['step38_completed_state_captured']=point(38,'after_boundaries') is not None
                    status['later_stage_note']='Absent rows were not executed after a strict invalid-state stop; they are not inferred.'
                if (d/'check_scope.csv').exists():
                    checks=pd.read_csv(d/'check_scope.csv')
                    completed=checks.dropna(subset=['hydrodynamic_limits_passed'])
                    violations=completed[completed.hydrodynamic_limits_passed==0]
                    status['completed_hydrodynamic_limits_passed']=bool(len(violations)==0)
                    status['first_completed_hydrodynamic_violation']=(violations.iloc[0].to_dict() if len(violations) else None)
                result['diagnostics'][backend]=clean(status);save()
                if 'first_invalid_cell' in status:print(backend,'first invalid:',status['step'],status['phase'],status['first_invalid_cell']['x_m'],status['first_invalid_cell']['y_m'],flush=True)
            if len(instrumented)==2:
                result['instrumented_CPU_GPU_comparison']=compare(instrumented['cpu'],instrumented['gpu'],True)
                if len(baseline)==2:
                    result['baseline_CPU_GPU_comparison']=compare(baseline['cpu'],baseline['gpu'])
                    result['diagnostic_vs_baseline']={b:compare(baseline[b],instrumented[b]) for b in ('cpu','gpu')}
                    passed=result['instrumented_CPU_GPU_comparison']['passed'] and result['baseline_CPU_GPU_comparison']['passed'] and all(v['passed'] for v in result['diagnostic_vs_baseline'].values())
                    result.update(status='PASS_COMPATIBILITY_ONLY' if passed else 'FIELD_COMPARISON_FAILED',compatibility_success=passed)
                else:result['status']='INSTRUMENTATION_SENSITIVE_FAILURE_UNRESOLVED'
            else:result['status']='FIRST_INVALID_CAPTURED' if any(s.get('status')=='FIRST_INVALID' for s in result['diagnostics'].values()) else 'DIAGNOSTIC_FAILED'
            scopes=list(result['diagnostics'].values())
            repaired=[s.get('step37_raw_density_repaired_by_reconstruction') for s in scopes]
            result['boundary_stage_assessment']={'step37_reconstruction_recovery_observed_on_both':len(repaired)==2 and all(v is True for v in repaired),'diagnostic_change':'Raw-population moments are provisional only at material3/4 after stream before reconstruction; all other checks remain active.','solver_fix_applied':False}
            if len(scopes)==2 and all(s.get('completed_hydrodynamic_limits_passed') is False for s in scopes):
                result.update(status='SHARED_COMPLETED_STATE_INSTABILITY',compatibility_success=False)
                result['boundary_stage_assessment']['conclusion']='Both backends violate completed-state hydrodynamic validity. Correcting the early raw-density check has not fixed the shared setup instability.'
            elif any(s.get('status')=='FIRST_INVALID' for s in scopes):
                locations=[(s.get('step'),s.get('phase'),s.get('ix'),s.get('iy')) for s in scopes]
                result['boundary_stage_assessment']['same_first_invalid_on_both']=len(locations)==2 and locations[0]==locations[1]
                result['boundary_stage_assessment']['conclusion']='Strict invalid state remains after correcting the provisional raw-moment check; inspect the labelled completed/interior evidence before proposing a solver change.'
    except Exception as error:result.update(status='ERROR',reason=str(error));print('STOP:',error,flush=True)
    finally:
        protected=json.loads((BUILD/'protected_before.json').read_text());changed=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
        result['protected_files_unchanged']=not changed
        if changed:result.update(status='FAIL_PRESERVATION',changed_paths=changed)
        save();print('\nResult:',result['status'],'\nOutput:',out,flush=True)
        print('Diagnostic scope corrected only; no physics/timestep change, clipping or stenosis run.',flush=True)
        for backend,item in result['diagnostics'].items():print(backend,'step37 density repaired:',item.get('step37_raw_density_repaired_by_reconstruction'),'step38 completed:',item.get('step38_completed_state_captured'),'hydrodynamic limits passed:',item.get('completed_hydrodynamic_limits_passed'),flush=True)
    return 0 if result['compatibility_success'] else 2

if __name__=='__main__':raise SystemExit(main())
