"""User-invoked sequential test. Each failure stops all later stages."""
import datetime,hashlib,json,os,subprocess,sys,time,fcntl
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OLB=Path('/home/exouser/software/olb-1.9r0');NVCC=Path('/home/exouser/software/cuda-12.8/bin/nvcc')

def main():
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=ROOT/'output'/('run_'+stamp);out.mkdir(parents=True,exist_ok=False)
    criteria=json.loads((ROOT/'build/accuracy_criteria.json').read_text());inspection=json.loads((ROOT/'build/source_inspection.json').read_text())
    state={'status':'RUNNING','purpose':'GPU compatibility only; not full solver verification','OpenLB_version':'1.9r0','OpenLB_source':str(OLB),'double_precision':True,'stages':[],'OpenLB_GPU_execution_confirmed':False,'complete_pilot_acceleration_verified':False}
    state['known_preparation_findings']={'non_VMM_allocator_available':False,'unmodified_pilot_boundary_GPU_compile':'FAIL: host-only LocalFd/LocalCorner callbacks; see build/preparation_compile_fixed.log'}
    print('Installed OpenLB uses VMM; no local FEATURE_GPU_CYCLIC_BRANCHING workaround exists.',flush=True)
    print('Preparation also found host-only pilot boundary callbacks; stock GPU execution cannot clear that incompatibility.',flush=True)
    def save():
        (out/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    def run(name,args,cwd=None,timeout=60,expect_gpu=False):
        work=cwd or out/name;work.mkdir(parents=True,exist_ok=True)
        record={'name':name,'command':[str(a) for a in args],'cwd':str(work),'timeout_s':timeout}
        state['stages'].append(record);save();print('Stage:',name,flush=True)
        start=time.perf_counter()
        with (out/(name+'.log')).open('w') as log:
            # timeout utility kills the complete process group, including compiler children.
            process=subprocess.run(['timeout','--signal=TERM','--kill-after=5s',str(timeout),*map(str,args)],cwd=work,stdout=log,stderr=subprocess.STDOUT)
        record.update(exit_code=process.returncode,wall_seconds=time.perf_counter()-start,log=str(out/(name+'.log')))
        text=(out/(name+'.log')).read_text(errors='replace')
        record['OpenLB_GPU_block_confirmed']='GPU_BLOCK_ALLOCATION_CONFIRMED' in text
        save()
        if process.returncode:raise RuntimeError(f'{name} failed (exit {process.returncode}); see {record["log"]}')
        if expect_gpu and not record['OpenLB_GPU_block_confirmed']:raise RuntimeError(name+': actual GPU block allocation not confirmed; refusing CPU fallback')
        return text
    try:
        with (ROOT/'build/test.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (out/'accuracy_criteria.json').write_text(json.dumps(criteria,indent=2)+'\n')
            (out/'source_inspection.json').write_text(json.dumps(inspection,indent=2)+'\n')
            baseline=json.loads((ROOT/'build/protected_before.json').read_text())
            if any(not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in baseline.items()):
                raise RuntimeError('Protected installation/pilot inputs changed since preparation; repeat preparation before testing')
            state['tested_memory_configuration']='Installed unconditional CUDA VMM cyclic populations; no unsupported feature flags defined'
            run('gpu_driver_versions',['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv'])
            run('cuda_compiler_version',[NVCC,'--version'])
            # Reject stale source inspection; no assumption that a newer flag exists.
            column=OLB/'src/core/platform/gpu/cuda/column.hh'
            if hashlib.sha256(column.read_bytes()).hexdigest()!=json.loads((ROOT/'build/source_hashes.json').read_text())[str(column)]:raise RuntimeError('Installed allocator changed; repeat preparation/source inspection before testing')
            try:run('cuda_VMM_capability',[ROOT/'build/cuda_probe'])
            except RuntimeError:
                state['status']='BLOCKED_CUDA_VMM'
                state['remaining_requirement']=inspection['remaining_requirement']
                print('CUDA VMM preflight failed. Installed OpenLB requires VMM; no local non-VMM/FEATURE_GPU_CYCLIC_BRANCHING path exists. No OpenLB simulation started.',flush=True)
                raise
            run('isolated_build',['bash',ROOT/'scripts/build.sh'],cwd=ROOT,timeout=900)
            run('OpenLB_population_allocation',[ROOT/'build/channel_gpu','--allocate-only'],expect_gpu=True)
            state['OpenLB_population_allocation_passed']=True;save()
            run('official_GPU_flow',[ROOT/'build/official_gpu'],expect_gpu=True)
            state['OpenLB_GPU_execution_confirmed']=True
            state['official_GPU_flow_completed']=True
            save()
            run('standard_CY_gpu',[ROOT/'build/channel_gpu'],expect_gpu=True)
            run('pilot_components_build',['bash',ROOT/'scripts/build.sh','--pilot-only'],cwd=ROOT,timeout=900)
            run('pilot_collision_and_end_boundaries_gpu',[ROOT/'build/pilot_gpu'],expect_gpu=True)
            run('pilot_collision_and_Bouzidi_gpu',[ROOT/'build/pilot_gpu','--bouzidi'],expect_gpu=True)
            comparisons=[]
            for name,binary,extra in [('standard_CY','channel',[]),('pilot_collision_and_end_boundaries','pilot',[]),('pilot_collision_and_Bouzidi','pilot',['--bouzidi'])]:
                for backend in ('cpu',):
                    run(name+'_'+backend,[ROOT/'build'/f'{binary}_{backend}',*extra],expect_gpu=backend=='gpu')
                cpu=pd.read_csv(out/(name+'_cpu')/'field.csv');gpu=pd.read_csv(out/(name+'_gpu')/'field.csv')
                if not cpu[['ix','iy']].equals(gpu[['ix','iy']]):raise RuntimeError('CPU/GPU coordinate mismatch')
                if not np.isfinite(cpu).all().all() or not np.isfinite(gpu).all().all():raise RuntimeError('Nonfinite CPU/GPU field')
                for field in (cpu,gpu):
                    if (field.rho_lattice<=0).any() or (field.mu_Pa_s<.0035-1e-12).any() or (field.mu_Pa_s>.16+1e-12).any():
                        raise RuntimeError('Density or viscosity range invalid')
                a=cpu[['ux_m_per_s','uy_m_per_s']].to_numpy();b=gpu[['ux_m_per_s','uy_m_per_s']].to_numpy();norm=np.linalg.norm(a)
                if norm<=1e-15:raise RuntimeError('Trivial zero-velocity result cannot pass the flow compatibility check')
                diff={'case':name,'velocity_relative_L2':float(np.linalg.norm(a-b)/norm),'velocity_max_absolute_m_s':float(np.max(abs(a-b))),'density_max_absolute_lattice':float(np.max(abs(cpu.rho_lattice-gpu.rho_lattice))),'viscosity_max_absolute_Pa_s':float(np.max(abs(cpu.mu_Pa_s-gpu.mu_Pa_s)))}
                diff['criteria_passed']=all(diff[key]<=criteria['CPU_GPU_criteria'][key] for key in ('velocity_relative_L2','velocity_max_absolute_m_s','density_max_absolute_lattice','viscosity_max_absolute_Pa_s'))
                for backend in ('cpu','gpu'):
                    diff[backend+'_timing']=json.loads((out/(name+'_'+backend)/'timing.json').read_text())
                comparisons.append(diff);(out/'CPU_GPU_comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
                if not diff['criteria_passed']:raise RuntimeError(name+': CPU/GPU differences exceed predeclared criteria')
            state.update(status='PASS_COMPATIBILITY_ONLY',OpenLB_GPU_execution_confirmed=True)
    except Exception as exc:
        if state['status']=='RUNNING':state['status']='FAIL'
        if state['stages'] and state['stages'][-1]['name']=='OpenLB_population_allocation':
            state['status']='BLOCKED_OPENLB_ALLOCATION'
            state['remaining_requirement']=inspection['remaining_requirement']
        if state['stages'] and state['stages'][-1]['name']=='pilot_components_build':
            state['status']='BLOCKED_PILOT_DEVICE_CODE'
            state['remaining_requirement']='The existing pilot LocalFd/LocalCorner apply and reconstruct callbacks must be made CUDA device-callable in a separately reviewed port, then recompiled and checked. Original pilot components are preserved.'
        state['reason']=str(exc)
        print('STOP:',exc,flush=True)
        if 'remaining_requirement' in state:print('Remaining requirement:',state['remaining_requirement'],flush=True)
    finally:
        protected=json.loads((ROOT/'build/protected_before.json').read_text())
        changes=[p for p,h in protected.items() if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
        state['protected_files_unchanged']=not changes
        if changes:state.update(status='FAIL_PRESERVATION',changed_protected_paths=changes)
        save()
        print('\nResult:',state['status'],'\nOutput:',out,flush=True)
        print('GPU compatibility does not establish complete pilot accuracy or GPU speedup.',flush=True)
    return 0 if state['status']=='PASS_COMPATIBILITY_ONLY' else 2

if __name__=='__main__':raise SystemExit(main())
