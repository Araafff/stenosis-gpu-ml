"""User-invoked bounded non-VMM tests, stopped at the first failed stage."""
from pathlib import Path
import datetime,fcntl,hashlib,json,subprocess,time,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];ALT=ROOT/'alternative_openlb';BUILD=ALT/'build';SOURCE=ALT/'source'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=ROOT/'output'/('alternative_run_'+now);out.mkdir(parents=True,exist_ok=False)
    state={'status':'RUNNING','stages':[],'OpenLB_GPU_flow_executed':False,'stenosis_pilot_GPU_ready':False,'complete_solver_verification':False,'source_pin':json.loads((BUILD/'source_pin.json').read_text()),'memory_mode':'FEATURE_GPU_CYCLIC_BRANCHING; ordinary cudaMalloc; VMM not required'}
    def save():
        (out/'result.json').write_text(json.dumps(state,indent=2)+'\n')
        (out/'commands.json').write_text(json.dumps([{'stage':s['name'],'command':s['command'],'cwd':s['cwd']} for s in state['stages']],indent=2)+'\n')
    def run(name,command,accepted=(0,),timeout=60):
        directory=out/name;directory.mkdir()
        stage={'name':name,'command':[str(s) for s in command],'cwd':str(directory),'timeout_seconds':timeout};state['stages'].append(stage);save()
        print('Stage:',name,flush=True);start=time.perf_counter()
        with (out/f'{name}.log').open('w') as log:
            result=subprocess.run(['timeout','--signal=TERM','--kill-after=5s',str(timeout),*map(str,command)],cwd=directory,stdout=log,stderr=subprocess.STDOUT)
        stage.update(exit_code=result.returncode,wall_seconds=time.perf_counter()-start);save()
        text=(out/f'{name}.log').read_text(errors='replace')
        if result.returncode not in accepted:raise RuntimeError(f'{name} failed with exit {result.returncode}; diagnostics retained')
        return directory,text
    try:
        with (BUILD/'alternative_test.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pin=state['source_pin'];actual=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
            if actual!=pin['commit'] or subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'],text=True).strip():raise RuntimeError('Pinned official source revision changed or is dirty')
            preparation=json.loads((BUILD/'preparation.json').read_text())
            for path,digest in preparation['binary_and_harness_hashes'].items():
                if not Path(path).is_file() or sha(Path(path))!=digest:raise RuntimeError('Prepared binary/harness changed; repeat preparation: '+path)
            (out/'accuracy_criteria.json').write_bytes((BUILD/'accuracy_criteria.json').read_bytes())
            (out/'source_pin.json').write_bytes((BUILD/'source_pin.json').read_bytes())
            (out/'build_settings.json').write_bytes((BUILD/'build_settings.json').read_bytes())
            (out/'custom_boundary_requirements.json').write_bytes((BUILD/'custom_boundary_requirements.json').read_bytes())
            run('hardware',['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv'])
            run('compiler',['/home/exouser/software/cuda-12.8/bin/nvcc','--version'])
            _,text=run('CUDA_attributes',[ROOT/'build/cuda_probe'],accepted=(0,2))
            capability=json.loads(text)
            if 'VMM_supported' not in capability or capability.get('attribute_cuda_error')!=0:raise RuntimeError('CUDA initialization/device attribute query failed')
            state['CUDA_attributes']=capability;save()
            _,text=run('non_VMM_OpenLB_ring',[BUILD/'allocation_gpu'])
            if 'OPENLB_BRANCHING_ALLOCATION_AND_GPU_WRAP_PASS' not in text:raise RuntimeError('No positive OpenLB branching allocation/wrap proof')
            state['non_VMM_OpenLB_allocation_passed']=True;save()
            comparisons=[]
            criteria=json.loads((BUILD/'accuracy_criteria.json').read_text())['CPU_GPU_criteria']
            for model,args in [('Newtonian',['--newtonian']),('Carreau_Yasuda',[])]:
                gpu_dir,text=run(model+'_gpu',[BUILD/'channel_gpu',*args])
                if 'GPU_BLOCK_ALLOCATION_CONFIRMED' not in text or 'NON_VMM_BRANCHING_COMPILED' not in text:raise RuntimeError('Actual GPU block/branching proof absent; CPU fallback refused')
                converters={c:float for c in ('ux_m_per_s','uy_m_per_s','rho_lattice','mu_Pa_s')}
                gpu=pd.read_csv(gpu_dir/'field.csv',converters=converters)
                if not np.isfinite(gpu).all().all():raise RuntimeError('Nonfinite GPU fields')
                state['OpenLB_GPU_flow_executed']=True;save()
                cpu_dir,_=run(model+'_cpu',[BUILD/'channel_cpu',*args])
                cpu=pd.read_csv(cpu_dir/'field.csv',converters=converters)
                if not cpu[['ix','iy']].equals(gpu[['ix','iy']]) or not np.isfinite(cpu).all().all():raise RuntimeError('CPU/GPU coordinates mismatch or nonfinite data')
                for field in (cpu,gpu):
                    if (field.rho_lattice<=0).any() or (field.mu_Pa_s<.0035-1e-12).any() or (field.mu_Pa_s>.16+1e-12).any():raise RuntimeError('Density/viscosity outside valid range')
                    if model=='Newtonian' and float(abs(field.mu_Pa_s-.0035).max())>1e-12:raise RuntimeError('Newtonian viscosity is not the configured constant')
                    if model=='Carreau_Yasuda' and float(field.mu_Pa_s.max()-field.mu_Pa_s.min())<1e-8:raise RuntimeError('CY viscosity did not respond to the nonzero flow')
                a=cpu[['ux_m_per_s','uy_m_per_s']].to_numpy();b=gpu[['ux_m_per_s','uy_m_per_s']].to_numpy();norm=np.linalg.norm(a)
                if norm<=1e-15:raise RuntimeError('Trivial zero flow cannot pass')
                d={'model':model,'warmup_steps':5,'timed_steps':200,'total_steps':205,'velocity_relative_L2':float(np.linalg.norm(a-b)/norm),'velocity_max_absolute_m_s':float(abs(a-b).max()),'density_max_absolute_lattice':float(abs(cpu.rho_lattice-gpu.rho_lattice).max()),'viscosity_max_absolute_Pa_s':float(abs(cpu.mu_Pa_s-gpu.mu_Pa_s).max())}
                d['pass']=all(d[k]<=criteria[k] for k in ('velocity_relative_L2','velocity_max_absolute_m_s','density_max_absolute_lattice','viscosity_max_absolute_Pa_s'))
                for backend,directory in [('cpu',cpu_dir),('gpu',gpu_dir)]:d[backend+'_timing']=json.loads((directory/'timing.json').read_text())
                d['CPU_to_GPU_timestep_time_ratio']=d['cpu_timing']['collision_stream_seconds']/d['gpu_timing']['collision_stream_seconds']
                comparisons.append(d);(out/'metrics.json').write_text(json.dumps(comparisons,indent=2)+'\n')
                print(model,'relative velocity difference:',d['velocity_relative_L2'],'pass:',d['pass'],flush=True)
                if not d['pass']:raise RuntimeError(model+': predeclared CPU/GPU accuracy criteria failed')
            state.update(status='PASS_STOCK_NON_VMM_COMPATIBILITY',criteria_passed=True)
    except Exception as error:
        state.update(status='FAIL',reason=str(error));print('STOP:',error,flush=True)
    finally:
        baseline=json.loads((BUILD/'protected_before.json').read_text())
        changed=[p for p,h in baseline.items() if not Path(p).is_file() or sha(Path(p))!=h]
        # Previous outputs are immutable; the new alternative_run is separate.
        state['protected_files_unchanged']=not changed
        if changed:state.update(status='FAIL_PRESERVATION',changed_paths=changed)
        save()
        print('\nResult:',state['status'],'\nOutput:',out,flush=True)
        print('Custom stenosis boundaries still need a CUDA port; stock success does not establish pilot GPU readiness.',flush=True)
    return 0 if state['status']=='PASS_STOCK_NON_VMM_COMPATIBILITY' else 2

if __name__=='__main__':raise SystemExit(main())
