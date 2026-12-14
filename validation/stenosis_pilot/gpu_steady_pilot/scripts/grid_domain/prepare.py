"""Offline grid/domain preparation checks. Never run an OpenLB executable."""
from pathlib import Path
import ast,datetime,hashlib,json,subprocess
import numpy as np
from common import ROOT,CONFIG,H,Q,sha,dump
from wall_stress import rotated_test,stencil_setup_checks


def main():
    protected=json.loads((ROOT/'build/grid_domain/protected_inputs.json').read_text())
    bad=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise ValueError('Protected original changed: '+repr(bad))
    old=json.loads((ROOT/'config/pilot.json').read_text())
    for key,value in old.items():
        if key not in ('scope','resolutions') and key not in ('per_case_timeout_s',):
            assert CONFIG[key]==value, key
    assert CONFIG['resolutions']==[50,100,200] and CONFIG['ramp_duration_s']==.131072
    for name in ('cuda_end_boundaries.h','pilot_dynamics.h','geometry_and_wss.h','audit_fields.h'):
        assert sha(ROOT/'src/grid_domain'/name)==sha(ROOT/'src'/name),name
    assert sha(ROOT/'config/grid_domain/pilot_config.h')==sha(ROOT/'config/pilot_config.h')
    for p in (ROOT/'scripts/grid_domain').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for rel in ('run_grid_domain_check.sh','scripts/build_grid_domain.sh'):subprocess.run(['bash','-n',str(ROOT/rel)],check=True)
    accepted=Path(CONFIG['accepted_N50_run']);status=json.loads((accepted/'result.json').read_text())
    assert status['status']=='PASS_N50_STEADY_PILOT_PAIR_GRID_SENSITIVITY_PENDING'
    from run_checks import validate
    for model in ('Newtonian','CY'):
        assert status['cases'][model]['metrics']['passed'] is True
        validate(accepted/model,50,model,'base')
        # All original N50 physics, C++ source and binary provenance must remain exact.
        saved=json.loads((accepted/'preparation.json').read_text())
        selected={p:h for p,h in saved['artifact_sha256'].items() if Path(p).is_relative_to(ROOT/'src') or Path(p).is_relative_to(ROOT/'config') or p==str(ROOT/'build/steady_gpu')}
        assert all(Path(p).is_file() and sha(p)==h for p,h in selected.items())
    schedule=[];inlets={};images={}
    for n in (50,100,200):
        dt=.04/n**2;dx=H/n;ramp=round(.131072/dt);monitor=round(.1/dt);maxsteps=round(15/dt)
        assert ramp==CONFIG['ramp_steps_by_N'][str(n)]
        np.testing.assert_allclose([ramp*dt,monitor*dt,maxsteps*dt],[.131072,.1,15],rtol=0,atol=1e-13)
        tau=[.5+3*mu/1060*dt/dx**2 for mu in (.0035,.16)]
        np.testing.assert_allclose(tau,[.5440251572327044,2.5125786163522013],rtol=1e-14,atol=1e-15)
        schedule.append({'N':n,'dx_m':dx,'dt_s':dt,'ramp_steps':ramp,'ramp_duration_s':ramp*dt,'monitor_steps':monitor,'maximum_steps':maxsteps,'tau_full_law_range':tau})
        for model in ('Newtonian','CY'):
            p=ROOT/f'config/grid_domain/inlets/{model}_N{n}.dat';a=np.loadtxt(p)
            assert a.shape==(n+1,2) and np.isfinite(a).all() and a[0,1]==a[-1,1]==0 and (a[:,1]>=0).all()
            np.testing.assert_allclose(a[:,0],np.arange(n+1)*dx,rtol=0,atol=1e-13)
            q=float(np.trapezoid(a[:,1],a[:,0]));np.testing.assert_allclose(q,Q,rtol=1e-11,atol=0)
            original=(ROOT/'config/inlets' if n==50 else ROOT.parent/'config/inlets')/p.name
            assert sha(p)==sha(original)
            inlets[f'{model}_N{n}']={'q_m2_per_s':q,'sha256':sha(p)}
        if n==50:continue
        exe=ROOT/f'build/grid_domain/N{n}/steady_gpu';assert exe.is_file() and exe.stat().st_mode&0o111
        assert all(p.stat().st_mtime<=exe.stat().st_mtime for p in (ROOT/'src/grid_domain').glob('*') if p.is_file())
        image=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(exe)],text=True)
        assert 'sm_80' in image;images[str(n)]=image.splitlines()
    error=rotated_test();stencils=stencil_setup_checks()
    artifacts=[p for folder in ('src/grid_domain','config/grid_domain','scripts/grid_domain') for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix!='.pyc']
    artifacts +=[ROOT/p for p in ('run_grid_domain_check.sh','scripts/build_grid_domain.sh','build/grid_domain/protected_inputs.json','build/grid_domain/N100/steady_gpu','build/grid_domain/N200/steady_gpu')]
    signatures={}
    library_inputs={p:h for p,h in protected.items() if str(CONFIG['openlb_root']) in p or p.endswith(('.a',))}
    for n in (100,200):
        physical=[p for folder in ('src/grid_domain','config/grid_domain') for p in (ROOT/folder).rglob('*') if p.is_file()]
        data={str(p):sha(p) for p in physical};data.update(library_inputs)
        data[str(ROOT/f'build/grid_domain/N{n}/steady_gpu')]=sha(ROOT/f'build/grid_domain/N{n}/steady_gpu')
        signatures[str(n)]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    record={'status':'PREPARED_AND_COMPILED_ONLY','prepared_at_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'simulations_executed':False,'GPU_queries_executed':False,'N50_rerun_permitted':False,'CPU_simulations_permitted':False,'dataset_generation_permitted':False,
      'OpenLB_commit':CONFIG['openlb_version'],'precision':'double','memory_strategy':'FEATURE_GPU_CYCLIC_BRANCHING non-VMM','CUDA_images':images,
      'accepted_N50_run':str(accepted),'schedule':schedule,'inlet_checks':inlets,'wall_reconstruction_rotated_error_Pa':error,'wall_stencil_checks':stencils,
      'solver_signatures':signatures,'artifact_sha256':{str(p):sha(p) for p in artifacts},'protected_sha256':protected,
      'build_command':'bash scripts/build_grid_domain.sh > logs/grid_domain/compilation.log 2>&1','compile_exit_code':0,
      'prepare_command':'conda run -n farzana env PYTHONDONTWRITEBYTECODE=1 python scripts/grid_domain/prepare.py',
      'launch_command':'bash '+str(ROOT/'run_grid_domain_check.sh'),'scope':CONFIG['run_order'],
      'operational_limits':'GPU block allocation2048MiB, per-case wall caps4h N100/24h N200base/38.4h extendedN200; physical cap15s unchanged; these are bounds, not duration predictions.',
      'convergence_and_acceptance_unchanged':True,'full_pilot_verification_claimed':False}
    dump(ROOT/'build/grid_domain/preparation.json',record)
    temp=ROOT/'build/grid_domain/tmp'
    if temp.exists() and not any(temp.iterdir()):temp.rmdir()
    print('Prepared/compiled only. N50 accepted data/provenance, CUDA images, schedules, inlet flux and wall checks passed.')
    print('No OpenLB executable or GPU hardware query was run. Protected files:',len(protected))


if __name__=='__main__':main()
