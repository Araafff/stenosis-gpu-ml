"""Offline preparation validation; never execute a flow binary or GPU query."""
from pathlib import Path
import ast,datetime,json,subprocess
import numpy as np
from common import ROOT,CONFIG,Q,sha,dump
from wall_stress import rotated_test,stencil_setup_checks


def main():
    parent=ROOT.parent;passed=parent/'gpu_port/output/continuation_run_20261130T035953_317789Z'
    protected=json.loads((ROOT/'build/protected_inputs.json').read_text())
    bad=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:raise RuntimeError('Protected original changed: '+repr(bad))
    original=json.loads((ROOT/'config/original_pilot.json').read_text())
    for k,v in original.items():
        if k not in ('openlb_root','openlb_version','backend','resolutions','control_resolution') and CONFIG[k]!=v:raise RuntimeError('Original physical/acceptance setting changed: '+k)
    for name in ('cuda_end_boundaries.h','startup_ramp.h','geometry_and_wss.h','pilot_dynamics.h','audit_fields.h'):
        assert sha(ROOT/'src'/name)==sha(parent/'gpu_port/src'/name),name
    assert sha(ROOT/'config/pilot_config.h')==sha(parent/'gpu_port/config/pilot_config.h')
    def predicates(text):return text[text.index('any_platform inline Summary inspect'):text.index('#ifdef EXPECT_GPU',text.index('any_platform inline Summary inspect'))]
    assert predicates((ROOT/'src/field_capture.h').read_text())==predicates((parent/'gpu_port/src/field_capture.h').read_text())
    for p in (ROOT/'scripts').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for rel in ('scripts/build.sh','run_steady_pilot.sh'):subprocess.run(['bash','-n',str(ROOT/rel)],check=True)
    proof=json.loads((passed/'result.json').read_text())
    assert all(proof['cases'][k]['status']=='PASS' and proof['cases'][k]['gpu']['actual_GPU_execution_confirmed'] for k in ('stenosis40_Newtonian','stenosis40_CY'))
    solver=ROOT/'build/steady_gpu';assert solver.is_file() and solver.stat().st_mode&0o111
    headers=list((ROOT/'src').glob('*'))+[ROOT/'config/pilot_config.h']
    assert all(p.stat().st_mtime<=solver.stat().st_mtime for p in headers if p.is_file())
    images=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(solver)],text=True);assert 'sm_80' in images
    commit=subprocess.check_output(['git','-C',CONFIG['openlb_root'],'rev-parse','HEAD'],text=True).strip();assert commit==CONFIG['openlb_version']
    inlets={}
    for model in ('Newtonian','CY'):
        p=ROOT/f'config/inlets/{model}_N50.dat';data=np.loadtxt(p);assert data.shape==(51,2) and np.isfinite(data).all()
        np.testing.assert_allclose(data[:,0],np.arange(51)*.003/50,rtol=0,atol=1e-13)
        assert data[0,1]==data[-1,1]==0 and (data[:,1]>=0).all()
        q=float(np.trapezoid(data[:,1],data[:,0]));np.testing.assert_allclose(q,Q,rtol=1e-11,atol=0)
        assert sha(p)==sha(parent/f'gpu_port/config/inlets/{model}_N50.dat')
        old=json.loads((passed/f'stenosis40_{model}/gpu/configuration.json').read_text())
        expected={'N':50,'dx_m':.003/50,'dt_s':.04/50**2,'reduction_fraction':.4,'rho_kg_m3':1060,'inlet_q_m2_s':Q,'mu0_Pa_s':.0035 if model=='Newtonian' else .16,'muinf_Pa_s':.0035,'lambda_s':8.2,'a':.64,'n':.2128,'ramp_steps':8192}
        for k,v in expected.items():np.testing.assert_allclose(old[k],v,rtol=1e-14,atol=1e-15)
        inlets[model]={'discrete_q_m2_per_s':q,'profile_sha256':sha(p)}
    error=rotated_test();stencils=stencil_setup_checks()
    artifacts=[p for d in ('src','config','scripts') for p in (ROOT/d).rglob('*') if p.is_file() and p.suffix!='.pyc']+[ROOT/'run_steady_pilot.sh',solver,ROOT/'build/protected_inputs.json']
    record={'status':'PREPARED_AND_COMPILED_ONLY','prepared_at_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'simulations_executed':False,'GPU_queries_executed':False,'flow_verification_claimed':False,
      'scope':'N50 GPU Newtonian then CY; grid/domain sensitivity pending','OpenLB_commit':commit,'source_root':CONFIG['openlb_root'],
      'double_precision':True,'GPU_memory':'FEATURE_GPU_CYCLIC_BRANCHING non-VMM','CUDA_images':images.splitlines(),
      'passed_boundary_run':str(passed),'inlet_audit':inlets,'rotated_wall_reconstruction_max_abs_Pa':error,'N50_wall_stencil_checks':stencils,
      'compile_command':'bash scripts/build.sh > logs/compilation.log 2>&1','compile_exit_code':0,
      'launch_command':'bash '+str(ROOT/'run_steady_pilot.sh'),
      'monitoring':'Original seven convergence checks, five consecutive0.1s intervals only after full startup; cap15s is not success.',
      'implementation_changes':'Steady harness only; tested collision/geometry/CUDA boundary/ramp/wall reconstruction unchanged. Device reduction returns one Summary per step; compact adjacent-step viscosity observation; full snapshots at monitoring intervals and final export; no population uploads during advancement.',
      'timing':'Sum of synchronized wall intervals enclosing inlet scalar update, collideAndStream and cudaDeviceSynchronize, excluding diagnostics, snapshots, WSS, I/O and postprocessing. Not device-kernel-only timing.',
      'raw_solid_values':'Solid rows are tagged by material; comparisons/plots use only materials1,3,4. Solid diagnostic placeholders are not physical fluid viscosities.',
      'reproduction':['bash scripts/build.sh > logs/compilation.log 2>&1','conda run -n farzana env PYTHONDONTWRITEBYTECODE=1 python scripts/prepare.py','bash run_steady_pilot.sh'],
      'artifact_sha256':{str(p):sha(p) for p in artifacts},'protected_sha256':protected}
    dump(ROOT/'build/preparation.json',record)
    temp=ROOT/'build/tmp'
    if temp.exists() and not any(temp.iterdir()):temp.rmdir()
    print('GPU binary/CUDA image, syntax, N50 inlet flux and existing wall-reconstruction checks passed. No flow/GPU execution.')
    print('Protected originals unchanged:',len(protected))


if __name__=='__main__':main()
