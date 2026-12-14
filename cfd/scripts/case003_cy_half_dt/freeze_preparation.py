"""Offline evidence and immutable provenance for one case_003 CY test; no CFD."""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from common import ROOT,CONFIG,read,read_csv,dump,sha,law


def main():
    here=Path(__file__).resolve().parent
    for p in here.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in (ROOT/'submit_case003_cy_half_dt.sh',here/'tmux_entry.sh',here/'build.sh'):
        subprocess.run(['bash','-n',str(p)],check=True)
    # These installed collision, boundaries, geometry, conversion and validity checks
    # are byte-identical; dt is changed only by the isolated compile-time scale.
    originals=ROOT/'scripts/batch/solver'
    unchanged={p.name:sha(p) for p in (here/'solver').glob('*.h') if p.name!='trace.h'}
    for name,h in unchanged.items():
        if h!=sha(originals/name):raise ValueError('Unexpected solver-header change: '+name)
    solver=ROOT/CONFIG['solver_path']
    if not solver.is_file():raise ValueError('Compile the isolated GPU executable first')
    src=(here/'solver/test.cpp').read_text()
    for condition in ('caseId!="case_003"','std::string(argv[1])!="CY"','if(BATCH_DT_SCALE!=2)',
                      'consecutive>=physical::CHECKS&&step>=std::llround(5./dt)',
                      'lattice.collideAndStream();synchronizeDevice()',
                      'capture.check(step)','if(step%monitorSteps==monitorSteps-2)'):
        if condition not in src:raise ValueError('Required protocol guard missing: '+condition)
    baseline=ROOT/CONFIG['baseline_model'];h=read_csv(baseline/'convergence.csv');field=read_csv(baseline/'final_field.csv.gz')
    np.testing.assert_array_equal(h.step,np.arange(1,151)*50000)
    active=field.material.isin([1,3,4]);f=field.loc[active].copy();delta=np.abs(f.viscosity_after_boundary_Pa_s-law(f.shear_rate_poststream_per_s))
    idx=delta.idxmax();peak=f.loc[idx]
    rms=float(np.sqrt(np.mean(f.viscosity_after_boundary_Pa_s**2)))
    walls=read_csv(baseline/'wall_wss.csv');weights=np.sqrt(1+walls.wall_slope.to_numpy()**2)
    wall_rms=float(np.sqrt(np.sum(weights*walls.signed_WSS_Pa.to_numpy()**2)/np.sum(weights)))
    sections={}
    for lower,upper in ((5,10),(10,15),(14,15)):
        g=h.loc[(h.time_s>lower-1e-12)&(h.time_s<=upper+1e-12),'single_step_viscosity_relative_L2_change']
        sections[f'{lower}_to_{upper}_s']={'points':len(g),'mean':float(g.mean()),'min':float(g.min()),'max':float(g.max())}
    evidence={'saved_data_only':True,'decision':'PLATEAU; controlled timestep halving rather than duration extension',
        'baseline_dt_s':2e-6,'test_dt_s':1e-6,'adjacent_viscosity_statistics':sections,
        'baseline_final_time_s':float(h.time_s.iloc[-1]),'baseline_final_adjacent_relative_L2':float(h.single_step_viscosity_relative_L2_change.iloc[-1]),
        'baseline_final_viscosity_RMS_Pa_s':rms,'baseline_final_adjacent_global_RMS_change_Pa_s':rms*float(h.single_step_viscosity_relative_L2_change.iloc[-1]),
        'final_closure_hotspot':{'x_m':peak.x_m,'y_m':peak.y_m,'material':int(peak.material),'abs_residual_Pa_s':delta.loc[idx]},
        'baseline_final_WSS_relative_change_over_0p1s':float(h.WSS_relative_L2_change.iloc[-1]),
        'baseline_final_WSS_weighted_RMS_Pa':wall_rms,'baseline_final_WSS_weighted_RMS_change_over_0p1s_Pa':wall_rms*float(h.WSS_relative_L2_change.iloc[-1]),
        'limitations':'Only a single final baseline field and 0.1 s scalar history exist. Actual local adjacent-step maximum and local WSS temporal variation cannot be recovered. Closure hotspot is a different metric. No consecutive baseline trace: a two-step cycle is unproven.',
        'restart':'No saved population checkpoint in case_003; macroscopic field is not a compatible dt-changed restart.',
        'same_physics':True,'same_double_precision':True,'same_acceptance_limits':True,'ramp_duration_s':.131072,
        'minimum_diagnostic_time_s':5,'maximum_physical_time_s':15,'wall_timeout_s':None}
    dump(ROOT/'config/case003_cy_half_dt/baseline_evidence.json',evidence)
    # Meaningful arithmetic checks without invoking the solver or GPU.
    dt=CONFIG['dt_s'];old_dt=2e-6
    assert 2*dt==old_dt and CONFIG['ramp_steps']*dt==65536*old_dt
    t=np.arange(8)*dt
    linear=t*3
    np.testing.assert_allclose(linear[2:]-linear[:-2],3*old_dt,rtol=1e-14,atol=1e-20)
    alternating=np.array([0.,1.]*32)
    assert np.max(abs(alternating[2:]-alternating[:-2]))==0 and np.min(abs(np.diff(alternating)))==1
    with tempfile.TemporaryDirectory(prefix='case003_json_check_',dir=ROOT/'scripts/.build/case003_cy_half_dt/tmp') as d:
        p=Path(d)/'native.json';dump(p,{'b':np.bool_(True),'x':np.float64(.16),'n':np.int64(64)})
        value=read(p);assert type(value['b']) is bool and type(value['n']) is int and type(value['x']) is float
    protected=[ROOT/'dataset.csv']
    case=ROOT/'cases/case_003'
    protected += [p for name in ('newtonian','carreau_yasuda') for p in (case/name).rglob('*') if p.is_file()]
    protected += [p for p in case.iterdir() if p.is_file()]
    protected += [p for p in originals.iterdir() if p.is_file()]
    protected += [ROOT/'scripts/batch/run_batch.py',ROOT/'submit_batch.sh',ROOT/'config/batch/status.json']
    protected={str(p):sha(p) for p in protected if p.is_file()}
    artifacts=[p for p in here.rglob('*') if p.is_file()]
    artifacts += [ROOT/'submit_case003_cy_half_dt.sh',ROOT/'config/case003_cy_half_dt/settings.json',ROOT/'config/case003_cy_half_dt/baseline_evidence.json',solver,
        ROOT/CONFIG['inlets']['carreau_yasuda']['path'],
        Path('/home/exouser/project/validation/gpu_compatibility_check/build/cy_steady/gpu/core.a'),
        Path('/home/exouser/project/validation/gpu_compatibility_check/alternative_openlb/build/deps/libtinyxml.a'),
        Path('/home/exouser/project/validation/gpu_compatibility_check/alternative_openlb/build/deps/libz.a')]
    artifacts={str(p):sha(p) for p in artifacts}
    signature=hashlib.sha256(json.dumps(artifacts,sort_keys=True).encode()).hexdigest()
    dump(ROOT/'config/case003_cy_half_dt/preparation.json',{'status':'PREPARED_COMPILED_OFFLINE','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'artifacts':artifacts,'protected_originals':protected,'signature':signature,'unchanged_solver_headers':unchanged,
        'only_simulation':'case_003 CY GPU dt=1e-6','no_CFD_executed_during_preparation':True,'offline_checks':['Python AST','bash syntax','unit conversion arithmetic','equal physical lag arithmetic','alternating sequence diagnostic arithmetic','NumPy-to-native JSON serialization','collision/boundary/geometry/validity headers byte-identical']})
    print('OFFLINE PREPARATION FROZEN; baseline plateau recorded; original files protected; no CFD executed.')

if __name__=='__main__':main()
