"""Freeze batch inputs/builds and immutable accepted-trial/validation provenance."""
import ast
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from common import ROOT,ALLOWED,BASE,read,dump,sha,configure,LIMITS


def main():
    original=read(ROOT/'config/preparation.json')
    protected={**original['artifacts'],**original['protected_validation']}
    protected[str(ROOT/'config/preparation.json')]=sha(ROOT/'config/preparation.json')
    protected[str(ROOT/'config/submission.json')]=sha(ROOT/'config/submission.json')
    case=ROOT/'cases/case_001'
    if read(case/'metrics.json')['status']!='PASS_PROVISIONAL_TRIAL_PAIR':raise ValueError('Accepted case_001 missing')
    for path in case.rglob('*'):
        if path.is_file():protected[str(path)]=sha(path)
    for path,h in protected.items():
        if sha(path)!=h:raise ValueError('Existing accepted artifact/validation changed: '+path)
    with (ROOT/'dataset.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
    if len([r for r in rows if r['case_id']=='case_001'])!=1:raise ValueError('Accepted case_001 dataset row missing/duplicated')
    saved_row=next(r for r in rows if r['case_id']=='case_001')
    for path in (ROOT/'scripts/batch').glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    for path in [ROOT/'submit_batch.sh',*list((ROOT/'scripts/batch').glob('*.sh'))]:subprocess.run(['bash','-n',str(path)],check=True)
    images={}
    for scale in (1,2):
        binary=ROOT/f'scripts/.build/batch/solver_{scale}_gpu'
        image=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
        if 'sm_80' not in image:raise ValueError('GPU binary image missing')
        images[str(scale)]=image.splitlines()
    for name in ('pilot_dynamics.h','cuda_end_boundaries.h','field_capture.h','geometry_and_wss.h','audit_fields.h'):
        if sha(ROOT/'scripts/batch/solver'/name)!=sha(ROOT/'scripts/solver'/name):raise ValueError('Installed collision/boundary/WSS/validity implementation changed: '+name)
    # Batch geometry varies only through existing host-side scalar parameters.
    for case_id in ALLOWED:
        c=configure(case_id);f=read(ROOT/'cases'/case_id/'config.json')
        if c['case_id']!=case_id or f['geometry_id']!=c['geometry_id']:raise ValueError('Case features disagree')
        dt=c['dt_s'];scale=c['timestep_scale']
        if dt!=2e-6/scale or scale!=(2 if c['Umean_m_per_s']>.1 else 1):raise ValueError('Numerical variant mismatch')
        np.testing.assert_allclose([c['ramp_steps']*dt,c['monitor_steps']*dt,c['maximum_steps']*dt],[.131072,.1,15.],rtol=0,atol=1e-13)
        for key in ('velocity_relative_L2_tolerance','wss_relative_L2_tolerance','pressure_drop_relative_tolerance','viscosity_relative_L2_tolerance','single_step_viscosity_relative_L2_tolerance','poststream_law_residual_over_mu0_tolerance','required_consecutive_checks','maximum_Mach','maximum_relative_density_range','acceptance','E_label'):
            if c[key]!=BASE[key]:raise ValueError('Acceptance criteria changed: '+key)
        for name in ('newtonian','carreau_yasuda'):
            p=ROOT/c['inlets'][name]['path'];a=np.loadtxt(p)
            if a.shape!=(101,2) or not np.isfinite(a).all() or a[0,1]!=0 or a[-1,1]!=0 or (a[:,1]<0).any():raise ValueError('Invalid physical inlet')
            np.testing.assert_allclose(a[:,0],np.arange(101)*3e-5,rtol=0,atol=1e-13)
            np.testing.assert_allclose(np.trapezoid(a[:,1],a[:,0]),c['target_q_m2_per_s'],rtol=1e-11,atol=0)
        if read(ROOT/'cases'/case_id/'execution_config.json')!=c:raise ValueError('Execution configuration changed')
    files=[p for folder in ('scripts/batch','config/batch') for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix!='.pyc' and p.name not in ('preparation.json','submission.json','status.json')]
    files += [ROOT/'submit_batch.sh',*[ROOT/f'scripts/.build/batch/solver_{scale}_gpu' for scale in (1,2)]]
    for case_id in ALLOWED:files += [ROOT/'cases'/case_id/'execution_config.json',ROOT/'cases'/case_id/'geometry.png',ROOT/'cases'/case_id/'config.json']
    artifacts={str(p):sha(p) for p in files}
    methods={str(p):sha(p) for p in (ROOT/'scripts/batch/solver').iterdir() if p.is_file()}
    methods.update({str(p):sha(p) for p in (ROOT/'scripts/batch').glob('*.py')})
    signatures={}
    for case_id in ALLOWED:
        c=read(ROOT/f'config/batch/cases/{case_id}.json');binary=ROOT/c['solver_path']
        signatures[case_id]={}
        for model in ('newtonian','carreau_yasuda'):
            value={'methods':methods,'case':c,'binary_sha256':sha(binary),'model':model,'inlet_sha256':c['inlets'][model]['sha256']}
            signatures[case_id][model]=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
    dump(ROOT/'config/batch/preparation.json',{'status':'PREPARED_COMPILED_OFFLINE','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorized_cases':list(ALLOWED),'artifacts':artifacts,'protected_existing':protected,'case001_dataset_row':saved_row,
        'model_signatures':signatures,'CUDA_images':images,'CFD_executed_during_preparation':False,
        'wall_time_timeout':None,'physical_time_limit_s':15.,'acceptance_limits':LIMITS,'one_active_solver':True})
    for case_id in ALLOWED:
        dump(ROOT/'cases'/case_id/'batch_provenance.json',{'batch_preparation_sha256':sha(ROOT/'config/batch/preparation.json'),
             'model_signatures':signatures[case_id],'authorization':str(ROOT/'config/batch/authorization.json'),
             'original_study_plan_preserved':True,'original_case001_preserved':True,'provisional':True})
    print('Frozen 11-case batch; two real sm_80 double-precision GPU binaries; case_001 and validation hashes unchanged. No CFD executed.')


if __name__=='__main__':main()
