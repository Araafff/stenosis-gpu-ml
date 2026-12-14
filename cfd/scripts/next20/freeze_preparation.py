"""Freeze planned inputs, unchanged numerical methods and new scoped GPU builds."""
import ast
import csv
import datetime
import hashlib
import json
import re
import subprocess
from common import ROOT,ALLOWED,PRESERVED,read,dump,sha,configure
from checks import verify,check_case,check_existing,protect_preserved
from wall_stress import stencil_setup_checks


def main():
    previous=read(ROOT/'config/remaining/preparation.json');verify(previous['artifacts']);verify(previous['protected_existing'])
    if read(ROOT/'config/remaining/status.json')['status']!='COMPLETED':raise ValueError('Prior batch is not completed; no new submission')
    with (ROOT/'dataset.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    if sorted(r['case_id'] for r in rows)!=sorted(PRESERVED):raise ValueError('Accepted dataset rows do not match preservation set')
    preserved={r['case_id']:r for r in rows}
    protected=dict(previous['protected_existing'])
    for cid in PRESERVED:
        case=ROOT/'cases'/cid;expected='PASS_PROVISIONAL_TRIAL_PAIR' if cid=='case_001' else 'PASS_BATCH_PAIR'
        if read(case/'metrics.json')['status']!=expected:raise ValueError('Accepted pair status changed: '+cid)
        for model in ('newtonian','carreau_yasuda'):
            folder=case/model;m=read(folder/'metrics.json')
            if m.get('passed') is not True or m.get('solver_exit_code')!=0:raise ValueError('Accepted model missing: '+cid)
            verify({str(folder/name):h for name,h in m['output_sha256'].items()})
        protected.update({str(p):sha(p) for p in case.rglob('*') if p.is_file()})
    for folder in ('scripts/remaining','config/remaining','logs/remaining'):
        protected.update({str(p):sha(p) for p in (ROOT/folder).rglob('*') if p.is_file()})
    for p in (ROOT/'logs').glob('remaining_004_012_*.master.log'):protected[str(p)]=sha(p)
    protected[str(ROOT/'submit_remaining.sh')]=sha(ROOT/'submit_remaining.sh')
    # No physics changes: same installed collision, custom CUDA boundaries,
    # physical-wall reconstruction, initialization, update/export and checks.
    for p in (ROOT/'scripts/batch/solver').glob('*.h'):
        if sha(p)!=sha(ROOT/'scripts/next20/solver'/p.name):raise ValueError('Solver header changed: '+p.name)
    for name in ('postprocess.py','pair_checks.py','wall_stress.py'):
        if sha(ROOT/'scripts/batch'/name)!=sha(ROOT/'scripts/next20'/name):raise ValueError('Acceptance/WSS implementation changed: '+name)
    old=(ROOT/'scripts/batch/solver/batch.cpp').read_text();new=(ROOT/'scripts/next20/solver/next20.cpp').read_text()
    tail='  physical::Q=meanVelocity*physical::H;'
    normalized=new[new.index(tail):].replace('Authorized cases 013 through 032 GPU batch; grid/domain independence pending','Authorized cases 002 through 012 GPU batch; grid/domain independence pending')
    if old[old.index(tail):]!=normalized:raise ValueError('Solver physics, initialization, boundaries, exports or checks changed')
    for p in (ROOT/'scripts/next20').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in (ROOT/'submit_next20.sh',ROOT/'scripts/next20/tmux_entry.sh',ROOT/'scripts/next20/build_solver.sh'):subprocess.run(['bash','-n',str(p)],check=True)
    images={}
    for scale in (1,2,4):
        binary=ROOT/f'scripts/.build/next20/solver_{scale}_gpu'
        image=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
        if 'sm_80' not in image:raise ValueError('New CUDA image missing')
        images[str(scale)]=image.splitlines()
    methods={str(p):sha(p) for folder in ('scripts/next20/solver','scripts/next20') for p in (ROOT/folder).iterdir() if p.is_file()}
    signatures={};checks=[];geometries={}
    header=(ROOT/'scripts/next20/solver/authorized_cases.h').read_text();entries={int(n):(float(s),float(l),float(u),int(scale)) for n,s,l,u,scale in re.findall(r'\{(\d+), ([\deE.+-]+), ([\deE.+-]+), ([\deE.+-]+), (\d+)\}',header)}
    if set(entries)!=set(range(13,33)):raise ValueError('Compiled case table scope differs')
    for cid in ALLOWED:
        c=check_case(cid);expected=(c['geometry']['height_reduction_fraction'],c['full_stenosis_length_m'],c['Umean_m_per_s'],c['timestep_scale'])
        if entries[int(cid[-3:])]!=expected:raise ValueError('Compiled guard differs from planned inputs: '+cid)
        gid=c['geometry_id']
        if gid not in geometries:geometries[gid]=stencil_setup_checks()
        signatures[cid]={}
        for model in ('newtonian','carreau_yasuda'):
            value={'methods':methods,'case':c,'binary_sha256':sha(ROOT/c['solver_path']),'model':model,'inlet_sha256':c['inlets'][model]['sha256']}
            signatures[cid][model]=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
        check_existing(cid,{'model_signatures':signatures})
        checks.append({'case_id':cid,'geometry_id':gid,'S_height_reduction':expected[0],'full_stenosis_length_m':expected[1],'Umean_m_per_s':expected[2],'q_m2_per_s':c['target_q_m2_per_s'],'N':100,'dt_s':c['dt_s'],'ramp_steps':c['ramp_steps'],'ramp_time_s':c['ramp_time_s'],'monitor_steps':c['monitor_steps'],'maximum_steps':c['maximum_steps'],'numerical_settings':c['numerical_settings'],'status':'PASS_OFFLINE_INPUT_CHECKS'})
    dump(ROOT/'config/next20/input_checks.json',{'cases':checks,'geometry_stencils':geometries,'no_simulations_run':True,'note':'Mach estimates and relaxation/stencil checks do not guarantee convergence; original per-step validity checks and original 15 s physical cap remain authoritative.'})
    files=[p for folder in ('scripts/next20','config/next20/cases') for p in (ROOT/folder).rglob('*') if p.is_file()]
    files += [ROOT/'submit_next20.sh',ROOT/'config/next20/authorization.json',ROOT/'config/next20/input_checks.json']
    files += [ROOT/f'scripts/.build/next20/solver_{scale}_gpu' for scale in (1,2,4)]
    for cid in ALLOWED:files += [ROOT/'cases'/cid/name for name in ('config.json','execution_config.json','geometry.png')]
    files += [ROOT/'config/remaining/preparation.json',ROOT/'config/remaining/status.json',ROOT/'case_plan.csv',ROOT/'config/simulation.json']
    files += [ROOT.parent/'validation/gpu_compatibility_check/build/cy_steady/gpu/core.a',ROOT.parent/'validation/gpu_compatibility_check/alternative_openlb/build/deps/libtinyxml.a',ROOT.parent/'validation/gpu_compatibility_check/alternative_openlb/build/deps/libz.a']
    artifacts={**previous['artifacts'],**{str(p):sha(p) for p in files}}
    prepared={'status':'PREPARED_COMPILED_OFFLINE','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorized_cases':list(ALLOWED),'preserved_accepted_cases':list(PRESERVED),'excluded_pending_cases':['case_003'],'artifacts':artifacts,'protected_existing':protected,'preserved_dataset_rows':preserved,'initial_dataset_sha256':sha(ROOT/'dataset.csv'),'model_signatures':signatures,'CUDA_images':images,'CFD_executed_during_preparation':False,'wall_time_timeout':None,'physical_time_limit_s':15.,'one_active_solver':True,'source_change':'Isolated batch scope/plan guard extended to 013--032; solver body unchanged. Mach-based timestep scale supports 1/2/4 without changing SI physics or startup duration.'}
    dump(ROOT/'config/next20/preparation.json',prepared)
    for cid in ALLOWED:
        p=ROOT/'cases'/cid/'next20_provenance.json'
        if p.exists():raise ValueError('Existing provenance preserved; review before preparing again')
        dump(p,{'preparation_sha256':sha(ROOT/'config/next20/preparation.json'),'model_signatures':signatures[cid],'authorization':str(ROOT/'config/next20/authorization.json'),'provisional':True})
    protect_preserved(prepared)
    for c in checks:print(c['case_id'],'S',c['S_height_reduction'],'U',c['Umean_m_per_s'],'dt',c['dt_s'],'Mach',c['numerical_settings']['estimated_Mach'],'PASS')
    print('FROZEN: 20 pairs/40 GPU simulations before verified reuse; all prior accepted data and excluded case_003 preserved. No simulation executed.')

if __name__=='__main__':main()
