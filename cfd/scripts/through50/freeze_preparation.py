"""Freeze only cases 021--050; preserve accepted and excluded pending work."""
import ast
import csv
import datetime
import hashlib
import json
import re
import subprocess
from common import ROOT,ALLOWED,PRESERVED,EXCLUDED,read,dump,sha
from checks import verify,check_case,check_existing,protect_preserved
from wall_stress import stencil_setup_checks
from pending_index import seed_historical


def main():
    previous=read(ROOT/'config/through40/preparation.json');verify(previous['artifacts']);verify(previous['protected_existing'])
    # Only establish that the prior batch is terminal; do not inspect pending runs.
    if read(ROOT/'config/through40/status.json')['status'] not in ('FAILED','COMPLETED'):raise ValueError('Prior batch is not terminal')
    with (ROOT/'dataset.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    if sorted(r['case_id'] for r in rows)!=sorted(PRESERVED) or set(r['case_id'] for r in rows)&set(EXCLUDED):raise ValueError('Accepted/pending dataset preservation set differs')
    preserved={r['case_id']:r for r in rows};protected=dict(previous['protected_existing'])
    historical_pending=seed_historical()
    policy_test=read(ROOT/'logs/through50/policy_tests.json')
    if policy_test['status']!='PASS_OFFLINE_POLICY_CHECKS' or policy_test['CFD_executed'] is not False:raise ValueError('Pending-policy offline verification missing')
    for cid in PRESERVED:
        case=ROOT/'cases'/cid;expected='PASS_PROVISIONAL_TRIAL_PAIR' if cid=='case_001' else 'PASS_BATCH_PAIR'
        if read(case/'metrics.json')['status']!=expected:raise ValueError('Accepted pair status changed: '+cid)
        for model in ('newtonian','carreau_yasuda'):
            folder=case/model;m=read(folder/'metrics.json')
            if m.get('passed') is not True or m.get('solver_exit_code')!=0:raise ValueError('Accepted model missing: '+cid)
            verify({str(folder/name):h for name,h in m['output_sha256'].items()})
        protected.update({str(p):sha(p) for p in case.rglob('*') if p.is_file()})
    # Preservation hashes only: no reading or interpreting excluded convergence/fields.
    for cid in EXCLUDED:protected.update({str(p):sha(p) for p in (ROOT/'cases'/cid).rglob('*') if p.is_file()})
    for folder in ('scripts/through40','config/through40','logs/through40','scripts/.build/through40'):
        protected.update({str(p):sha(p) for p in (ROOT/folder).rglob('*') if p.is_file()})
    for p in (ROOT/'logs').glob('through40_017_040_*.master.log'):protected[str(p)]=sha(p)
    protected[str(ROOT/'submit_through40.sh')]=sha(ROOT/'submit_through40.sh')
    for p in (ROOT/'scripts/through40/solver').glob('*.h'):
        if p.name!='authorized_cases.h' and sha(p)!=sha(ROOT/'scripts/through50/solver'/p.name):raise ValueError('Solver header changed: '+p.name)
    for name in ('postprocess.py','wall_stress.py'):
        if sha(ROOT/'scripts/through40'/name)!=sha(ROOT/'scripts/through50'/name):raise ValueError('Acceptance/WSS implementation changed: '+name)
    oldpair=(ROOT/'scripts/through40/pair_checks.py').read_text();newpair=(ROOT/'scripts/through50/pair_checks.py').read_text()
    if oldpair[oldpair.index('    configs='):oldpair.index("    return {'passed':")]!=newpair[newpair.index('    configs='):newpair.index("    return {'passed':")]:raise ValueError('Pair numerical evidence checks changed')
    if oldpair[oldpair.index('def append_dataset'): ]!=newpair[newpair.index('def append_dataset'): ]:raise ValueError('Accepted append safeguards changed')
    old=(ROOT/'scripts/through40/solver/through40.cpp').read_text();new=(ROOT/'scripts/through50/solver/through50.cpp').read_text();tail='  physical::Q=meanVelocity*physical::H;'
    normalized=new[new.index(tail):].replace('Authorized cases 041 through 050 GPU batch','Authorized cases 033 through 040 GPU batch')
    if old[old.index(tail):]!=normalized:raise ValueError('Solver physics, initialization, boundaries, exports or validity/convergence checks changed')
    for p in (ROOT/'scripts/through50').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in (ROOT/'submit_through50.sh',ROOT/'scripts/through50/tmux_entry.sh',ROOT/'scripts/through50/build_solver.sh'):subprocess.run(['bash','-n',str(p)],check=True)
    images={}
    for build in ('next20','through40','through50'):
        for scale in (1,2,4):
            binary=ROOT/f'scripts/.build/{build}/solver_{scale}_gpu'
            image=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
            if 'sm_80' not in image:raise ValueError('CUDA image missing: '+str(binary))
            images[f'{build}_{scale}']=image.splitlines()
    methods={str(p):sha(p) for folder in ('scripts/through50/solver','scripts/through50','scripts/next20/solver','scripts/through40/solver') for p in (ROOT/folder).iterdir() if p.is_file()}
    def case_table(path):
        return {int(n):(float(s),float(l),float(u),int(scale)) for n,s,l,u,scale in re.findall(r'\{(\d+), ([\deE.+-]+), ([\deE.+-]+), ([\deE.+-]+), (\d+)\}',path.read_text())}
    old_table=case_table(ROOT/'scripts/next20/solver/authorized_cases.h');middle_table=case_table(ROOT/'scripts/through40/solver/authorized_cases.h');new_table=case_table(ROOT/'scripts/through50/solver/authorized_cases.h')
    if set(new_table)!=set(range(41,51)):raise ValueError('New native case guard scope differs')
    signatures={};checks=[];geometries={}
    for cid in ALLOWED:
        c=check_case(cid);number=int(cid[-3:]);expected=(c['geometry']['height_reduction_fraction'],c['full_stenosis_length_m'],c['Umean_m_per_s'],c['timestep_scale'])
        if (old_table if number<=32 else middle_table if number<=40 else new_table)[number]!=expected:raise ValueError('Native guard differs from production plan: '+cid)
        if number<=40 and (c!=read(ROOT/f"config/{'next20' if number<=32 else 'through40'}/cases/{cid}.json")):raise ValueError('Reused planned production inputs changed: '+cid)
        gid=c['geometry_id']
        if gid not in geometries:geometries[gid]=stencil_setup_checks()
        signatures[cid]={}
        for model in ('newtonian','carreau_yasuda'):
            value={'methods':methods,'case':c,'binary_sha256':sha(ROOT/c['solver_path']),'model':model,'inlet_sha256':c['inlets'][model]['sha256']}
            signatures[cid][model]=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
        check_existing(cid,{'model_signatures':signatures})
        checks.append({'case_id':cid,'geometry_id':gid,'S_height_reduction':expected[0],'full_stenosis_length_m':expected[1],'Umean_m_per_s':expected[2],'q_m2_per_s':c['target_q_m2_per_s'],'N':100,'dt_s':c['dt_s'],'ramp_steps':c['ramp_steps'],'ramp_time_s':c['ramp_time_s'],'monitor_steps':c['monitor_steps'],'maximum_steps':c['maximum_steps'],'solver_path':c['solver_path'],'numerical_settings':c['numerical_settings'],'status':'PASS_OFFLINE_INPUT_CHECKS'})
    dump(ROOT/'config/through50/input_checks.json',{'cases':checks,'geometry_stencils':geometries,'no_simulations_run':True,'note':'Preflight estimates do not guarantee convergence. Original per-step validity checks and 15 s physical cap remain authoritative.'})
    files=[p for folder in ('scripts/through50','config/through50/cases') for p in (ROOT/folder).rglob('*') if p.is_file()]
    files += [ROOT/'submit_through50.sh',ROOT/'config/through50/authorization.json',ROOT/'config/through50/input_checks.json',ROOT/'logs/through50/policy_tests.json']
    files += [ROOT/f'scripts/.build/through50/solver_{scale}_gpu' for scale in (1,2,4)]
    for cid in ALLOWED:files += [ROOT/'cases'/cid/name for name in ('config.json','execution_config.json','geometry.png')]
    files += [ROOT/'config/through40/preparation.json',ROOT/'config/through40/status.json',ROOT/'case_plan.csv',ROOT/'config/simulation.json']
    files += [ROOT.parent/'validation/gpu_compatibility_check/build/cy_steady/gpu/core.a',ROOT.parent/'validation/gpu_compatibility_check/alternative_openlb/build/deps/libtinyxml.a',ROOT.parent/'validation/gpu_compatibility_check/alternative_openlb/build/deps/libz.a']
    artifacts={**previous['artifacts'],**{str(p):sha(p) for p in files}}
    prepared={'status':'PREPARED_COMPILED_OFFLINE','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorized_cases':list(ALLOWED),'preserved_accepted_cases':list(PRESERVED),'excluded_pending_cases':list(EXCLUDED),'artifacts':artifacts,'protected_existing':protected,'preserved_dataset_rows':preserved,'preserved_pending_rows':{x['case_id']+'/'+x['model']:x for x in historical_pending},'initial_pending_index_sha256':sha(ROOT/'pending_review.csv'),'initial_dataset_sha256':sha(ROOT/'dataset.csv'),'model_signatures':signatures,'CUDA_images':images,'CFD_executed_during_preparation':False,'wall_time_timeout':None,'physical_time_limit_s':15.,'one_active_solver':True,'source_change':'Existing production inputs/binaries reused for 021--040; new native case guard 041--050. Solver body/headers and numerical thresholds unchanged. Explicit evidence-based PENDING_REVIEW classifier changes batch disposition only.'}
    dump(ROOT/'config/through50/preparation.json',prepared)
    for cid in ALLOWED:
        p=ROOT/'cases'/cid/'through50_provenance.json'
        if p.exists():raise ValueError('Existing provenance preserved; review before repeating preparation')
        dump(p,{'preparation_sha256':sha(ROOT/'config/through50/preparation.json'),'model_signatures':signatures[cid],'authorization':str(ROOT/'config/through50/authorization.json'),'production_inputs_origin':'Reused prepared production settings' if int(cid[-3:])<=40 else 'Prepared from immutable case plan','provisional':True})
    protect_preserved(prepared)
    for c in checks:print(c['case_id'],'S',c['S_height_reduction'],'U',c['Umean_m_per_s'],'dt',c['dt_s'],'Mach',c['numerical_settings']['estimated_Mach'],'PASS')
    print('FROZEN: 30 pairs/60 GPU simulations before verified reuse; accepted and excluded pending results preserved. No simulation executed.')

if __name__=='__main__':main()
