"""Freeze a narrowed continuation using unchanged, compiled production solvers."""
import ast
import csv
import datetime
import sys
from pathlib import Path
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'batch'))
from common import ROOT,read,dump,sha
from checks import ALLOWED,verify,check_case,check_existing,protect_preserved
from wall_stress import stencil_setup_checks


def main():
    old=read(ROOT/'config/batch/preparation.json')
    verify(old['artifacts'])
    with (ROOT/'dataset.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    if sorted(r['case_id'] for r in rows)!=['case_001','case_002']:raise ValueError('Expected only accepted cases 001--002 before this first continuation')
    preserved={r['case_id']:r for r in rows}
    for case_id,status in (('case_001','PASS_PROVISIONAL_TRIAL_PAIR'),('case_002','PASS_BATCH_PAIR')):
        case=ROOT/'cases'/case_id
        if read(case/'metrics.json')['status']!=status:raise ValueError('Accepted result status changed: '+case_id)
        for model in ('newtonian','carreau_yasuda'):
            folder=case/model;m=read(folder/'metrics.json')
            if m.get('passed') is not True or m.get('solver_exit_code')!=0:raise ValueError('Accepted model missing: '+case_id)
            verify({str(folder/n):h for n,h in m['output_sha256'].items()})
    # Pure preservation hashes, without analysing or replaying case_003.
    protected=[p for case_id in ('case_001','case_002','case_003') for p in (ROOT/'cases'/case_id).rglob('*') if p.is_file()]
    for folder in ('scripts/case003_cy_half_dt','config/case003_cy_half_dt','scripts/.build/case003_cy_half_dt'):
        protected.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    protected.extend(p for p in (ROOT/'logs').glob('case003_cy_half_dt*') if p.is_file())
    protected.extend(p for p in (ROOT/'logs/case003_cy_half_dt').rglob('*') if p.is_file())
    protected.extend(ROOT/p for p in ('submit_case003_cy_half_dt.sh','config/batch/status.json','config/batch/submission.json'))
    protected={str(p):sha(p) for p in protected}
    for p in (ROOT/'scripts/remaining').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in (ROOT/'submit_remaining.sh',ROOT/'scripts/remaining/tmux_entry.sh'):subprocess.run(['bash','-n',str(p)],check=True)
    images={}
    for scale in (1,2):
        binary=ROOT/f'scripts/.build/batch/solver_{scale}_gpu'
        image=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
        if 'sm_80' not in image:raise ValueError('Existing production CUDA image missing')
        images[str(scale)]=image.splitlines()
    checks=[];geometries={}
    preliminary={'model_signatures':{cid:old['model_signatures'][cid] for cid in ALLOWED}}
    for case_id in ALLOWED:
        c=check_case(case_id);check_existing(case_id,preliminary)
        gid=c['geometry_id']
        if gid not in geometries:geometries[gid]=stencil_setup_checks()
        checks.append({'case_id':case_id,'geometry_id':gid,'S_height_reduction':c['geometry']['height_reduction_fraction'],'full_stenosis_length_m':c['full_stenosis_length_m'],'Umean_m_per_s':c['Umean_m_per_s'],'q_m2_per_s':c['target_q_m2_per_s'],'N':100,'dx_m':c['dx_m'],'dt_s':c['dt_s'],'ramp_time_s':c['ramp_time_s'],'ramp_steps':c['ramp_steps'],'monitor_steps':c['monitor_steps'],'maximum_steps':c['maximum_steps'],'numerical_settings':c['numerical_settings'],'status':'PASS_OFFLINE_INPUT_CHECKS'})
    dump(ROOT/'config/remaining/input_checks.json',{'cases':checks,'geometry_stencils':geometries,'no_simulations_run':True,'note':'Estimated Mach and full-law relaxation checks do not guarantee convergence. Existing per-step runtime checks and 15 s physical cap remain authoritative.'})
    files=[p for p in (ROOT/'scripts/remaining').rglob('*') if p.is_file()]
    files += [ROOT/'submit_remaining.sh',ROOT/'config/remaining/authorization.json',ROOT/'config/remaining/input_checks.json',ROOT/'case_plan.csv',ROOT/'config/simulation.json',ROOT/'config/batch/preparation.json']
    artifacts={**old['artifacts'],**{str(p):sha(p) for p in files}}
    prepared={'status':'PREPARED_REUSING_FROZEN_PRODUCTION_BINARIES','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorized_cases':list(ALLOWED),'excluded_pending_cases':['case_003'],'preserved_accepted_cases':['case_001','case_002'],'production_preparation_sha256':sha(ROOT/'config/batch/preparation.json'),'artifacts':artifacts,'protected_existing':protected,'preserved_dataset_rows':preserved,'initial_dataset_sha256':sha(ROOT/'dataset.csv'),'model_signatures':preliminary['model_signatures'],'CUDA_images':images,'CFD_executed_during_preparation':False,'wall_time_timeout':None,'physical_time_limit_s':15.,'one_active_solver':True}
    dump(ROOT/'config/remaining/preparation.json',prepared);protect_preserved(prepared)
    for c in checks:print(c['case_id']+' '+str(c['full_stenosis_length_m'])+' m; U='+str(c['Umean_m_per_s'])+' m/s; dt='+str(c['dt_s'])+' s; estimated Mach='+format(c['numerical_settings']['estimated_Mach'],'.6g')+'; PASS')
    print('FROZEN: 9 cases/18 production GPU simulations before verified reuse; original binaries, tolerances, startup and stopping criteria unchanged. No simulation executed.')

if __name__=='__main__':main()
