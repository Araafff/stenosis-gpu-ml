"""Freeze the last ten cases and check the unchanged production numerical policy."""

import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from common import ROOT, ALLOWED, PRESERVED, EXCLUDED, read, dump, sha
from checks import check_case, protect_preserved, verify
from wall_stress import stencil_setup_checks
from pending_index import read_rows


def main():
    previous = ROOT/'scripts/through50'
    here = ROOT/'scripts/final10'
    for name in ('postprocess.py','wall_stress.py','review_policy.py','pair_checks.py'):
        if (previous/name).read_bytes() != (here/name).read_bytes():
            raise ValueError(f'Numerical acceptance/postprocessing changed: {name}')
    for source in (previous/'solver').glob('*.h'):
        if source.name != 'authorized_cases.h' and sha(source) != sha(here/'solver'/source.name):
            raise ValueError(f'Solver header changed: {source.name}')
    tail = '  physical::Q=meanVelocity*physical::H;'
    old = (previous/'solver/through50.cpp').read_text().split(tail,1)[1]
    new = (here/'solver/final10.cpp').read_text().split(tail,1)[1]
    if old.replace('041 through 050','051 through 060') != new:
        raise ValueError('Numerical solver body changed')
    for source in here.glob('*.py'):
        ast.parse(source.read_text(), filename=str(source))
    for source in (ROOT/'submit_final10.sh',here/'build_solver.sh',here/'tmux_entry.sh'):
        subprocess.run(['bash','-n',str(source)],check=True)

    with (ROOT/'dataset.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if {row['case_id'] for row in rows} != set(PRESERVED):
        raise ValueError('Accepted rows changed during preparation')
    pending = read_rows()
    protected = {}
    for cid in (*PRESERVED,*EXCLUDED):
        for source in (ROOT/'cases'/cid).rglob('*'):
            if source.is_file():
                protected[str(source)] = sha(source)
    # Keep the completed batch's terminal status and implementation immutable.
    for folder in ('scripts/through50','config/through50'):
        for source in (ROOT/folder).rglob('*'):
            if source.is_file():
                protected[str(source)] = sha(source)

    images = {}
    artifacts = {}
    prior = read(ROOT/'config/through50/preparation.json')
    for name in ('validation/gpu_compatibility_check/build/cy_steady/gpu/core.a',
                 'validation/gpu_compatibility_check/alternative_openlb/build/deps/libtinyxml.a',
                 'validation/gpu_compatibility_check/alternative_openlb/build/deps/libz.a'):
        source = ROOT.parent/name
        verify({str(source):prior['artifacts'][str(source)]})
        artifacts[str(source)] = sha(source)
    for scale in (1,2,4):
        binary = ROOT/f'scripts/.build/final10/solver_{scale}_gpu'
        image = subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
        if 'sm_80' not in image:
            raise ValueError('Missing GPU code image')
        images[str(scale)] = image.splitlines()
        artifacts[str(binary)] = sha(binary)
    methods = {str(source):sha(source) for source in here.rglob('*') if source.is_file()}
    signatures = {}
    checks = []
    geometry_checks = {}
    table = (here/'solver/authorized_cases.h').read_text()
    entries = {int(n):(float(s),float(length),float(u),int(scale)) for n,s,length,u,scale in
               re.findall(r'\{(\d+), ([\deE.+-]+), ([\deE.+-]+), ([\deE.+-]+), (\d+)\}',table)}
    if set(entries) != set(range(51,61)):
        raise ValueError('Compiled case table includes missing or extra cases')
    for cid in ALLOWED:
        config = check_case(cid)
        expected = (config['geometry']['height_reduction_fraction'],config['full_stenosis_length_m'],
                    config['Umean_m_per_s'],config['timestep_scale'])
        if entries[int(cid[-3:])] != expected:
            raise ValueError('Native case table differs from preflight')
        if config['geometry_id'] not in geometry_checks:
            geometry_checks[config['geometry_id']] = stencil_setup_checks()
        signatures[cid] = {}
        for model in ('newtonian','carreau_yasuda'):
            value = {'methods':methods,'case':config,'binary_sha256':sha(ROOT/config['solver_path']),
                     'model':model,'inlet_sha256':config['inlets'][model]['sha256']}
            signatures[cid][model] = hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
            source = ROOT/config['inlets'][model]['path']
            artifacts[str(source)] = sha(source)
        checks.append({'case_id':cid,'dt_s':config['dt_s'],'ramp_time_s':config['ramp_time_s'],
                       'numerical_settings':config['numerical_settings'],'status':'PASS_OFFLINE_INPUT_CHECKS'})
        print(cid,'dt',config['dt_s'],'Mach',config['numerical_settings']['estimated_Mach'],
              'tau_range',[config['numerical_settings']['tau_min'],config['numerical_settings']['CY_tau_max']],flush=True)
        for name in ('config.json','execution_config.json','geometry.png'):
            source = ROOT/'cases'/cid/name
            artifacts[str(source)] = sha(source)

    dump(ROOT/'config/final10/input_checks.json',{'cases':checks,'geometry_stencils':geometry_checks,'no_simulations_run':True})
    for folder in ('scripts/final10','config/final10'):
        for source in (ROOT/folder).rglob('*'):
            if source.is_file():
                artifacts[str(source)] = sha(source)
    for source in (ROOT/'case_plan.csv',ROOT/'config/simulation.json',ROOT/'submit_final10.sh'):
        artifacts[str(source)] = sha(source)
    prepared = {'status':'PREPARED_COMPILED_OFFLINE','prepared_UTC':datetime.now(timezone.utc).isoformat(),
                'authorized_cases':list(ALLOWED),'preserved_accepted_cases':list(PRESERVED),
                'excluded_pending_cases':list(EXCLUDED),'artifacts':artifacts,'protected_existing':protected,
                'preserved_dataset_rows':{row['case_id']:row for row in rows},
                'preserved_pending_rows':{row['case_id']+'/'+row['model']:row for row in pending},
                'model_signatures':signatures,'CUDA_images':images,'CFD_executed_during_preparation':False,
                'source_change':'Native scope and exact case table 051--060 only; production numerical method, headers and acceptance thresholds unchanged.',
                'physical_time_limit_s':15.0,'wall_time_timeout':None}
    dump(ROOT/'config/final10/preparation.json',prepared)
    protect_preserved(prepared)
    print('Frozen exactly ten pairs / twenty sequential GPU simulations. No simulation executed.',flush=True)


if __name__ == '__main__':
    main()
