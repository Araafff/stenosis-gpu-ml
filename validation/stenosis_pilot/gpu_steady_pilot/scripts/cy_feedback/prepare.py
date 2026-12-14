"""Record provenance and existing evidence. Offline preparation; never runs CFD."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
PIN='4b911c38b0f94b52eaed8639900aefa38910b687'
ALT=Path('/home/exouser/project/validation/gpu_compatibility_check/alternative_openlb')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(2**20),b''):h.update(block)
    return h.hexdigest()


def dump(path,value):
    # Keep scalars typed: a NumPy value is converted to its native counterpart.
    def native(v):
        if hasattr(v,'item'):return v.item()
        raise TypeError('Unsupported JSON type: '+type(v).__name__)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=native)+'\n')


def main():
    config=json.loads((ROOT/'config/cy_feedback/diagnostic.json').read_text())
    old=json.loads((ROOT/'build/grid_domain/preparation.json').read_text())
    original=[*sorted((ROOT/'src/grid_domain').glob('*')),ROOT/'config/grid_domain/pilot_config.h',
              ROOT/'config/grid_domain/inlets/CY_N100.dat',ROOT/'build/grid_domain/N100/steady_gpu']
    for path in original:
        if sha(path)!=old['artifact_sha256'][str(path)]:raise ValueError('Original build provenance changed: '+str(path))
    for path in (ROOT/'src/grid_domain').glob('*.h'):
        if path.name!='cuda_end_boundaries.h' and sha(path)!=sha(ROOT/'src/cy_feedback'/path.name):raise ValueError('Physics/header changed: '+path.name)
    # Verify that FD arithmetic is byte-identical after removing observer-only writes.
    observed=(ROOT/'src/cy_feedback/cuda_end_boundaries.h').read_text()
    begin=observed.index('  // Record actual FD arguments before reconstruction;')
    end=observed.index('  cell.template setField<descriptors::OMEGA>(omega);',begin)
    observed=observed[:begin]+observed[end:]
    observed=observed.replace('using parameters=typename visco::CarreauYasuda::parameters::template include<feedback::OBSERVE_STEP>;', 'using parameters=visco::CarreauYasuda::parameters;')
    if observed!=(ROOT/'src/grid_domain/cuda_end_boundaries.h').read_text():raise ValueError('FD solver arithmetic changed')
    if sha(ROOT/'config/cy_feedback/pilot_config.h')!=sha(ROOT/'config/grid_domain/pilot_config.h'):
        raise ValueError('Physics, timestep or tolerances changed')
    prior=ROOT/config['prior_run'];newtonian=ROOT/config['accepted_newtonian']
    old_status=json.loads((prior/'run_status.json').read_text())
    prior_config=json.loads((prior/'run_configuration.json').read_text())
    if old_status['steps']!=3750000 or old_status['status']!='NONCONVERGED_MAX_PHYSICAL_TIME':
        raise ValueError('Unexpected prior CY terminal state')
    if json.loads((newtonian/'metrics.json').read_text())['passed'] is not True:
        raise ValueError('Previously accepted Newtonian result not confirmed')
    command=json.loads((prior/'command.json').read_text())
    if command['source_signature']!=old['solver_signatures']['100'] or command['solver_sha256']!=sha(ROOT/'build/grid_domain/N100/steady_gpu'):
        raise ValueError('Saved CY source/build does not match')
    git=subprocess.check_output(['git','-C',str(ALT/'source'),'rev-parse','HEAD'],text=True).strip()
    if git!=PIN:raise ValueError('Wrong OpenLB checkout')
    rows=list(csv.DictReader((prior/'convergence_history.csv').open()))
    fields=('step','time_s','velocity_relative_L2_change','viscosity_relative_L2_change',
            'single_step_viscosity_relative_L2_change','poststream_law_residual_over_mu0')
    evidence={'prior_terminal_status':old_status,'prior_physical_configuration':prior_config,
              'saved_case_files':[p.name for p in sorted(prior.iterdir()) if p.is_file()],
              'restart_available':False,'restart_reason':config['restart_reason'],
              'monitor_samples':[{k:float(row[k]) for k in fields} for row in rows if float(row['time_s']) in (2.,4.,15.)]}
    for field in fields[4:]:
        values=[float(row[field]) for row in rows[-20:]]
        evidence[field+'_last_20_range']=[min(values),max(values)]
    dump(ROOT/'build/cy_feedback/saved_evidence.json',evidence)
    binary=ROOT/'build/cy_feedback/feedback_gpu'
    images=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
    if '.sm_80.' not in images:raise ValueError('No compiled sm_80 GPU image')
    protected=[*original,*[p for folder in (prior,newtonian) for p in folder.iterdir() if p.is_file()],
               ROOT/'build/grid_domain/preparation.json',
               Path('/home/exouser/project/validation/gpu_compatibility_check/build/cy_steady/gpu/core.a'),
               ALT/'build/deps/libtinyxml.a',ALT/'build/deps/libz.a']
    for name in ('core/superLattice.h','core/superLattice.hh','dynamics/nonNewtonianBGKdynamics.h',
                 'dynamics/lbm.h','dynamics/lbm.cse.h'):
        protected.append(ALT/'source/src'/name)
    baseline=ROOT/config['baseline_run']
    if json.loads((baseline/'result.json').read_text())['status']!='DIAGNOSTIC_COMPLETE_TWO_STEP_PATTERN_DETECTED':raise ValueError('Baseline not confirmed')
    protected += [p for p in baseline.iterdir() if p.is_file()]
    old_observer=json.loads((ROOT/'build/cy_oscillation/preparation.json').read_text())
    for path,h in old_observer['artifact_sha256'].items():
        if sha(path)!=h:raise ValueError('Baseline observer source changed: '+path)
        protected.append(Path(path))
    for name in ('core/blockLattice.hh','core/platform/gpu/cuda/column.h','utilities/finiteDifference2D.h','utilities/finiteDifference.h','boundary/boundaryPostProcessors2D.hh'):
        protected.append(ALT/'source/src'/name)
    artifacts=[p for folder in ('src/cy_feedback','config/cy_feedback','scripts/cy_feedback')
               for p in (ROOT/folder).iterdir() if p.is_file()]
    artifacts += [binary,ROOT/'scripts/build_cy_feedback.sh',ROOT/'run_cy_feedback_check.sh',
                  ROOT/'build/cy_feedback/saved_evidence.json']
    dump(ROOT/'build/cy_feedback/preparation.json',{
        'status':'PREPARED_AND_COMPILED_ONLY','prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'simulations_executed':False,'GPU_queries_executed':False,'OpenLB_commit':PIN,
        'cuda_images':images.splitlines(),'solver_code_changes':'No numerical correction or setting change. Only observation fields, native pre-boundary observer, and FD argument recording in the isolated copy. FD arithmetic verified unchanged.',
        'protected_sha256':{str(p):sha(p) for p in protected},
        'artifact_sha256':{str(p):sha(p) for p in artifacts},'diagnostic':config})
    print('PREPARED_AND_COMPILED_ONLY: no GPU query or CFD execution; original N100 build/results preserved.')


if __name__=='__main__':main()
