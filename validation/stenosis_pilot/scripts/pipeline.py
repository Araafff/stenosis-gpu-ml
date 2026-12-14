"""Sequential preparation, hard control gates, pilot runs and saved-data checks."""
import argparse,ast,fcntl,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from common import ROOT,CONFIG,read_csv,dump,sha,law
from diagnose import main as diagnose,preserve
from reference import prepare as references
from wall_stress import rotated_test,stencil_setup_checks


def command(args,log):
    print('\nEXEC:', ' '.join(map(str,args)),flush=True)
    with (ROOT/'logs'/log).open('a') as stream:
        process=subprocess.Popen(list(map(str,args)),cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in process.stdout:
                print(line,end='',flush=True);stream.write(line);stream.flush()
        except BaseException:
            if process.poll() is None:
                process.terminate();process.wait()
            raise
        return process.wait()


def signature():
    paths=[ROOT/'config/pilot.json',*(ROOT/'src').glob('*'),ROOT/'build/stenosis_flow']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()}


def prepare(build=True):
    diagnose()
    for path in (ROOT/'scripts').glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    subprocess.run(['bash','-n',str(ROOT/'run_pilot.sh')],check=True)
    references()
    error=rotated_test();dump(ROOT/'logs/rotated_WSS_check.json',{'status':'PASS','maximum_absolute_error_Pa':error,'angles_rad':[0,.17,.55,1.1,1.9],'checks':'both walls, quadratic velocity reconstruction and complete tensor projection'})
    dump(ROOT/'logs/wall_stencil_checks.json',{'status':'PASS','geometry_only':True,'cases':stencil_setup_checks()})
    if build:
        if command(['bash','scripts/build.sh'],'build_execution.log'):
            print((ROOT/'logs/compilation.log').read_text()[-10000:],file=sys.stderr)
            raise RuntimeError('CPU build failed; see logs/compilation.log')
    with (ROOT/'logs/installed_model_probe.csv').open('w') as output:
        subprocess.run([str(ROOT/'build/model_probe')],stdout=output,check=True,cwd=ROOT)
    probe=read_csv(ROOT/'logs/installed_model_probe.csv')
    for model in ('Newtonian','CY'):
        p=probe.loc[probe.model==model]
        np.testing.assert_allclose(p.OpenLB_dynamic_viscosity_Pa_s,law(p.shear_rate_per_s,model),rtol=1e-12,atol=1e-14)
    geometries=[]
    reduction_config=CONFIG['geometry']['height_reduction_fraction']
    for name,n,reduction,domain in [('control',100,0.,'base'),('N50',50,reduction_config,'base'),('N100',100,reduction_config,'base'),('N200',200,reduction_config,'base'),('extended',200,reduction_config,'extended')]:
        directory=ROOT/'logs/geometry_checks'/name
        args=[ROOT/'build/stenosis_flow',n,'CY',reduction,domain,directory,ROOT/f'config/inlets/CY_N{n}.dat','--inspect',CONFIG['threads']]
        if command(args,f'geometry_{name}.log'):raise RuntimeError(f'Geometry/backend inspection failed: {name}')
        audit=read_csv(directory/'wall_link_audit.csv')
        np.testing.assert_allclose(audit.analytical_fraction,audit.OpenLB_fraction,rtol=0,atol=1e-9)
        geometries.append({'case':name,'N':n,'checked_bulk_wall_links':len(audit),'status':'PASS','time_steps_executed':0})
    count=preserve()
    result={'status':'PREPARED','flow_simulations_executed':False,'model_probe':'PASS','independent_inlets':'PASS','rotated_WSS':'PASS','geometry_checks':geometries,'protected_files_unchanged':count,'source_signature':signature(),'control_gate_cleared':False}
    if command([sys.executable,'scripts/plot_results.py','--geometry-only'],'geometry_plot.log'):
        raise RuntimeError('Geometry preview failed')
    dump(ROOT/'logs/preparation_checks.json',result)
    if not (ROOT/'results/controls').exists():
        dump(ROOT/'results/pilot_status.json',{'status':'PREPARED_NOT_RUN','flow_simulations_executed':False,'control_gate_cleared':False,'awaiting':'User execution of run_pilot.sh'})
    from cleanup import cleanup
    cleanup()
    print('\nPREPARATION PASS. No flow time steps have been executed. Both new controls still must pass before stenosis.',flush=True)
    return result


def run_case(kind,model,n):
    from compare import case_dir
    from postprocess import analyse
    directory=case_dir(kind,model,n);directory.mkdir(parents=True,exist_ok=True)
    identity=signature();identity['inlet']=sha(ROOT/f'config/inlets/{model}_N{n}.dat')
    marker=directory/'execution_identity.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:
        raise RuntimeError(f'{directory}: code/configuration changed. Preserve this case and use a new case directory before restarting.')
    dump(marker,identity)
    dump(directory/'physical_configuration.json',CONFIG)
    status=directory/'run_status.json'
    complete=status.exists() and json.loads(status.read_text())['converged']
    if not complete:
        args=[ROOT/'build/stenosis_flow',n,model,0. if kind=='controls' else CONFIG['geometry']['height_reduction_fraction'],'extended' if kind=='extended' else 'base',directory,ROOT/f'config/inlets/{model}_N{n}.dat','--run',CONFIG['threads']]
        code=command(args,f'{kind}_{model}_N{n}.log')
        if code and not (directory/'raw_field.csv').exists():raise RuntimeError(f'{kind} {model} N{n} stopped with exit {code}. Existing logs/checkpoints retained.')
    metrics=analyse(directory,model,control=kind=='controls')
    if not metrics['passed']:raise RuntimeError(f'{kind} {model} N{n} failed a steady/physical/control gate; retained and marked incomplete.')
    return metrics


def execute():
    from compare import grid,domain
    from validate import final_audit
    results=[]
    for model in ('Newtonian','CY'):results.append(run_case('controls',model,100))
    dump(ROOT/'results/control_gate.json',{'status':'PASS','both_independent_controls_passed':True,'same_phase_and_poststream_law_checks_passed':True,'full_velocity_WSS_pressure_viscosity_and_adjacent_step_checks_passed':True})
    print('\nCONTROL GATE PASSED. Starting the stenosis pair sequentially at N50, N100 and N200.',flush=True)
    for n in CONFIG['resolutions']:
        for model in ('Newtonian','CY'):results.append(run_case('stenosis',model,n))
    sensitivity=grid()
    if command([sys.executable,'scripts/plot_results.py'],'plotting.log'):raise RuntimeError('Saved-data plotting failed')
    if not sensitivity['checks'] or not all(sensitivity['checks'].values()):raise RuntimeError('Grid sensitivity failed. Keep figures/results; pilot incomplete; no forced pass.')
    for model in ('Newtonian','CY'):results.append(run_case('extended',model,200))
    sensitivity=domain()
    if not sensitivity['passed']:raise RuntimeError('Domain sensitivity failed. Enlarge domain and reassess before a complete pilot claim.')
    final_audit()
    from cleanup import cleanup
    cleanup()
    dump(ROOT/'results/pilot_status.json',{'status':'PASS','controls_passed':True,'grid_sensitivity_passed':True,'domain_sensitivity_passed':True,'asymptotic_convergence_proven':False,'completed_cases':len(results)})
    print('\nPILOT PASS for the configured sensitivity criteria. No asymptotic convergence claim.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    with (ROOT/'build/run.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another pilot launcher is already running')
        prepare()
        if not args.prepare_only:execute()
    print('Outputs:',ROOT/'results','; PNG figures:',ROOT/'figures','; logs:',ROOT/'logs')


if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as error:
        dump(ROOT/'results/pilot_status.json',{'status':'INCOMPLETE','reason':str(error) or 'Interrupted; numerical checkpoint may be resumed','success_claimed':False})
        print(f'PILOT INCOMPLETE: {error}',file=sys.stderr,flush=True)
        raise SystemExit(2)
