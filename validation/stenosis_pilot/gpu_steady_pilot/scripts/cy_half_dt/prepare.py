"""Offline provenance/conversion checks. Never query a GPU or run a flow executable."""
import datetime
import json
import subprocess
import numpy as np
from common import ROOT,read,sha,dump


def main():
    config=read(ROOT/'config/cy_half_dt/diagnostic.json')
    previous=read(ROOT/'build/cy_feedback/preparation.json')
    protected={**previous['protected_sha256'],**previous['artifact_sha256']}
    protected[str(ROOT/'build/cy_feedback/preparation.json')]=sha(ROOT/'build/cy_feedback/preparation.json')
    baseline=ROOT/config['baseline_run'];fullbase=ROOT/config['full_field_baseline']
    if read(baseline/'result.json')['status']!='DIAGNOSTIC_COMPLETE_FEEDBACK_STAGES_CAPTURED':raise ValueError('Baseline incomplete')
    for folder in (baseline,fullbase):
        for path in folder.iterdir():
            if path.is_file():protected[str(path)]=sha(path)
    for path,h in protected.items():
        if sha(path)!=h:raise ValueError('Prior source/build/result changed: '+path)
    for path in (ROOT/'src/cy_feedback').glob('*.h'):
        if path.name in ('point_trace.h','startup_ramp.h'):continue
        if sha(path)!=sha(ROOT/'src/cy_half_dt'/path.name):raise ValueError('Unexpected method/header change: '+path.name)
    old=(ROOT/'src/cy_feedback/startup_ramp.h').read_text()
    expected=old.replace('RAMP_STEPS=8192*','RAMP_STEPS=16384*').replace('FULL_TARGET_STEPS=4096*','FULL_TARGET_STEPS=8192*')
    if (ROOT/'src/cy_half_dt/startup_ramp.h').read_text()!=expected:raise ValueError('Unexpected startup change')
    old=(ROOT/'src/cy_feedback/point_trace.h').read_text()
    expected=old.replace('COUNT=64, FIRST=500000, SECOND=1000000, LIMIT=SECOND+COUNT-1','COUNT=64, FIRST=999937, SECOND=1999937, LIMIT=2000000')
    if (ROOT/'src/cy_half_dt/point_trace.h').read_text()!=expected:raise ValueError('Unexpected trace change')
    old=(ROOT/'config/cy_feedback/pilot_config.h').read_text()
    expected=old.replace('DT_N2=0.04','DT_N2=0.02').replace('MAX_TIME=15.0','MAX_TIME=4.0')
    if (ROOT/'config/cy_half_dt/pilot_config.h').read_text()!=expected:raise ValueError('Physics/acceptance settings changed')
    inlet=ROOT/'config/grid_domain/inlets/CY_N100.dat';values=np.loadtxt(inlet)
    if values.shape!=(101,2):raise ValueError('N100 inlet shape mismatch')
    np.testing.assert_allclose(np.trapezoid(values[:,1],values[:,0]),3e-5,rtol=1e-11,atol=0)
    dt=2e-6;dx=3e-5;rho=1060.;mu0=.16;muinf=.0035
    new=dict(dt_s=dt,dx_m=dx,ramp_steps=65536,ramp_time_s=65536*dt,monitor_steps=50000,monitor_interval_s=.1,
             physical_time_limit_s=4.,maximum_steps=2000000,nu_min_lattice=muinf/rho*dt/dx**2,
             nu_max_lattice=mu0/rho*dt/dx**2,lambda_lattice=8.2/dt,
             tau_min=.5+3*muinf/rho*dt/dx**2,tau_max=.5+3*mu0/rho*dt/dx**2,
             pressure_scale_Pa_per_rho_lattice=rho*(dx/dt)**2/3,
             maximum_inlet_u_lattice=float(values[:,1].max()*dt/dx))
    new.update(omega_min=1/new['tau_max'],omega_max=1/new['tau_min'])
    np.testing.assert_allclose(new['ramp_time_s'],.131072,rtol=0,atol=1e-15)
    assert new['tau_min']>.5 and new['omega_max']<2
    # Verify physical law and conversion over the full viscosity range, including g=0.
    g=np.r_[0.,np.geomspace(1e-12,1e6,1000)]
    physical=muinf+(mu0-muinf)*(1+(8.2*g)**.64)**((.2128-1)/.64)
    lattice=new['nu_min_lattice']+(new['nu_max_lattice']-new['nu_min_lattice'])*(1+(new['lambda_lattice']*(g*dt))**.64)**((.2128-1)/.64)
    np.testing.assert_allclose(lattice*rho*dx**2/dt,physical,rtol=1e-14,atol=1e-16)
    omega=1/(.5+3*lattice)
    np.testing.assert_allclose((1/omega-.5)/3*rho*dx**2/dt,physical,rtol=1e-13,atol=1e-15)
    conversion={'baseline':read(baseline/'run_configuration.json'),'half_dt':new,
                'conversion_rules':{'nu_lattice':'(mu/rho)*dt/dx^2','lambda_lattice':'lambda/dt','gamma_lattice':'gamma_SI*dt','velocity_lattice':'velocity_SI*dt/dx','gauge_pressure_Pa':'(rho_lattice-1)*rho_SI*(dx/dt)^2/3'},
                'law_and_conversion_max_abs_difference_Pa_s':float(np.max(abs(lattice*rho*dx**2/dt-physical))),
                'independent_equation_check_rtol':1e-10,'independent_equation_check_atol':1e-12,
                'numerical_settings_and_reason':config['numerical_setting_changes'],
                'comparison_limitations':config['comparison_limitations']}
    dump(ROOT/'build/cy_half_dt/conversions.json',conversion)
    binary=ROOT/'build/cy_half_dt/half_dt_gpu'
    images=subprocess.check_output(['/home/exouser/software/cuda-12.8/bin/cuobjdump','--list-elf',str(binary)],text=True)
    if '.sm_80.' not in images:raise ValueError('Missing actual compiled sm_80 image')
    artifacts=[p for name in ('src/cy_half_dt','config/cy_half_dt','scripts/cy_half_dt') for p in (ROOT/name).iterdir() if p.is_file()]
    artifacts += [binary,ROOT/'scripts/build_cy_half_dt.sh',ROOT/'run_cy_half_dt_check.sh',ROOT/'build/cy_half_dt/conversions.json']
    dump(ROOT/'build/cy_half_dt/preparation.json',{'status':'PREPARED_AND_COMPILED_ONLY',
        'prepared_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'simulations_executed':False,'GPU_queries_executed':False,
        'CUDA_images':images.splitlines(),'OpenLB_commit':previous['OpenLB_commit'],'precision':'double',
        'diagnostic':config,'protected_sha256':protected,'artifact_sha256':{str(p):sha(p) for p in artifacts},
        'scope':'N100 CY GPU only; half dt sensitivity, not steady verification; no baseline or Newtonian rerun',
        'compile_command':'bash scripts/build_cy_half_dt.sh > logs/cy_half_dt/compilation.log 2>&1'})
    print('PREPARED_AND_COMPILED_ONLY: dt=2e-6 s; ramp .131072 s; tau=[%.12g, %.12g]; physical stop=4 s.'%(new['tau_min'],new['tau_max']))


if __name__=='__main__':main()
