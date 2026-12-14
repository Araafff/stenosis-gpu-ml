"""Analyse saved consecutive, staged observations; never execute a flow solver."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd

STAGES = ('before_collision', 'after_collision_before_stream', 'after_stream_before_boundaries', 'completed_after_boundaries')
POINTS = {'worst_interior':(2,50,1),'upstream_neighbour':(1,50,1),
          'downstream_neighbour':(3,50,1),'second_downstream':(4,50,1),
          'lower_neighbour':(2,49,1),'upper_neighbour':(2,51,1),
          'inlet_control':(0,50,3),'outlet_control':(2000,50,4),
          'near_wall_control':(2,1,1),'straight_control':(100,50,1),
          'pressure_upstream_control':(500,50,1),'throat_control':(800,50,1),
          'downstream_control':(1200,50,1)}
POINTS.update({'upstream_lower':(1,49,1),'upstream_upper':(1,51,1),'downstream_lower':(3,49,1),'downstream_upper':(3,51,1),'inlet_lower':(0,49,3),'inlet_upper':(0,51,3)})
FIELDS = ('mu_Pa_s', 'omega', 'shear_from_current_populations_per_s',
          'collision_record_gamma_per_s', 'collision_record_mu_Pa_s',
          'PiNeq_xx_lattice', 'PiNeq_xy_lattice', 'PiNeq_yy_lattice',
          'PiNeq_norm_squared_lattice', 'rho_lattice', 'ux_m_s', 'uy_m_s',
          *(f'f{i}' for i in range(9)))


def law(g):
    return .0035 + (.16-.0035)*(1+(8.2*np.asarray(g))**.64)**((.2128-1)/.64)


def pattern(values, criteria):
    """Scale-aware lag metrics; a constant or linear drift is not an oscillation."""
    a = np.asarray(values, dtype=float)
    if len(a) < criteria['minimum_consecutive_samples'] or not np.isfinite(a).all():
        return {'finite': bool(np.isfinite(a).all()), 'pattern': False}
    scale = max(float(np.max(np.abs(a))), 1e-300)
    d1, d2 = np.diff(a), a[2:]-a[:-2]
    lag1 = float(np.max(np.abs(d1)))
    lag2 = float(np.max(np.abs(d2)))
    fraction = float(np.mean(d1[:-1]*d1[1:] < 0))
    ratio = lag2/lag1 if lag1 else None
    found = (lag1/scale > criteria['local_mu_lag1_relative_amplitude_min']
             and lag2/scale < criteria['local_mu_lag2_relative_max']
             and ratio is not None and ratio <= criteria['maximum_lag2_over_lag1']
             and fraction >= criteria['minimum_alternating_successive_increment_fraction'])
    return {'finite': True, 'pattern': bool(found), 'scale': scale,
            'lag1_max_abs': lag1, 'lag1_relative': lag1/scale,
            'lag2_max_abs': lag2, 'lag2_relative': lag2/scale,
            'lag2_over_lag1': ratio, 'alternating_increment_fraction': fraction,
            'even_index_mean': float(a[::2].mean()), 'odd_index_mean': float(a[1::2].mean()),
            'even_index_range': float(np.ptp(a[::2])), 'odd_index_range': float(np.ptp(a[1::2]))}


def write_table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def analyse(folder, config):
    folder = Path(folder)
    # round_trip preserves 17-digit C++ observations, including very small stresses.
    frame = pd.read_csv(folder/'cell_trace.csv', float_precision='round_trip')
    if frame.duplicated(['window','step','stage','cell']).any():
        raise ValueError('Duplicate cell/stage/step samples')
    names = set(frame.cell)
    if names != set(POINTS):
        raise ValueError('Missing configured control cells')
    if set(frame.stage) != set(STAGES) or set(frame.window) != {1,2}:
        raise ValueError('Missing stages or windows')
    metrics, update_checks, worst = [], [], []
    for window, (start, end) in enumerate(config['trace_windows'], 1):
        for cell in sorted(names):
            parts = {}
            for stage in STAGES:
                part = frame[(frame.window==window)&(frame.cell==cell)&(frame.stage==stage)].sort_values('step')
                np.testing.assert_array_equal(part.step.to_numpy(), np.arange(start,end+1))
                x,y,m=POINTS[cell]
                if not (part.ix.eq(x).all() and part.iy.eq(y).all() and part.material.eq(m).all()):
                    raise ValueError('Cell/material mismatch: '+cell)
                np.testing.assert_allclose(part.x_m,x*config['dx_m'],rtol=0,atol=1e-14)
                np.testing.assert_allclose(part.y_m,y*config['dx_m'],rtol=0,atol=1e-14)
                np.testing.assert_array_equal(part.parity.to_numpy(), np.where(part.step.to_numpy()%2,'odd','even'))
                np.testing.assert_allclose(part.time_s, part.step*config['dt_s'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(part.population_state_time_s,
                                           (part.step-(stage=='before_collision'))*config['dt_s'], rtol=0, atol=1e-14)
                if stage=='completed_after_boundaries' and not np.isfinite(part.select_dtypes(include='number').to_numpy()).all():
                    raise ValueError('Nonfinite completed-state sample')
                parts[stage] = part.reset_index(drop=True)
                for field in FIELDS:
                    row = {'window':window, 'cell':cell, 'material':int(part.material.iloc[0]),
                           'x_m':float(part.x_m.iloc[0]),'y_m':float(part.y_m.iloc[0]),
                           'stage':stage,'field':field, **pattern(part[field],config['two_step_pattern_criteria'])}
                    # Use actual timestep parity: half-dt windows begin on odd steps.
                    if 'even_index_mean' in row:
                        for key in ('even_index_mean','odd_index_mean','even_index_range','odd_index_range'):row.pop(key)
                        even=part.loc[part.step.mod(2).eq(0),field].to_numpy()
                        odd=part.loc[part.step.mod(2).eq(1),field].to_numpy()
                        row.update(even_step_mean=float(even.mean()),odd_step_mean=float(odd.mean()),
                                   even_step_range=float(np.ptp(even)),odd_step_range=float(np.ptp(odd)))
                    metrics.append(row)
                    if stage=='completed_after_boundaries' and field=='mu_Pa_s' and cell=='worst_interior':
                        worst.append(row)
            pre, post, done = (parts[stage] for stage in ('before_collision','after_collision_before_stream','completed_after_boundaries'))
            for i in range(len(pre)):
                a,b,c = pre.iloc[i],post.iloc[i],done.iloc[i]
                predicted_mu = float(law(a.shear_from_current_populations_per_s))
                # Only bulk material uses the exact BulkTuple input measured before collide.
                expected_omega = 1/(.5+3*predicted_mu/1060*config['dt_s']/config['dx_m']**2)
                relation_mu = (1/c.omega-.5)/3*1060*config['dx_m']**2/config['dt_s']
                record_mu = float(law(b.collision_record_gamma_per_s))
                row = {'window':window,'step':int(a.step),'cell':cell,'material':int(a.material),
                       'x_m':float(a.x_m),'y_m':float(a.y_m),
                       'pre_gamma_per_s':float(a.shear_from_current_populations_per_s),
                       'recorded_collision_gamma_per_s':float(b.collision_record_gamma_per_s),
                       'collision_mu_law_abs_Pa_s':abs(float(b.collision_record_mu_Pa_s)-record_mu),
                       'completed_mu_omega_abs_Pa_s':abs(float(c.mu_Pa_s)-relation_mu),
                       'poststream_closure_over_mu0':abs(float(c.mu_Pa_s)-float(law(c.shear_from_current_populations_per_s)))/.16,
                       'boundary_mu_change_Pa_s':float(c.mu_Pa_s-b.mu_Pa_s),
                       'boundary_omega_change':float(c.omega-b.omega)}
                if i:
                    prior=done.iloc[i-1]
                    row['previous_completed_to_pre_omega_abs']=abs(float(a.omega-prior.omega))
                    row['previous_completed_to_pre_populations_max_abs']=max(abs(float(a[f'f{j}']-prior[f'f{j}'])) for j in range(9))
                if int(a.material)==1:
                    row.update(pre_to_collision_gamma_abs_per_s=abs(float(b.collision_record_gamma_per_s-a.shear_from_current_populations_per_s)),
                               pre_input_to_updated_mu_abs_Pa_s=abs(float(b.mu_Pa_s)-predicted_mu),
                               pre_input_to_updated_omega_abs=abs(float(b.omega)-expected_omega))
                update_checks.append(row)
    write_table(folder/'lag_pattern_metrics.csv',metrics)
    write_table(folder/'update_stage_checks.csv',update_checks)
    # Assess a repeated, same-cell completed-state viscosity pattern in BOTH windows.
    detected = len(worst)==2 and all(row['pattern'] for row in worst)
    keys=('collision_mu_law_abs_Pa_s','completed_mu_omega_abs_Pa_s',
          'pre_to_collision_gamma_abs_per_s','pre_input_to_updated_mu_abs_Pa_s',
          'pre_input_to_updated_omega_abs','poststream_closure_over_mu0',
          'previous_completed_to_pre_omega_abs','previous_completed_to_pre_populations_max_abs')
    maxima={}
    for key in keys:
        eligible=[r for r in update_checks if key in r and np.isfinite(r[key])]
        if eligible:
            m=max(eligible,key=lambda r:r[key]);maxima[key]={k:m[k] for k in ('window','step','cell','material','x_m','y_m',key)}
    return {'status':'TWO_STEP_PATTERN_DETECTED_IN_SAMPLED_COMPLETED_VISCOSITY' if detected else 'TWO_STEP_PATTERN_NOT_ESTABLISHED',
            'two_step_pattern_detected':bool(detected),'trace_rows':int(len(frame)),
            'completed_steps_sampled':128,'cells':19,'stages':list(STAGES),
            'worst_cell_completed_viscosity':worst,'update_stage_maxima':maxima,
            'steady_verification_passed':False,
            'limitation':'Local finite-window pattern evidence only; no solver correction or causal claim from exact inequality. Inspect stress/population lag metrics and update-stage checks for mechanism.'}
