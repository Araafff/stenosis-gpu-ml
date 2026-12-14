"""Attribute changes to collision, raw streaming and FD reconstruction from saved traces."""
from pathlib import Path
import numpy as np
import pandas as pd
from analyse_trace import write_table,law


def attribute(folder,baseline,config):
    folder,baseline=Path(folder),Path(baseline)
    f=pd.read_csv(folder/'cell_trace.csv',float_precision='round_trip')
    old=pd.read_csv(baseline/'cell_trace.csv',float_precision='round_trip')
    keys=['window','step','stage','cell']
    joined=old.merge(f,on=keys,suffixes=('_baseline','_observed'),how='left',validate='one_to_one',indicator=True)
    if not joined._merge.eq('both').all():raise ValueError('Missing unchanged-baseline comparison rows')
    comparisons=[]
    columns=('mu_Pa_s','omega','shear_from_current_populations_per_s','rho_lattice','ux_m_s','uy_m_s',
             'PiNeq_xx_lattice','PiNeq_xy_lattice','PiNeq_yy_lattice',*(f'f{i}' for i in range(9)))
    for col in columns:
        a=joined[col+'_baseline'].to_numpy();b=joined[col+'_observed'].to_numpy()
        finite=np.isfinite(a)&np.isfinite(b)
        if not finite.all():raise ValueError('Nonfinite baseline comparison: '+col)
        delta=np.abs(a-b);index=int(np.argmax(delta));r=joined.iloc[index]
        scale=max(float(np.max(np.abs(a))),1e-300)
        comparisons.append({'field':col,'matched_rows':len(a),'max_abs_difference':float(delta[index]),
                            'max_difference_over_baseline_field_max':float(delta[index]/scale),
                            'relative_L2':float(np.linalg.norm(delta)/max(np.linalg.norm(a),1e-300)),
                            'window':int(r.window),'step':int(r.step),'stage':r.stage,'cell':r.cell,
                            'x_m':float(r.x_m_baseline),'y_m':float(r.y_m_baseline),
                            'comparison_status':'REPORTED_WITHOUT_NEW_TOLERANCE_OR_WAIVER'})
    write_table(folder/'unchanged_baseline_comparison.csv',comparisons)
    indexed=f.set_index(keys,verify_integrity=True)
    directions=pd.read_csv(folder/'population_directions.csv')
    if sorted(directions.population)!=list(range(9)):raise ValueError('Invalid D2Q9 direction export')
    sources=[];boundary=[]
    for window,(first,last) in enumerate(config['trace_windows'],1):
        for step in range(first,last+1):
            post=f[(f.window==window)&(f.step==step)&(f.stage=='after_collision_before_stream')].set_index(['ix','iy'],verify_integrity=True)
            for cell in ('worst_interior','upstream_neighbour'):
                target=indexed.loc[(window,step,'after_stream_before_boundaries',cell)]
                for direction in directions.itertuples(index=False):
                    j=int(direction.population);x=int(target.ix)-int(direction.cx);y=int(target.iy)-int(direction.cy)
                    # Installed GPU cyclic rotation uses shift -= c_i; hence source x-c_i.
                    if (x,y) not in post.index:raise ValueError('Missing actual incoming population source')
                    source=post.loc[(x,y)];actual=float(target[f'f{j}']);expected=float(source[f'f{j}'])
                    sources.append({'window':window,'step':step,'target':cell,'population':j,
                                    'target_ix':int(target.ix),'target_iy':int(target.iy),
                                    'source_ix':x,'source_iy':y,'source_cell':source.cell,'source_material':int(source.material),
                                    'source_postcollision_population':expected,'target_rawstream_population':actual,
                                    'absolute_difference':abs(actual-expected)})
            for cell in ('worst_interior','upstream_neighbour','inlet_control','outlet_control'):
                a=indexed.loc[(window,step,'after_stream_before_boundaries',cell)]
                b=indexed.loc[(window,step,'completed_after_boundaries',cell)]
                boundary.append({'window':window,'step':step,'cell':cell,'material':int(a.material),
                                 'x_m':float(a.x_m),'y_m':float(a.y_m),
                                 'rawstream_to_completed_population_max_abs':max(abs(float(a[f'f{i}']-b[f'f{i}'])) for i in range(9)),
                                 'rawstream_to_completed_omega_change':float(b.omega-a.omega),
                                 'rawstream_to_completed_mu_change_Pa_s':float(b.mu_Pa_s-a.mu_Pa_s),
                                 'rawstream_to_completed_Pi_xx_change_lattice':float(b.PiNeq_xx_lattice-a.PiNeq_xx_lattice),
                                 'rawstream_Pi_xx_lattice':float(a.PiNeq_xx_lattice),
                                 'completed_Pi_xx_lattice':float(b.PiNeq_xx_lattice)})
    write_table(folder/'incoming_population_sources.csv',sources)
    write_table(folder/'boundary_stage_changes.csv',boundary)
    fd=pd.read_csv(folder/'fd_inputs.csv',float_precision='round_trip')
    if len(fd)!=128*4 or fd.duplicated(['window','step','cell']).any():raise ValueError('Incomplete/duplicate actual FD inputs')
    fdrows=[]
    for row in fd.itertuples(index=False):
        expected_mu=float(law(row.FD_gamma_per_s))
        relation_mu=(1/row.new_omega-.5)/3*1060*config['dx_m']**2/config['dt_s']
        q={'window':row.window,'step':row.step,'cell':row.cell,'x_m':row.x_m,'y_m':row.y_m,
           'actual_FD_gamma_per_s':row.FD_gamma_per_s,'actual_FD_mu_Pa_s':row.FD_mu_Pa_s,
           'FD_mu_law_abs_Pa_s':abs(row.FD_mu_Pa_s-expected_mu),
           'FD_mu_omega_abs_Pa_s':abs(row.FD_mu_Pa_s-relation_mu)}
        if row.cell=='inlet_control':
            get=lambda name:indexed.loc[(int(row.window),int(row.step),'after_stream_before_boundaries',name)]
            zero,one,two=get('inlet_control'),get('upstream_neighbour'),get('worst_interior')
            lower,upper=get('inlet_lower'),get('inlet_upper')
            dxu=(-3*zero.ux_m_s+4*one.ux_m_s-two.ux_m_s)/(2*config['dx_m'])
            dxv=(-3*zero.uy_m_s+4*one.uy_m_s-two.uy_m_s)/(2*config['dx_m'])
            dyu=(upper.ux_m_s-lower.ux_m_s)/(2*config['dx_m'])
            dyv=(upper.uy_m_s-lower.uy_m_s)/(2*config['dx_m'])
            q.update(reconstructed_dx_ux_per_s=float(dxu),actual_dx_ux_per_s=row.dx_ux_per_s,
                     dx_ux_abs_difference_per_s=abs(float(dxu)-row.dx_ux_per_s),
                     all_four_gradients_max_abs_difference_per_s=max(abs(float(a)-b) for a,b in zip((dxu,dxv,dyu,dyv),(row.dx_ux_per_s,row.dx_uy_per_s,row.dy_ux_per_s,row.dy_uy_per_s))))
        fdrows.append(q)
    write_table(folder/'FD_input_consistency.csv',fdrows)
    def maximum(rows,key):
        eligible=[r for r in rows if key in r]
        r=max(eligible,key=lambda x:abs(x[key]))
        return {k:(int(v) if isinstance(v,np.integer) else float(v) if isinstance(v,np.floating) else v) for k,v in r.items()}
    return {'unchanged_baseline_comparison':comparisons,
            'incoming_populations_max_abs_difference':maximum(sources,'absolute_difference'),
            'inlet_FD_gradient_reconstruction':maximum(fdrows,'all_four_gradients_max_abs_difference_per_s'),
            'FD_law_max_abs_difference':maximum(fdrows,'FD_mu_law_abs_Pa_s'),
            'largest_boundary_population_change':maximum(boundary,'rawstream_to_completed_population_max_abs'),
            'numerical_correction_applied':False,
            'interpretation':'Read raw streamed stress and actual FD arguments, follow individual incoming populations, and compare with the unchanged baseline. This test attributes update stages; it does not claim a validated numerical correction or steady convergence.'}
