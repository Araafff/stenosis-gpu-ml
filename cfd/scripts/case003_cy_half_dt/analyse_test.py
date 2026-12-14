"""Compare saved outputs at equal physical intervals; never accept a dataset pair."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, CONFIG, read, read_csv, dump, LIMITS, sha


def diagnostics(folder):
    folder=Path(folder);baseline=ROOT/CONFIG['baseline_model']
    old=read_csv(baseline/'convergence.csv');new=read_csv(folder/'convergence.csv')
    intervals=read_csv(folder/'interval_diagnostics.csv');wss=read_csv(folder/'wss_variation.csv')
    for lag in (1,2):
        part=intervals.loc[intervals.lag_steps==lag]
        np.testing.assert_array_equal(part.step,new.step)
        np.testing.assert_allclose(part.physical_interval_s,lag*CONFIG['dt_s'],rtol=0,atol=1e-20)
    adjacent=intervals.loc[intervals.lag_steps==1].set_index('step')
    equal=intervals.loc[intervals.lag_steps==2].set_index('step')
    np.testing.assert_allclose(adjacent.viscosity_relative_L2_change,new.single_step_viscosity_relative_L2_change,rtol=1e-13,atol=1e-18)
    np.testing.assert_allclose(wss.WSS_relative_L2_change,new.WSS_relative_L2_change,rtol=1e-13,atol=1e-18)
    old=old.copy();new=new.copy();old['tick']=np.rint(old.time_s/.1).astype(int);new['tick']=np.rint(new.time_s/.1).astype(int)
    if old.tick.duplicated().any() or new.tick.duplicated().any():raise ValueError('Duplicate physical monitor times')
    pairs=old.merge(new,on='tick',suffixes=('_baseline','_half_dt'),validate='one_to_one')
    np.testing.assert_allclose(pairs.time_s_baseline,pairs.time_s_half_dt,rtol=0,atol=1e-12)
    compare=pd.DataFrame({'time_s':pairs.time_s_baseline,'baseline_dt_s':2e-6,'half_dt_s':1e-6,
                          'baseline_change_over_2us':pairs.single_step_viscosity_relative_L2_change_baseline,
                          'half_dt_change_over_2us':equal.loc[pairs.step_half_dt,'viscosity_relative_L2_change'].to_numpy(),
                          'half_dt_change_over_1us':pairs.single_step_viscosity_relative_L2_change_half_dt})
    for key in ('viscosity_relative_L2_change','poststream_law_residual_over_mu0','velocity_relative_L2_change','WSS_relative_L2_change','pressure_drop_Pa','max_Mach','relative_density_range'):
        compare['baseline_'+key]=pairs[key+'_baseline'];compare['half_dt_'+key]=pairs[key+'_half_dt']
    compare.to_csv(folder/'matched_physical_time_comparison.csv',index=False,float_format='%.17g')
    trace=read_csv(folder/'consecutive_cells.csv')
    rows=[];columns=['viscosity_after_boundary_Pa_s','omega_after_boundary','shear_rate_poststream_per_s','rho_lattice','Pi_xx_lattice','Pi_xy_lattice','Pi_yy_lattice']+[f'f{i}_shifted_lattice' for i in range(9)]
    expected_windows=[]
    final_step=int(new.step.iloc[-1])
    for start,end in CONFIG['trace_windows']:
        if final_step>=end:
            expected_windows.append((start,end))
            frame=trace.loc[trace.step.between(start,end)]
            if frame.point.nunique()!=13:raise ValueError('Missing trace controls')
            for point,g in frame.groupby('point'):
                g=g.sort_values('step');np.testing.assert_array_equal(g.step,np.arange(start,end+1))
                if len(g)!=64 or len(g[['ix','iy']].drop_duplicates())!=1:raise ValueError('Nonconsecutive or moving trace point')
                if set(g.stage)!= {'completed_after_boundaries'}:raise ValueError('Trace stages differ')
                for col in columns:
                    values=g[col].to_numpy();one=float(np.sqrt(np.mean(np.diff(values)**2)));two=float(np.sqrt(np.mean((values[2:]-values[:-2])**2)))
                    even=values[g.step.to_numpy()%2==0];odd=values[g.step.to_numpy()%2==1]
                    scale=float(max(np.max(abs(values)),1e-300));floor=64*np.finfo(float).eps*scale
                    rows.append({'window_end_s':end*CONFIG['dt_s'],'point':point,'ix':int(g.ix.iloc[0]),'iy':int(g.iy.iloc[0]),'x_m':g.x_m.iloc[0],'y_m':g.y_m.iloc[0],
                                 'material':int(g.material.iloc[0]),'quantity':col,'samples':len(values),'one_step_RMS_change':one,'two_step_RMS_change':two,
                                 'range':float(np.ptp(values)),'absolute_even_odd_mean_difference':float(abs(even.mean()-odd.mean())),
                                 'two_to_one_step_RMS_ratio':two/one if one else None,
                                 'alternation_signature_above_roundoff':bool(one>floor and two<.1*one and abs(even.mean()-odd.mean())>floor)})
    pd.DataFrame(rows).to_csv(folder/'consecutive_step_summary.csv',index=False,float_format='%.17g')
    late=compare.loc[compare.time_s>=5-1e-12]
    result={'scope':'CY-only numerical timestep comparison; not production or pair acceptance','equal_interval_s':2e-6,'viscosity_relative_L2_definition':'L2(mu_now-mu_prior)/L2(mu_now), active materials 1,3,4; physical RMS and maximum differences also saved',
            'unchanged_acceptance_limits':LIMITS,'matched_physical_times':len(compare),'last_common_time_s':float(compare.time_s.max()),
            'trace_windows_captured':expected_windows,'alternation_signature_rule':'Within each 64-step completed-state window: two-step RMS < 0.1 * one-step RMS, even/odd mean separation and one-step RMS > 64*epsilon*local maxabs. Descriptive only; no acceptance tolerance changed.',
            'baseline_local_adjacent_change':'Not recoverable: saved baseline has only global adjacent-step scalar and a single final field. The baseline closure hotspot is not asserted to be its adjacent-change hotspot.',
            'interpretation':'Compare baseline_change_over_2us with half_dt_change_over_2us. A smaller half_dt_change_over_1us alone is not evidence of improvement. No cycle assumed from baseline monitor samples.',
            'final_adjacent':adjacent.iloc[-1].to_dict(),'final_equal_physical_interval':equal.iloc[-1].to_dict(),'final_WSS_change_over_0p1s':wss.iloc[-1].to_dict(),
            'production_accepted':False,'dataset_row_added':False}
    if len(late):
        result['plateau_regime_comparison']={key:float(late[key].mean()) for key in ('baseline_change_over_2us','half_dt_change_over_2us','half_dt_change_over_1us')}
    base_metrics=read(baseline/'metrics.json');test_metrics=read(folder/'metrics.json')
    a=read_csv(baseline/'final_field.csv.gz').sort_values(['x_m','y_m']);b=read_csv(folder/'final_field.csv.gz').sort_values(['x_m','y_m'])
    np.testing.assert_array_equal(a[['x_m','y_m','material']].to_numpy(),b[['x_m','y_m','material']].to_numpy())
    active=a.material.isin([1,3,4]);u=a.loc[active,['ux_m_per_s','uy_m_per_s']].to_numpy();v=b.loc[active,['ux_m_per_s','uy_m_per_s']].to_numpy()
    wa=read_csv(baseline/'wall_wss.csv').sort_values(['wall','x_m']);wb=read_csv(folder/'wall_wss.csv').sort_values(['wall','x_m'])
    np.testing.assert_array_equal(wa[['x_m','y_m']].to_numpy(),wb[['x_m','y_m']].to_numpy())
    num=den=0.
    for side in ('bottom','top'):
        x=wa.loc[wa.wall==side];y=wb.loc[wb.wall==side];weight=np.sqrt(1+x.wall_slope.to_numpy()**2)
        num+=np.trapezoid(weight*(y.signed_WSS_Pa.to_numpy()-x.signed_WSS_Pa.to_numpy())**2,x.x_m)
        den+=np.trapezoid(weight*x.signed_WSS_Pa.to_numpy()**2,x.x_m)
    result['final_field_comparison']={'baseline_time_s':base_metrics['physical_time_s'],'half_dt_time_s':test_metrics['physical_time_s'],
        'equal_physical_final_times':bool(abs(base_metrics['physical_time_s']-test_metrics['physical_time_s'])<1e-12),
        'note':'Final fields are at the stated times; if different, do not interpret as an equal-time transient comparison. Monitor comparisons above are matched at equal physical times.',
        'velocity_relative_L2_difference_baseline_scale':float(np.linalg.norm(v-u)/np.linalg.norm(u)),
        'signed_WSS_profile_arclength_relative_L2_difference_baseline_scale':float(np.sqrt(num/den))}
    result['final_scalars']={k:{'baseline':base_metrics[k],'half_dt':test_metrics[k],'absolute_difference':abs(test_metrics[k]-base_metrics[k])} for k in ('pressure_drop_Pa','downstream_mean_WSS_Pa','mass_imbalance','inlet_q_relative_error','final_max_Mach','final_density_span')}
    result['final_flux']={'baseline':base_metrics['flux'],'half_dt':test_metrics['flux']}
    dump(folder/'comparison_metrics.json',result)
    return result
