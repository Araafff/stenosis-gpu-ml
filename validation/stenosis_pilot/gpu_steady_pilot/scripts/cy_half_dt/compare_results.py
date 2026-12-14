"""Compare saved half-dt results; never regenerate flow data or alter baseline files."""
import gzip
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from common import ROOT,read,csv,save_csv,flux_metrics,arc_mean
from analyse_trace import law


def compress_final(folder):
    """Lossless compression, followed by byte-for-byte hash verification."""
    from common import sha
    folder=Path(folder);source=folder/'final_field.csv';target=folder/'final_field.csv.gz'
    if target.exists():raise FileExistsError(target)
    original_hash=sha(source)
    with source.open('rb') as inp,gzip.open(target,'wb',compresslevel=6) as out:shutil.copyfileobj(inp,out)
    import hashlib
    digest=hashlib.sha256()
    with gzip.open(target,'rb') as inp:
        for block in iter(lambda:inp.read(2**20),b''):digest.update(block)
    if digest.hexdigest()!=original_hash:raise ValueError('Compressed final field failed byte verification')
    source.unlink()  # This newly generated CSV is retained losslessly as .csv.gz.
    return {'uncompressed_sha256':original_hash,'compressed_file':'final_field.csv.gz','lossless_verified':True}


def grid_coordinates(frame):
    f=frame.copy()
    for coordinate,index in (('x_m','ix'),('y_m','iy')):
        lattice=f[coordinate].to_numpy()/3e-5
        if np.max(abs(lattice-np.rint(lattice)))>1e-9:raise ValueError('Non-N100 physical coordinates')
        f[index]=np.rint(lattice).astype(int)
    if f.duplicated(['ix','iy']).any():raise ValueError('Duplicate physical cells')
    return f


def compare(folder,config):
    folder=Path(folder);baseline=ROOT/config['baseline_run'];fullbase=ROOT/config['full_field_baseline']
    old_history=csv(baseline/'convergence_history.csv');new_history=csv(folder/'convergence_history.csv')
    history=[]
    fields=('velocity_relative_L2_change','WSS_relative_L2_change','pressure_drop_relative_change',
            'viscosity_relative_L2_change','single_step_viscosity_relative_L2_change',
            'poststream_law_residual_over_mu0','same_phase_law_max_abs_Pa_s','pressure_drop_Pa','max_Mach','relative_density_range')
    for time in (2.,4.):
        a=old_history.loc[np.isclose(old_history.time_s,time,rtol=0,atol=1e-13)].iloc[0]
        b=new_history.loc[np.isclose(new_history.time_s,time,rtol=0,atol=1e-13)].iloc[0]
        for field in fields:
            history.append({'time_s':time,'quantity':field,'baseline_dt_s':4e-6,'half_dt_s':2e-6,
                            'baseline_value':float(a[field]),'half_dt_value':float(b[field]),
                            'absolute_difference':abs(float(b[field]-a[field])),
                            'relative_difference':abs(float(b[field]-a[field]))/abs(float(a[field])) if a[field]!=0 else None,
                            'time_matching':'MATCHED_PHYSICAL_TIME','note':'Adjacent-step metrics have different physical intervals: 4e-6 versus 2e-6 s; acceptance criterion unchanged.' if field=='single_step_viscosity_relative_L2_change' else 'Mach is in lattice units and changes with dt; both must retain the .05 limit.' if field=='max_Mach' else ''})
    save_csv(folder/'matched_time_metrics.csv',pd.DataFrame(history))
    oldtrace=csv(baseline/'cell_trace.csv');trace=csv(folder/'cell_trace.csv')
    oldpatterns=csv(baseline/'lag_pattern_metrics.csv');newpatterns=csv(folder/'lag_pattern_metrics.csv')
    key=['window','cell','stage','field']
    oscillations=oldpatterns.merge(newpatterns,on=key,how='outer',suffixes=('_baseline','_half_dt'),indicator=True,validate='one_to_one')
    if not oscillations._merge.eq('both').all():raise ValueError('Missing comparable oscillation series')
    oscillations=oscillations.loc[oscillations.stage.eq('completed_after_boundaries')&oscillations.field.isin(['mu_Pa_s','shear_from_current_populations_per_s','ux_m_s','uy_m_s'])].copy()
    for name,data in (('baseline',oldtrace),('half_dt',trace)):
        times=data.groupby('window').time_s.agg(['min','max'])
        oscillations['window_start_s_'+name]=oscillations.window.map(times['min'])
        oscillations['window_end_s_'+name]=oscillations.window.map(times['max'])
        oscillations['odd_even_mean_gap_'+name]=abs(oscillations['odd_step_mean_'+name]-oscillations['even_step_mean_'+name])
    oscillations['lag1_amplitude_ratio_half_over_baseline']=np.divide(oscillations.lag1_max_abs_half_dt,oscillations.lag1_max_abs_baseline,out=np.full(len(oscillations),np.nan),where=oscillations.lag1_max_abs_baseline.to_numpy()!=0)
    columns=key+['window_start_s_baseline','window_end_s_baseline','window_start_s_half_dt','window_end_s_half_dt',
                 'lag1_max_abs_baseline','lag1_max_abs_half_dt','lag1_amplitude_ratio_half_over_baseline',
                 'lag2_max_abs_baseline','lag2_max_abs_half_dt','odd_even_mean_gap_baseline','odd_even_mean_gap_half_dt','pattern_baseline','pattern_half_dt']
    save_csv(folder/'oscillation_comparison.csv',oscillations[columns])
    endpoint=[]
    for time in (2.,4.):
        a=oldtrace.loc[oldtrace.stage.eq('completed_after_boundaries')&np.isclose(oldtrace.time_s,time,rtol=0,atol=1e-13)]
        b=trace.loc[trace.stage.eq('completed_after_boundaries')&np.isclose(trace.time_s,time,rtol=0,atol=1e-13)]
        pair=a.merge(b,on='cell',suffixes=('_baseline','_half_dt'),validate='one_to_one')
        if len(pair)!=19:raise ValueError('Missing matching endpoint observations')
        for p in pair.itertuples(index=False):
            for field in ('ux_m_s','uy_m_s','mu_Pa_s','shear_from_current_populations_per_s'):
                va,vb=float(getattr(p,field+'_baseline')),float(getattr(p,field+'_half_dt'))
                endpoint.append({'time_s':time,'cell':p.cell,'x_m':p.x_m_baseline,'y_m':p.y_m_baseline,
                                 'field':field,'baseline_value':va,'half_dt_value':vb,'absolute_difference':abs(vb-va)})
    save_csv(folder/'matched_time_cell_values.csv',pd.DataFrame(endpoint))
    temporal=[]
    for time in (2,4):
        walls=csv(folder/f'wall_data_t{time}.csv');flux=csv(folder/f'mass_flow_t{time}.csv');pressure=csv(folder/f'pressure_data_t{time}.csv')
        for data in (walls,flux.select_dtypes(include='number'),pressure):
            if not np.isfinite(data.select_dtypes(include='number').to_numpy()).all():raise ValueError('Nonfinite section data')
        m=flux_metrics(flux);m.update(time_s=time,downstream_mean_WSS_Pa=arc_mean(walls,'WSS_magnitude_Pa',config['downstream_region_over_H']))
        p=pressure.set_index('x_m').mean_gauge_pressure_Pa
        m['pressure_drop_Pa']=float(pressure.iloc[1].mean_gauge_pressure_Pa-pressure.iloc[2].mean_gauge_pressure_Pa)
        monitor=new_history.loc[np.isclose(new_history.time_s,time,rtol=0,atol=1e-13)].iloc[0]
        np.testing.assert_allclose(m['pressure_drop_Pa'],monitor.pressure_drop_Pa,rtol=1e-13,atol=1e-12)
        m['mass_imbalance_pass']=m['mass_imbalance_fraction']<config['acceptance']['mass_imbalance']
        m['inlet_flow_pass']=m['inlet_q_relative_error']<config['acceptance']['inlet_q_relative_error']
        temporal.append(m)
    save_csv(folder/'physical_section_metrics.csv',pd.DataFrame(temporal))
    actual=grid_coordinates(csv(folder/'final_field.csv.gz'));reference=csv(fullbase/'raw_field.csv')
    reference=grid_coordinates(reference.loc[reference.material.isin([1,3,4])])
    joined=reference.merge(actual,on=['ix','iy'],suffixes=('_baseline','_half_dt'),how='outer',validate='one_to_one',indicator=True)
    if not joined._merge.eq('both').all() or not (joined.material_baseline==joined.material_half_dt).all():raise ValueError('Full-field geometry/material mismatch')
    numeric=actual.select_dtypes(include='number').to_numpy()
    if not np.isfinite(numeric).all():raise ValueError('Nonfinite final field')
    if actual.viscosity_after_boundary_Pa_s.min()<.0035-1e-12 or actual.viscosity_after_boundary_Pa_s.max()>.16+1e-12:raise ValueError('Physical viscosity range violated')
    rho=actual.density_kg_per_m3.to_numpy()/1060
    if np.any(rho<=0):raise ValueError('Nonpositive density')
    omega=actual.omega_after_boundary.to_numpy()
    np.testing.assert_allclose(actual.viscosity_after_boundary_Pa_s,(1/omega-.5)/3*1060*(3e-5)**2/2e-6,rtol=1e-13,atol=1e-15)
    phase=np.abs(actual.viscosity_last_collision_Pa_s.to_numpy()-law(actual.shear_rate_last_collision_per_s.to_numpy()))
    closure=np.abs(actual.viscosity_after_boundary_Pa_s.to_numpy()-law(actual.shear_rate_poststream_per_s.to_numpy()))/.16
    pos=int(np.argmax(closure));location=actual.iloc[pos]
    final_monitor=new_history.iloc[-1]
    np.testing.assert_allclose(float(closure.max()),final_monitor.poststream_law_residual_over_mu0,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(float(phase.max()),final_monitor.same_phase_law_max_abs_Pa_s,rtol=1e-10,atol=1e-12)
    du=np.hypot(joined.ux_m_per_s_half_dt-joined.ux_m_per_s_baseline,joined.uy_m_per_s_half_dt-joined.uy_m_per_s_baseline)
    base_norm=np.linalg.norm(joined[['ux_m_per_s_baseline','uy_m_per_s_baseline']].to_numpy())
    k=int(np.argmax(du));maxpoint=joined.iloc[k]
    velocity={'baseline_time_s':15.,'half_dt_time_s':4.,'time_matching':'UNMATCHED_TIME_EXISTING_BASELINE_ONLY',
              'relative_L2_difference':float(np.linalg.norm(du)/base_norm),'max_vector_absolute_difference_m_s':float(du.iloc[k]),
              'max_difference_x_m':float(maxpoint.x_m_baseline),'max_difference_y_m':float(maxpoint.y_m_baseline),'matched_active_cells':int(len(joined))}
    profile=joined.loc[joined.ix.isin([0,2,400,500,800,1400,2000]),['ix','iy','x_m_baseline','y_m_baseline','ux_m_per_s_baseline','uy_m_per_s_baseline','ux_m_per_s_half_dt','uy_m_per_s_half_dt']].copy()
    profile['baseline_time_s']=15.;profile['half_dt_time_s']=4.;profile['time_matching']='UNMATCHED_TIME_EXISTING_BASELINE_ONLY'
    save_csv(folder/'velocity_profile_comparison_unmatched_time.csv',profile)
    oldwalls=csv(fullbase/'wall_data.csv');newwalls=csv(folder/'wall_data_t4.csv')
    pair=oldwalls.merge(newwalls,on=['x_m','wall'],suffixes=('_baseline','_half_dt'),how='outer',indicator=True,validate='one_to_one')
    if not pair._merge.eq('both').all():raise ValueError('Missing common physical wall samples')
    np.testing.assert_allclose(pair.y_m_baseline,pair.y_m_half_dt,rtol=0,atol=1e-14)
    pair['absolute_WSS_difference_Pa']=abs(pair.WSS_magnitude_Pa_half_dt-pair.WSS_magnitude_Pa_baseline)
    pair['baseline_time_s']=15.;pair['half_dt_time_s']=4.;pair['time_matching']='UNMATCHED_TIME_EXISTING_BASELINE_ONLY'
    save_csv(folder/'wall_comparison_unmatched_time.csv',pair.drop(columns='_merge'))
    wall_l2={}
    for field in ('signed_WSS_Pa','WSS_magnitude_Pa'):
        error=denominator=0.
        for _,g in pair.groupby('wall'):
            lo,hi=config['wss_profile_region_over_H'];g=g[g.x_m.between(lo*.003-1e-14,hi*.003+1e-14)].sort_values('x_m')
            weight=np.sqrt(1+g.wall_slope_baseline.to_numpy()**2)
            error+=np.trapezoid((g[field+'_half_dt']-g[field+'_baseline'])**2*weight,g.x_m)
            denominator+=np.trapezoid(g[field+'_baseline']**2*weight,g.x_m)
        wall_l2[field]=float(np.sqrt(error/denominator))
    oldflux=flux_metrics(csv(fullbase/'mass_flow.csv'))
    # Recheck final saved wall/pressure/flux results against the final physical field.
    for section,ix in (('inlet',0),('outlet',2000)):
        g=actual.loc[actual.ix.eq(ix)].sort_values('iy');saved=csv(folder/'mass_flow_t4.csv').set_index('section').loc[section]
        if list(g.iy)!=list(range(1,100)):raise ValueError('Incomplete end cross-section')
        np.testing.assert_allclose(saved.volume_flow_m2_per_s,float(g.ux_m_per_s.sum()*3e-5),rtol=1e-12,atol=1e-16)
        np.testing.assert_allclose(saved.mass_flow_kg_per_m_s,float((g.ux_m_per_s*g.density_kg_per_m3).sum()*3e-5),rtol=1e-12,atol=1e-14)
    saved_pressure=csv(folder/'pressure_data_t4.csv')
    for station in (4,5,14):
        g=actual.loc[actual.ix.eq(station*100)].sort_values('iy')
        if list(g.iy)!=list(range(1,100)):raise ValueError('Incomplete pressure cross-section')
        p=g.gauge_pressure_Pa.to_numpy()
        reconstructed=(p.sum()+.5*(2*p[0]-p[1])+.5*(2*p[-1]-p[-2]))/100
        saved=saved_pressure.loc[np.isclose(saved_pressure.x_m,station*.003,rtol=0,atol=1e-14),'mean_gauge_pressure_Pa'].item()
        np.testing.assert_allclose(saved,reconstructed,rtol=1e-12,atol=1e-11)
    physical_max_mach=float(np.hypot(actual.ux_m_per_s,actual.uy_m_per_s).max()*2e-6/3e-5*np.sqrt(3))
    physical_density_span=float(np.ptp(rho))
    np.testing.assert_allclose(physical_density_span,final_monitor.relative_density_range,rtol=1e-10,atol=1e-14)
    if physical_max_mach>=.05 or physical_density_span>=.01:raise ValueError('Final hydrodynamic limits failed')
    summary_rows=[]
    for field,oldvalue in oldflux.items():summary_rows.append({'quantity':field,'baseline_value':oldvalue,'half_dt_value':temporal[-1][field],'baseline_time_s':15.,'half_dt_time_s':4.,'time_matching':'UNMATCHED_TIME_EXISTING_BASELINE_ONLY'})
    old_wss=arc_mean(oldwalls,'WSS_magnitude_Pa',config['downstream_region_over_H'])
    summary_rows.append({'quantity':'downstream_mean_WSS_Pa','baseline_value':old_wss,'half_dt_value':temporal[-1]['downstream_mean_WSS_Pa'],'baseline_time_s':15.,'half_dt_time_s':4.,'time_matching':'UNMATCHED_TIME_EXISTING_BASELINE_ONLY'})
    save_csv(folder/'global_comparison_unmatched_time.csv',pd.DataFrame(summary_rows))
    return {'matched_time_section_metrics':temporal,'full_velocity_comparison':velocity,
            'worst_cell_oscillation_comparison':oscillations.loc[oscillations.cell.eq('worst_interior')&oscillations.field.eq('mu_Pa_s'),columns].to_dict(orient='records'),
            'WSS_profile_relative_L2_difference_unmatched_time':wall_l2,
            'baseline_downstream_mean_WSS_Pa_at_15_s':old_wss,
            'final_export_crosschecks':{'Mach':physical_max_mach,'density_span':physical_density_span,
                'same_collision_law_max_abs_Pa_s':float(phase.max()),'poststream_closure_over_mu0':float(closure.max()),
                'closure_max_x_m':float(location.x_m),'closure_max_y_m':float(location.y_m),'closure_max_material':int(location.material),
                'flux_reopened_and_recomputed':True,'pressure_sections_recomputed_from_final_field':True,
                'closure_and_density_rechecked_against_history':True},
            'matched_time_global_WSS_and_flux_baseline_available':False,
            'comparison_limitations':config['comparison_limitations'],
            'acceptance_limits_relaxed':False,'steady_verification_passed':False}
