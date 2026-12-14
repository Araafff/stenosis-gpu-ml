"""Original both-wall arc-length WSS label; append only a fully accepted pair."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT,CONFIG,DATASET_COLUMNS,read,read_csv,dump,sha,arc_average,ALLOWED


def pair(case,require_accepted=True):
    case=Path(case);features=read(case/'config.json')
    if features['case_id'] not in ALLOWED or features['case_id']!=CONFIG['case_id']:raise ValueError('Unauthorized batch case')
    folders=[case/name for name in ('newtonian','carreau_yasuda')]
    metrics=[read(folder/'metrics.json') for folder in folders]
    both_passed=all(m.get('passed') is True for m in metrics)
    if not all(m.get('actual_GPU_execution_confirmed') is True for m in metrics):raise ValueError('Actual GPU evidence missing in pair')
    if require_accepted:
        if not both_passed:raise ValueError('Both models must pass before accepted pair checks')
    else:
        if not all(m.get('verification_complete') is True and m.get('execution_classification') in ('ACCEPTED','PENDING_REVIEW') for m in metrics):raise ValueError('Pending pair lacks verified model classification')
        if not any(m.get('execution_classification')=='PENDING_REVIEW' for m in metrics):raise ValueError('Pending pair has no pending model')
    configs=[read(folder/'config.json') for folder in folders]
    common=('case_id','full_stenosis_length_m','centre_x_m','Umean_m_per_s','N','nx','ny','dx_m','dt_s','xmin_m','xmax_m','H_m','rho_kg_m3','reduction_fraction','target_q_m2_per_s',
            'outlet_gauge_pressure_Pa','ramp_time_s','ramp_steps','monitor_interval_s','required_consecutive_checks','double_precision','body_force','source_version','callback_variant')
    for key in common:
        if configs[0][key]!=configs[1][key]:raise ValueError('Pair configuration mismatch: '+key)
    a,b=[read_csv(folder/'wall_wss.csv').sort_values(['wall','x_m']).reset_index(drop=True) for folder in folders]
    if a.duplicated(['wall','x_m']).any() or b.duplicated(['wall','x_m']).any() or a.wall.tolist()!=b.wall.tolist():raise ValueError('Duplicate/unmatched wall samples')
    np.testing.assert_array_equal(a.x_m,b.x_m);np.testing.assert_allclose(a.y_m,b.y_m,rtol=0,atol=1e-14)
    # Confirm the two numerical meshes/materials agree, not only the analytic shape.
    fields=[read_csv(folder/'final_field.csv.gz').sort_values(['x_m','y_m']) for folder in folders]
    np.testing.assert_array_equal(fields[0][['x_m','y_m','material']],fields[1][['x_m','y_m','material']])
    delta=a.copy();delta['difference']=abs(a.WSS_magnitude_Pa-b.WSS_magnitude_Pa)
    tau_ref=arc_average(a,'WSS_magnitude_Pa',[4,5])
    if tau_ref<=0 or not np.isfinite(tau_ref):raise ValueError('Invalid upstream Newtonian normalization')
    E=100*arc_average(delta,'difference',[9,14])/tau_ref
    if not np.isfinite(E) or E<0:raise ValueError('Invalid normalized WSS difference')
    matched_q=abs(metrics[0]['flux']['inlet']['q_m2_per_s']-metrics[1]['flux']['inlet']['q_m2_per_s'])/CONFIG['target_q_m2_per_s']
    if matched_q>=.001:raise ValueError('Pair inlet flow mismatch')
    label=int(E>CONFIG['E_label']['threshold_percent'])
    return {'passed':both_passed,'evidence_checks_passed':True,'case_id':features['case_id'],'geometry_id':features['geometry_id'],'E_percent':float(E),'tau_ref_Pa':tau_ref,
            'label_non_newtonian_effect_above_10pct':label,'threshold_percent':10.,'positive_if':'E_percent > 10',
            'definition':CONFIG['E_label']['definition'],'both_models_passed':both_passed,'matched_geometry_and_physical_conditions':True,
            'matched_inlet_flow_relative_difference':float(matched_q),
            'wall_input_sha256':{folder.name:sha(folder/'wall_wss.csv') for folder in folders},
            'verification_status':'PROVISIONAL_BATCH_GRID_DOMAIN_INDEPENDENCE_PENDING'}


def append_dataset(case,pair_result):
    if pair_result.get('passed') is not True:raise ValueError('Dataset row forbidden before successful pair checks')
    case=Path(case);features=read(case/'config.json');a,b=[read(case/name/'metrics.json') for name in ('newtonian','carreau_yasuda')]
    if not (a['passed'] is True and b['passed'] is True):raise ValueError('Dataset row forbidden before both models pass')
    row={key:features[key] for key in DATASET_COLUMNS if key in features}
    row.update({key:pair_result[key] for key in ('E_percent','label_non_newtonian_effect_above_10pct','threshold_percent','tau_ref_Pa','verification_status')})
    row.update(newtonian_pressure_drop_Pa=a['pressure_drop_Pa'],carreau_yasuda_pressure_drop_Pa=b['pressure_drop_Pa'],
               newtonian_downstream_mean_WSS_Pa=a['downstream_mean_WSS_Pa'],carreau_yasuda_downstream_mean_WSS_Pa=b['downstream_mean_WSS_Pa'],
               resolution_across_height=100,dt_s=CONFIG['dt_s'])
    path=ROOT/'dataset.csv'
    with path.open(newline='') as handle:
        reader=csv.DictReader(handle)
        if reader.fieldnames!=DATASET_COLUMNS:raise ValueError('Dataset schema changed')
        existing=list(reader)
    matches=[r for r in existing if r['case_id']==features['case_id']]
    if len(matches)>1:raise ValueError('Duplicate dataset rows')
    if matches:
        current=matches[0]
        for key,value in row.items():
            if isinstance(value,(int,float)):
                np.testing.assert_allclose(float(current[key]),value,rtol=1e-12,atol=1e-14,err_msg=key)
            elif str(current[key])!=str(value):raise ValueError('Existing dataset row disagrees: '+key)
        return row
    temporary=path.with_name('dataset.csv.writing')
    with temporary.open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=DATASET_COLUMNS);writer.writeheader();writer.writerows(existing);writer.writerow(row)
    temporary.replace(path)
    return row
