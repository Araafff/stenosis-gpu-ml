"""Separate pending-review index. Never writes the accepted training table."""
import csv
import json
from pathlib import Path
from common import ROOT,ALLOWED,EXCLUDED,read

PATH=ROOT/'pending_review.csv'
COLUMNS=['case_id','model','status','solver_status','physical_time_s','failed_metric','failed_value','threshold','failed_check_times_s','output_path','provenance_signature','basis']


def read_rows():
    if not PATH.exists():raise ValueError('Pending-review index is missing')
    with PATH.open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=COLUMNS:raise ValueError('Pending-review index schema changed')
        rows=list(reader)
    keys=[(r['case_id'],r['model']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate pending-review records')
    if any(r['case_id'] not in set(ALLOWED)|set(EXCLUDED) or r['status']!='PENDING_REVIEW' for r in rows):raise ValueError('Unexpected pending-review record')
    return rows


def atomic_write(rows,initial=False):
    if initial and PATH.exists():raise FileExistsError('Existing pending index will not be overwritten during preparation')
    temporary=PATH.with_name(PATH.name+'.writing')
    with temporary.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=COLUMNS);writer.writeheader();writer.writerows(rows)
    temporary.replace(PATH)


def seed_historical():
    if PATH.exists():return read_rows()
    rows=[]
    for cid in EXCLUDED:
        folder=ROOT/'cases'/cid/'carreau_yasuda';m=read(folder/'metrics.json');n=m['native_solver']
        rows.append({'case_id':cid,'model':'carreau_yasuda','status':'PENDING_REVIEW','solver_status':n['status'],
          'physical_time_s':format(n['physical_time_s'],'.17g'),'failed_metric':'single_step_viscosity_relative_L2_change',
          'failed_value':format(n['single_step_viscosity_relative_L2_change'],'.17g'),'threshold':format(1e-7,'.17g'),
          'failed_check_times_s':'','output_path':str(folder),'provenance_signature':m['provenance_signature'],
          'basis':'Historical pending explicitly excluded by user; original status/data unchanged; not executed or retroactively reclassified by this batch.'})
    atomic_write(rows,initial=True);return rows


def record_case(case_id,model_results):
    if case_id not in ALLOWED:raise ValueError('Pending index write outside authorized batch')
    if read(ROOT/'cases'/case_id/'metrics.json').get('status')!='PENDING_REVIEW':raise ValueError('Pair not classified pending before indexing')
    rows=read_rows();lookup={(v['case_id'],v['model']):v for v in rows}
    for name,result in model_results.items():
        if result['execution_classification']!='PENDING_REVIEW':continue
        e=result['pending_evidence'];n=result['native_solver']
        row={'case_id':case_id,'model':name,'status':'PENDING_REVIEW','solver_status':n['status'],
             'physical_time_s':format(n['physical_time_s'],'.17g'),'failed_metric':e['failed_metric'],
             'failed_value':format(e['failed_value'],'.17g'),'threshold':format(e['threshold'],'.17g'),
             'failed_check_times_s':json.dumps(e['failed_check_times_s'],separators=(',',':')),'output_path':e['output_path'],
             'provenance_signature':result['provenance_signature'],'basis':'Verified complete finite output; only adjacent-step viscosity blocks final five checks at physical time limit. No numerical threshold changed.'}
        key=(case_id,name)
        if key in lookup:
            if lookup[key]!=row:raise ValueError('Existing pending record differs; review required')
        else:rows.append(row);lookup[key]=row
    atomic_write(rows)
