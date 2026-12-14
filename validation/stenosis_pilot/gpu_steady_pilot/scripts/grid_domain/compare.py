"""Saved-data grid/domain sensitivity using the original physical definitions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import CONFIG,H,read_csv,table,dump,arc_average


def case_dir(run,kind,model,n):return Path(run)/kind/model/f'N{n}'


def matched(a,b):
    a=a.sort_values(['wall','x_m']).reset_index(drop=True);b=b.sort_values(['wall','x_m']).reset_index(drop=True)
    if a.duplicated(['wall','x_m']).any() or b.duplicated(['wall','x_m']).any():raise ValueError('Duplicate wall coordinates')
    assert a.wall.tolist()==b.wall.tolist();np.testing.assert_array_equal(a.x_m,b.x_m)
    np.testing.assert_allclose(a.y_m,b.y_m,rtol=0,atol=1e-14);return a,b


def wss_l2(a,b):
    a,b=matched(a,b);lo,hi=CONFIG['grid_wss_region_over_H'];num=den=0.
    for wall in ('bottom','top'):
        use=(b.wall==wall)&b.x_m.between(lo*H-1e-14,hi*H+1e-14);w=np.sqrt(1+b.loc[use,'wall_slope']**2)
        num+=np.trapezoid((a.loc[use,'signed_WSS_Pa']-b.loc[use,'signed_WSS_Pa'])**2*w,b.loc[use,'x_m'])
        den+=np.trapezoid(b.loc[use,'signed_WSS_Pa']**2*w,b.loc[use,'x_m'])
    if den<=0:raise ValueError('Zero WSS norm scale')
    return float(np.sqrt(num/den))


def pair(run,kind,n):
    a,b=matched(*[read_csv(case_dir(run,kind,m,n)/'wall_data.csv') for m in ('Newtonian','CY')])
    d=a.copy();d['difference']=abs(a.WSS_magnitude_Pa-b.WSS_magnitude_Pa)
    tau_ref=arc_average(a,'WSS_magnitude_Pa',CONFIG['upstream_reference_region_over_H'])
    if tau_ref<=0:raise ValueError('Invalid upstream Newtonian WSS scale')
    E=100*arc_average(d,'difference',CONFIG['downstream_comparison_region_over_H'])/tau_ref
    out=pd.DataFrame({'wall':a.wall,'x_m':a.x_m,'y_m':a.y_m,'wall_slope':a.wall_slope,
      'Newtonian_signed_WSS_Pa':a.signed_WSS_Pa,'CY_signed_WSS_Pa':b.signed_WSS_Pa,
      'Newtonian_WSS_magnitude_Pa':a.WSS_magnitude_Pa,'CY_WSS_magnitude_Pa':b.WSS_magnitude_Pa,
      'absolute_WSS_magnitude_difference_Pa':d.difference,'difference_over_upstream_Newtonian_reference':d.difference/tau_ref})
    target=Path(run)/'comparisons';table(target/f'{kind}_N{n}_wall_comparison',out)
    result={'N':n,'domain':kind,'tau_ref_Pa':tau_ref,'E_percent':float(E),'upstream_region_x_over_H':[4,5],'downstream_region_x_over_H':[9,14],
      'definition':'100*both-wall arc-length mean abs(abs(tau_CY)-abs(tau_Newtonian)) over[9H,14H] / Newtonian both-wall arc-length mean abs(tau) over[4H,5H]'}
    dump(target/f'{kind}_N{n}_E.json',result);return result


def grid(run):
    pair_metrics={n:pair(run,'base',n) for n in (50,100,200)};rows=[]
    for n in (50,100,200):
        for model in ('Newtonian','CY'):
            d=case_dir(run,'base',model,n);f=case_dir(run,'base',model,200)
            m=json.loads((d/'metrics.json').read_text());fine=json.loads((f/'metrics.json').read_text())
            if abs(fine['pressure_drop_Pa'])<=0:raise ValueError('Zero fine-grid pressure-drop scale')
            rows.append({'model':model,'N':n,'pressure_drop_Pa':m['pressure_drop_Pa'],
              'pressure_drop_relative_difference_from_N200':abs(m['pressure_drop_Pa']-fine['pressure_drop_Pa'])/abs(fine['pressure_drop_Pa']),
              'WSS_relative_L2_difference_from_N200':wss_l2(read_csv(d/'wall_data.csv'),read_csv(f/'wall_data.csv')),
              'E_percent':pair_metrics[n]['E_percent'],'tau_ref_Pa':pair_metrics[n]['tau_ref_Pa'],
              'mass_imbalance':m['mass_imbalance'],'inlet_q_relative_error':m['inlet_q_relative_error']})
    saved=table(Path(run)/'grid_sensitivity',pd.DataFrame(rows));checks={}
    for model in ('Newtonian','CY'):
        r=saved[(saved.model==model)&(saved.N==100)].iloc[0]
        checks[model+'_pressure_drop_N100_N200']=bool(r.pressure_drop_relative_difference_from_N200<CONFIG['acceptance']['pressure_drop_grid_change'])
        checks[model+'_WSS_L2_N100_N200']=bool(r.WSS_relative_L2_difference_from_N200<CONFIG['acceptance']['wss_profile_relative_L2_grid_change'])
    delta=abs(pair_metrics[200]['E_percent']-pair_metrics[100]['E_percent'])
    checks['E_N100_N200']=bool(delta<CONFIG['acceptance']['E_grid_change_percentage_points'])
    result={'passed':all(checks.values()),'checks':checks,'E_change_percentage_points':delta,
      'criteria':{'pressure_drop_relative_change':.02,'WSS_relative_L2_change':.05,'E_change_percentage_points':1.},'convergence_order_claimed':False}
    dump(Path(run)/'grid_sensitivity_status.json',result);return result


def domain(run):
    rows=[];checks={}
    for model in ('Newtonian','CY'):
        b=json.loads((case_dir(run,'base',model,200)/'metrics.json').read_text());e=json.loads((case_dir(run,'extended',model,200)/'metrics.json').read_text())
        for key,limit in (('pressure_drop_Pa','extended_domain_pressure_drop_change'),('downstream_mean_WSS_Pa','extended_domain_downstream_WSS_change')):
            if abs(b[key])<=0:raise ValueError('Zero domain-comparison scale')
            change=abs(e[key]-b[key])/abs(b[key]);passed=bool(change<CONFIG['acceptance'][limit]);checks[model+'_'+key]=passed
            rows.append({'model':model,'quantity':key,'base_value':b[key],'extended_value':e[key],'absolute_difference':abs(e[key]-b[key]),'relative_difference':change,'acceptance_limit':CONFIG['acceptance'][limit],'passed':int(passed)})
    table(Path(run)/'domain_sensitivity',pd.DataFrame(rows));pair(run,'extended',200)
    result={'passed':all(checks.values()),'checks':checks,'physical_measurement_sections_preserved':True,'base_x_over_H':[0,20],
      'extended_x_over_H':[-4,28],'action_if_failed':'Retain results and reassess/enlarge domain; no automatic rerun.'}
    dump(Path(run)/'domain_sensitivity_status.json',result);return result
