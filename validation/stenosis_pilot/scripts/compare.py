"""Saved-data grid/domain sensitivity and equal-flow model comparisons."""
import json
import numpy as np
import pandas as pd
from common import ROOT,CONFIG,H,read_csv,table,dump,arc_average


def case_dir(kind,model,n):return ROOT/f'results/{kind}/{model}/N{n}'


def matched(a,b):
    a=a.sort_values(['wall','x_m']).reset_index(drop=True)
    b=b.sort_values(['wall','x_m']).reset_index(drop=True)
    if a.duplicated(['wall','x_m']).any() or b.duplicated(['wall','x_m']).any():
        raise ValueError('Duplicate physical wall samples')
    assert a.wall.tolist()==b.wall.tolist()
    np.testing.assert_array_equal(a.x_m,b.x_m)
    np.testing.assert_allclose(a.y_m,b.y_m,rtol=0,atol=1e-14)
    return a,b


def wss_l2(coarse,fine):
    a,b=matched(coarse,fine); low,high=CONFIG['grid_wss_region_over_H']
    numerator=denominator=0.
    for wall in ('bottom','top'):
        mask=(b.wall==wall)&b.x_m.between(low*H-1e-14,high*H+1e-14)
        weight=np.sqrt(1+b.loc[mask,'wall_slope']**2)
        numerator+=np.trapezoid((a.loc[mask,'signed_WSS_Pa']-b.loc[mask,'signed_WSS_Pa'])**2*weight,b.loc[mask,'x_m'])
        denominator+=np.trapezoid(b.loc[mask,'signed_WSS_Pa']**2*weight,b.loc[mask,'x_m'])
    if denominator<=0:raise ValueError('Zero WSS L2 reference scale')
    return float(np.sqrt(numerator/denominator))


def pair(kind,n):
    newt,cy=[read_csv(case_dir(kind,model,n)/'wall_data.csv') for model in ('Newtonian','CY')]
    a,b=matched(newt,cy)
    delta=a.copy();delta['absolute_model_difference_Pa']=abs(a.WSS_magnitude_Pa-b.WSS_magnitude_Pa)
    tau_ref=arc_average(a,'WSS_magnitude_Pa',CONFIG['upstream_reference_region_over_H'])
    if tau_ref<=0:raise ValueError('Invalid Newtonian upstream WSS reference')
    E=100*arc_average(delta,'absolute_model_difference_Pa',CONFIG['downstream_comparison_region_over_H'])/tau_ref
    output=pd.DataFrame({'wall':a.wall,'x_m':a.x_m,'y_m':a.y_m,'wall_slope':a.wall_slope,
                         'Newtonian_signed_WSS_Pa':a.signed_WSS_Pa,'CY_signed_WSS_Pa':b.signed_WSS_Pa,
                         'Newtonian_WSS_magnitude_Pa':a.WSS_magnitude_Pa,'CY_WSS_magnitude_Pa':b.WSS_magnitude_Pa,
                         'absolute_WSS_magnitude_difference_Pa':delta.absolute_model_difference_Pa,
                         'difference_over_upstream_Newtonian_reference':delta.absolute_model_difference_Pa/tau_ref})
    table(ROOT/f'results/comparisons/{kind}_N{n}_wall_comparison',output)
    dump(ROOT/f'results/comparisons/{kind}_N{n}_E.json',{'tau_ref_Pa':tau_ref,'E_percent':float(E),'region_x_over_H':CONFIG['downstream_comparison_region_over_H'],'weighting':'both wall arc lengths'})
    return float(E),tau_ref


def grid():
    per_n={};rows=[]
    for n in CONFIG['resolutions']:
        E,tau_ref=pair('stenosis',n); per_n[n]=E
        for model in ('Newtonian','CY'):
            d=case_dir('stenosis',model,n);m=json.loads((d/'metrics.json').read_text())
            fine=json.loads((case_dir('stenosis',model,200)/'metrics.json').read_text())
            error=abs(m['pressure_drop_Pa']-fine['pressure_drop_Pa'])/abs(fine['pressure_drop_Pa'])
            werror=wss_l2(read_csv(d/'wall_data.csv'),read_csv(case_dir('stenosis',model,200)/'wall_data.csv'))
            rows.append({'model':model,'N':n,'pressure_drop_Pa':m['pressure_drop_Pa'],'pressure_drop_relative_difference_from_N200':error,
                         'WSS_relative_L2_difference_from_N200':werror,'E_percent':E,'tau_ref_Pa':tau_ref,
                         'mass_imbalance':m['mass_imbalance'],'inlet_q_relative_error':m['inlet_q_relative_error']})
    saved=table(ROOT/'results/grid_sensitivity',pd.DataFrame(rows))
    checks={}
    for model in ('Newtonian','CY'):
        r=saved.loc[(saved.model==model)&(saved.N==100)].iloc[0]
        checks[f'{model}_pressure_drop_N100_N200']=r.pressure_drop_relative_difference_from_N200<CONFIG['acceptance']['pressure_drop_grid_change']
        checks[f'{model}_WSS_L2_N100_N200']=r.WSS_relative_L2_difference_from_N200<CONFIG['acceptance']['wss_profile_relative_L2_grid_change']
    checks['E_N100_N200']=abs(per_n[200]-per_n[100])<CONFIG['acceptance']['E_grid_change_percentage_points']
    result={'passed':all(checks.values()),'checks':{key:bool(value) for key,value in checks.items()},'E_change_percentage_points':abs(per_n[200]-per_n[100]),'convergence_order_claimed':False}
    dump(ROOT/'results/grid_sensitivity_status.json',result)
    print('Grid sensitivity:',json.dumps(result));return result


def domain():
    rows=[];checks={}
    for model in ('Newtonian','CY'):
        base=json.loads((case_dir('stenosis',model,200)/'metrics.json').read_text())
        extended=json.loads((case_dir('extended',model,200)/'metrics.json').read_text())
        for quantity,limit in [('pressure_drop_Pa','extended_domain_pressure_drop_change'),('downstream_mean_WSS_Pa','extended_domain_downstream_WSS_change')]:
            change=abs(extended[quantity]-base[quantity])/abs(base[quantity]);passed=change<CONFIG['acceptance'][limit]
            checks[f'{model}_{quantity}']=bool(passed)
            rows.append({'model':model,'quantity':quantity,'base_value':base[quantity],'extended_value':extended[quantity],'absolute_difference':abs(extended[quantity]-base[quantity]),'relative_difference':change,'acceptance_limit':CONFIG['acceptance'][limit],'passed':int(passed)})
    table(ROOT/'results/domain_sensitivity',pd.DataFrame(rows));pair('extended',200)
    result={'passed':all(checks.values()),'checks':checks,'physical_measurement_sections_preserved':True,'action_if_failed':'Enlarge domain and reassess; retain results and mark pilot incomplete.'}
    dump(ROOT/'results/domain_sensitivity_status.json',result)
    print('Inlet/outlet sensitivity:',json.dumps(result));return result
