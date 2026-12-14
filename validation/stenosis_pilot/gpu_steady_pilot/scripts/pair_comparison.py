"""N50 model comparison from saved numerical wall/pressure data only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import CONFIG,H,read_csv,table,dump,arc_average


def pair(run):
    run=Path(run);folder=run/'comparisons';folder.mkdir(exist_ok=True)
    a,b=[read_csv(run/model/'wall_data.csv').sort_values(['wall','x_m']).reset_index(drop=True) for model in ('Newtonian','CY')]
    if a.duplicated(['wall','x_m']).any() or b.duplicated(['wall','x_m']).any():raise ValueError('Duplicate wall coordinates')
    assert a.wall.tolist()==b.wall.tolist()
    np.testing.assert_array_equal(a.x_m,b.x_m);np.testing.assert_allclose(a.y_m,b.y_m,rtol=0,atol=1e-14)
    delta=a.copy();delta['difference']=abs(a.WSS_magnitude_Pa-b.WSS_magnitude_Pa)
    tau_ref=arc_average(a,'WSS_magnitude_Pa',CONFIG['upstream_reference_region_over_H'])
    if tau_ref<=0:raise ValueError('Nonpositive upstream Newtonian WSS scale')
    E=100*arc_average(delta,'difference',CONFIG['downstream_comparison_region_over_H'])/tau_ref
    out=pd.DataFrame({'wall':a.wall,'x_m':a.x_m,'y_m':a.y_m,'wall_slope':a.wall_slope,
        'Newtonian_signed_WSS_Pa':a.signed_WSS_Pa,'CY_signed_WSS_Pa':b.signed_WSS_Pa,
        'Newtonian_WSS_magnitude_Pa':a.WSS_magnitude_Pa,'CY_WSS_magnitude_Pa':b.WSS_magnitude_Pa,
        'absolute_WSS_magnitude_difference_Pa':delta.difference,
        'difference_over_upstream_Newtonian_reference':delta.difference/tau_ref})
    table(folder/'N50_wall_comparison',out)
    result={'scope':'N50 steady GPU pilot; grid and domain sensitivity pending','N':50,'tau_ref_Pa':tau_ref,'E_percent':float(E),
        'upstream_region_x_over_H':CONFIG['upstream_reference_region_over_H'],'downstream_region_x_over_H':CONFIG['downstream_comparison_region_over_H'],
        'definition':'E=100*both-wall arc-length mean of abs(abs(tau_CY)-abs(tau_Newtonian)) over[9H,14H] / Newtonian both-wall arc-length mean abs(tau) over[4H,5H].',
        'grid_sensitivity':'PENDING','full_pilot_verified':False}
    dump(folder/'N50_E.json',result)
    n,c=[json.loads((run/model/'metrics.json').read_text()) for model in ('Newtonian','CY')]
    rows=[]
    for key,unit in [('pressure_drop_Pa','Pa'),('downstream_mean_WSS_Pa','Pa'),('inlet_q_m2_per_s','m2/s'),('outlet_q_m2_per_s','m2/s')]:
        x,y=float(n[key]),float(c[key]);rows.append({'quantity':key,'unit':unit,'Newtonian':x,'CY':y,'absolute_difference':abs(y-x),'difference_over_Newtonian_scale':abs(y-x)/max(abs(x),1e-300)})
    table(folder/'N50_model_comparison',pd.DataFrame(rows));return result
