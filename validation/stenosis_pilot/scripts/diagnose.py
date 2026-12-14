"""Read previous results and sources; save measured diagnosis, not a narrative."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT,CONFIG,law,dump,sha


def preserve(create=False):
    manifest=ROOT/'logs/protected_files_before.json'
    if create and not manifest.exists():
        directories=[ROOT.parent/name for name in ('viscosity_check','newtonian_flow_check','carreau_yasuda_flow_check','visualization')]
        directories.append(Path(CONFIG['openlb_root']))
        files={str(p):sha(p) for directory in directories for p in directory.rglob('*') if p.is_file()}
        files.update({str(p):sha(p) for p in ROOT.parent.iterdir() if p.is_file()})
        dump(manifest,files)
    saved=json.loads(manifest.read_text())
    changed=[p for p,digest in saved.items() if not Path(p).is_file() or sha(p)!=digest]
    if changed:raise RuntimeError(f'Original file preservation failed: {changed[:5]}')
    return len(saved)


def main():
    count=preserve(True)
    directory=ROOT.parent/'carreau_yasuda_flow_check/results/N200'
    columns=['x_m','y_m','shear_rate_stress_per_s','dynamic_viscosity_Pa_s']
    raw=pd.read_csv(directory/'raw_field.csv',converters={c:float for c in columns})
    predicted=law(raw.shear_rate_stress_per_s)
    delta=abs(raw.dynamic_viscosity_Pa_s-predicted)
    x=np.sort(raw.x_m.unique());i=int(delta.to_numpy().argmax());middle=raw.x_m==x[len(x)//2]
    data={'status':'HISTORICAL_EXPORT_PAIR_INCONSISTENT','maximum_difference_Pa_s':float(delta.iloc[i]),
          'location_m':[float(raw.x_m.iloc[i]),float(raw.y_m.iloc[i])],
          'middle_maximum_difference_Pa_s':float(delta[middle].max()),
          'established':'Existing bulk OMEGA is updated before collision; saved stress shear is evaluated after streaming. End boundaries use local FD reconstruction.',
          'not_established':'The stage difference alone does not prove the cause of the 0.0395 Pa s residual, or that stresses/viscosity have converged.',
          'pilot_gate':'Actual same-phase collision pairs, poststream law closure, adjacent-step viscosity and all-field steady checks, followed by independently verified zero-stenosis controls. Both controls must pass before any stenosis run.',
          'physical_issue_resolved':False,'original_files_preserved':count,'simulations_executed_by_diagnosis':False}
    dump(ROOT/'logs/existing_output_diagnosis.json',data)
    print(f"Historical CY export max residual {data['maximum_difference_Pa_s']:.12g} Pa s at {data['location_m']} m; middle {data['middle_maximum_difference_Pa_s']:.12g} Pa s.")
    print('Not declared resolved. New same-phase, adjacent-step and full-field control gates are mandatory.')
    return data


if __name__=='__main__':main()
