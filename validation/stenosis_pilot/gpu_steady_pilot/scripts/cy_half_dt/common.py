"""Strict numeric I/O and unchanged physical comparison definitions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def dump(path,value):
    def native(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError('Unsupported JSON type: '+type(v).__name__)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=native)+'\n')


def csv(path):return pd.read_csv(path,float_precision='round_trip')


def save_csv(path,frame):
    frame.to_csv(path,index=False,float_format='%.17g')
    reopened=csv(path)
    if len(reopened)!=len(frame) or list(reopened)!=list(frame):raise ValueError('Saved comparison table mismatch')


def flux_metrics(frame):
    a,b=[frame.loc[frame.section.eq(name)].iloc[0] for name in ('inlet','outlet')]
    imbalance=abs(a.mass_flow_kg_per_m_s-b.mass_flow_kg_per_m_s)/(.5*(abs(a.mass_flow_kg_per_m_s)+abs(b.mass_flow_kg_per_m_s)))
    return {'inlet_q_m2_per_s':float(a.volume_flow_m2_per_s),'outlet_q_m2_per_s':float(b.volume_flow_m2_per_s),
            'inlet_mass_flow_kg_per_m_s':float(a.mass_flow_kg_per_m_s),'outlet_mass_flow_kg_per_m_s':float(b.mass_flow_kg_per_m_s),
            'mass_imbalance_fraction':float(imbalance),'inlet_q_relative_error':float(abs(a.volume_flow_m2_per_s-3e-5)/3e-5)}


def arc_mean(walls,column,region):
    numerator=length=0.
    for _,w in walls.groupby('wall'):
        w=w.loc[w.x_m.between(region[0]*.003-1e-14,region[1]*.003+1e-14)].sort_values('x_m')
        if len(w)<2:raise ValueError('Missing wall region')
        weight=np.sqrt(1+w.wall_slope.to_numpy()**2)
        numerator+=np.trapezoid(w[column]*weight,w.x_m);length+=np.trapezoid(weight,w.x_m)
    return float(numerator/length)
