"""Shared units, geometry, and plain saved-table I/O."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT/'config/grid_domain/pilot.json').read_text())
H = CONFIG['H_m']
RHO = CONFIG['density_kg_per_m3']
Q = CONFIG['target_q_m2_per_s']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_native(value):
    """Convert NumPy values while retaining JSON booleans and numeric types."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        native=value.item()
        if type(native) is type(value):
            raise TypeError(f"Unsupported NumPy scalar for JSON: {type(value).__name__}")
        return json_native(native)
    if isinstance(value, np.ndarray):
        return json_native(value.tolist())
    if isinstance(value, dict):
        return {json_native(k): json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(v) for v in value]
    return value


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_native(value), indent=2, allow_nan=False)+'\n')


def read_csv(path):
    header = pd.read_csv(path, nrows=0).columns
    strings = {'model','wall','quantity','unit','kind','case','section','status'}
    return pd.read_csv(path, converters={c:float for c in header if c not in strings})


def table(path, frame):
    """Save 17-digit CSV and a single plain numeric Excel sheet, then reopen."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path.with_suffix('.csv'),index=False,float_format='%.17g')
    book=Workbook(); sheet=book.active; sheet.title='Comparison'
    sheet.append(list(frame.columns))
    for row in frame.itertuples(index=False,name=None):
        sheet.append([int(v) if isinstance(v,(bool,np.bool_)) else v for v in row])
    book.save(path.with_suffix('.xlsx'))
    saved=read_csv(path.with_suffix('.csv'))
    book=load_workbook(path.with_suffix('.xlsx'),read_only=False,data_only=False)
    assert len(book.worksheets)==1
    rows=list(book.active.values)
    assert list(rows[0])==list(saved.columns) and len(rows)==len(saved)+1
    for cells in book.active:
        assert all(not cell.has_style and cell.data_type!='f' for cell in cells)
    for index,column in enumerate(saved):
        if pd.api.types.is_numeric_dtype(saved[column]):
            np.testing.assert_allclose([r[index] for r in rows[1:]], saved[column],rtol=1e-13,atol=1e-15)
    book.close()
    return saved


def law(g, model='CY'):
    g=np.asarray(g)
    if model=='Newtonian':
        return np.full_like(g,CONFIG['newtonian_mu_Pa_s'],dtype=float)
    return CONFIG['muinf_Pa_s']+(CONFIG['mu0_Pa_s']-CONFIG['muinf_Pa_s'])*(1+(CONFIG['lambda_s']*g)**CONFIG['a'])**((CONFIG['n']-1)/CONFIG['a'])


def wall_geometry(x, wall, reduction=.4):
    x=np.asarray(x); z=(x/H-CONFIG['geometry']['centre_x_over_H'])/CONFIG['geometry']['half_length_over_H']
    inside=abs(z)<1
    bump=np.where(inside,reduction*H/4*(1+np.cos(np.pi*z)),0)
    slope=np.where(inside,-reduction*np.pi/(4*CONFIG['geometry']['half_length_over_H'])*np.sin(np.pi*z),0)
    y=bump if wall=='bottom' else H-bump
    slope=slope if wall=='bottom' else -slope
    scale=np.sqrt(1+slope*slope)
    tangent=np.stack([np.ones_like(x)/scale,slope/scale],axis=-1)
    sign=-1 if wall=='bottom' else 1
    normal=sign*np.stack([-slope/scale,np.ones_like(x)/scale],axis=-1)
    return y,slope,tangent,normal


def wall_x():
    s=CONFIG['wall_sampling']
    return np.linspace(s['start_x_over_H']*H,s['end_x_over_H']*H,s['intervals']+1)


def arc_average(frame, column, region):
    numerator=length=0.
    for _,w in frame.groupby('wall'):
        w=w.loc[w.x_m.between(region[0]*H-1e-14,region[1]*H+1e-14)].sort_values('x_m')
        if len(w)<2:
            raise ValueError('Insufficient common wall samples')
        weight=np.sqrt(1+w.wall_slope.to_numpy()**2)
        numerator+=np.trapezoid(w[column]*weight,w.x_m)
        length+=np.trapezoid(weight,w.x_m)
    return float(numerator/length)
