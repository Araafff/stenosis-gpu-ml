"""Physical definitions and unchanged numeric I/O for authorized cases 051--060."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=json.loads((ROOT/'config/simulation.json').read_text())
CONFIG=json.loads(json.dumps(BASE))
ALLOWED=tuple(f'case_{i:03d}' for i in range(51,61))
PRESERVED=('case_001', 'case_002', 'case_004', 'case_005', 'case_006', 'case_007', 'case_008', 'case_009', 'case_010', 'case_011', 'case_012', 'case_013', 'case_014', 'case_015', 'case_017', 'case_018', 'case_019', 'case_021', 'case_022', 'case_025', 'case_026', 'case_027', 'case_029', 'case_030', 'case_032', 'case_033', 'case_034', 'case_036', 'case_037', 'case_038', 'case_040', 'case_041', 'case_042', 'case_044', 'case_045', 'case_046', 'case_048', 'case_049', 'case_050')
EXCLUDED=('case_003', 'case_016', 'case_020', 'case_023', 'case_024', 'case_028', 'case_031', 'case_035', 'case_039', 'case_043', 'case_047')
def configure(case_id):
    if case_id not in ALLOWED:raise ValueError('Unauthorized batch case')
    data=json.loads((ROOT/f'config/final10/cases/{case_id}.json').read_text())
    CONFIG.clear();CONFIG.update(data)
    return CONFIG
H=CONFIG['H_m'];Q=CONFIG['target_q_m2_per_s'];RHO=CONFIG['density_kg_per_m3']
MODELS={'newtonian':'Newtonian','carreau_yasuda':'CY'}
DATASET_COLUMNS=['case_id','geometry_id','S_height_reduction','full_stenosis_length_m','Umean_m_per_s','q_m2_per_s',
                 'E_percent','label_non_newtonian_effect_above_10pct','threshold_percent','tau_ref_Pa',
                 'newtonian_pressure_drop_Pa','carreau_yasuda_pressure_drop_Pa',
                 'newtonian_downstream_mean_WSS_Pa','carreau_yasuda_downstream_mean_WSS_Pa',
                 'resolution_across_height','dt_s','verification_status']


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(2**20),b''):result.update(chunk)
    return result.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def dump(path,value):
    def native(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError('Unsupported JSON type: '+type(v).__name__)
    path=Path(path);temporary=path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False,default=native)+'\n');temporary.replace(path)


def read_csv(path):return pd.read_csv(path,float_precision='round_trip')


def law(g,model='CY'):
    g=np.asarray(g,dtype=float)
    if model=='Newtonian':return np.full_like(g,.0035)
    return .0035+(.16-.0035)*(1+(8.2*g)**.64)**((.2128-1)/.64)


def wall_geometry(x,wall,reduction=None):
    reduction=CONFIG['geometry']['height_reduction_fraction'] if reduction is None else reduction
    half=CONFIG['geometry']['half_length_over_H']
    x=np.asarray(x);z=(x/H-8.)/half
    inside=abs(z)<1
    bottom=np.where(inside,reduction*H/4*(1+np.cos(np.pi*z)),0.)
    slope=np.where(inside,-reduction*np.pi/(4*half)*np.sin(np.pi*z),0.)
    y=bottom if wall=='bottom' else H-bottom;slope=slope if wall=='bottom' else -slope
    scale=np.sqrt(1+slope*slope);tangent=np.stack([np.ones_like(x)/scale,slope/scale],axis=-1)
    normal=(-1 if wall=='bottom' else 1)*np.stack([-slope/scale,np.ones_like(x)/scale],axis=-1)
    return y,slope,tangent,normal


def wall_x():return np.linspace(.5*H,19.5*H,761)


def arc_average(frame,column,region):
    numerator=length=0.
    for _,wall in frame.groupby('wall'):
        wall=wall.loc[wall.x_m.between(region[0]*H-1e-14,region[1]*H+1e-14)].sort_values('x_m')
        if len(wall)<2:raise ValueError('Incomplete physical wall region')
        weight=np.sqrt(1+wall.wall_slope.to_numpy()**2)
        numerator+=np.trapezoid(wall[column]*weight,wall.x_m);length+=np.trapezoid(weight,wall.x_m)
    return float(numerator/length)


LIMITS={'velocity_relative_L2_change':1e-8,'WSS_relative_L2_change':1e-6,
        'pressure_drop_relative_change':1e-7,'viscosity_relative_L2_change':1e-7,
        'single_step_viscosity_relative_L2_change':1e-7,'poststream_law_residual_over_mu0':1e-6,
        'same_phase_law_max_abs_Pa_s':1e-10}
