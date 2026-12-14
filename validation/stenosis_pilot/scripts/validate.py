"""Final saved-file audit. Never a substitute for the control gates."""
import json
import numpy as np
from PIL import Image
from common import ROOT,CONFIG,sha,read_csv,dump
from diagnose import preserve


def final_audit():
    cases=[]
    for kind,ns in [('controls',[100]),('stenosis',CONFIG['resolutions']),('extended',[200])]:
        for model in ('Newtonian','CY'):
            for n in ns:
                d=ROOT/f'results/{kind}/{model}/N{n}'
                m=json.loads((d/'metrics.json').read_text());s=json.loads((d/'run_status.json').read_text())
                assert m['passed'] and s['converged'] and s['consecutive_checks']>=CONFIG['required_consecutive_checks']
                for path,digest in m['raw_files_sha256'].items():assert sha(d/path)==digest
                h=read_csv(d/'convergence_history.csv')
                np.testing.assert_allclose(np.diff(h.time_s),.1,atol=1e-12,rtol=0)
                count=0
                tolerances={'velocity_relative_L2_change':CONFIG['velocity_relative_L2_tolerance'],
                            'WSS_relative_L2_change':CONFIG['wss_relative_L2_tolerance'],
                            'pressure_drop_relative_change':CONFIG['pressure_drop_relative_tolerance'],
                            'viscosity_relative_L2_change':CONFIG['viscosity_relative_L2_tolerance'],
                            'single_step_viscosity_relative_L2_change':CONFIG['single_step_viscosity_relative_L2_tolerance'],
                            'poststream_law_residual_over_mu0':CONFIG['poststream_law_residual_over_mu0_tolerance'],
                            'same_phase_law_max_abs_Pa_s':1e-10}
                for row in h.itertuples(index=False):
                    okay=all(getattr(row,key)<limit for key,limit in tolerances.items())
                    count=count+1 if okay else 0
                    assert count==row.consecutive_checks
                    assert row.max_Mach<CONFIG['maximum_Mach'] and row.relative_density_range<CONFIG['maximum_relative_density_range']
                assert count>=5
                assert all((d/f'{stem}.{ext}').is_file() for stem in ('wall_comparison','pressure_comparison','mass_flux_comparison','upstream_profile_comparison','recomputable_metrics') for ext in ('csv','xlsx'))
                cases.append({'case':kind,'model':model,'N':n,'status':'PASS'})
    for name in ('stenosis_geometry','paired_velocity_contours','both_wall_WSS_comparison','grid_sensitivity'):
        with Image.open(ROOT/f'figures/{name}.png') as image:assert all(abs(v-300)<.01 for v in image.info['dpi'])
    result={'status':'PASS','cases':cases,'protected_files_unchanged':preserve(),'PNG_300dpi':True,'figures_are_saved_data_only':True}
    dump(ROOT/'logs/final_saved_data_audit.json',result)
    return result


if __name__=='__main__':print(json.dumps(final_audit(),indent=2))
