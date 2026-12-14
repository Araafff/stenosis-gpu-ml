"""Independent root finding/quadrature for equal-flow fully developed inlets."""
import json
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from common import ROOT,CONFIG,H,Q,law,dump,table


def integrate_profile(gradient,y,viscosity_function,tight=False):
    h=H/2
    def gamma(r):
        if r==0:return 0.
        stress=gradient*r
        return brentq(lambda value:float(viscosity_function(value))*value-stress,0,stress/CONFIG['muinf_Pa_s']*(1+1e-12),xtol=1e-13 if tight else 1e-11,rtol=1e-13 if tight else 1e-11)
    return np.array([quad(gamma,abs(float(v)-h),h,epsabs=1e-14 if tight else 1e-12,epsrel=1e-11 if tight else 1e-9,limit=200)[0] for v in np.atleast_1d(y)])


def profile(model, gradient, y, tight=False):
    if model=='Newtonian':
        return gradient/(2*CONFIG['newtonian_mu_Pa_s'])*np.asarray(y)*(H-np.asarray(y))
    return integrate_profile(gradient,y,law,tight)


def reference(model,tight=False):
    if model=='Newtonian':
        gradient=12*CONFIG['newtonian_mu_Pa_s']*Q/H**3
        integrated_q=gradient*H**3/(12*CONFIG['newtonian_mu_Pa_s'])
    else:
        h=H/2
        def flow(gradient):
            def gamma(r):
                if r==0:return 0.
                stress=gradient*r
                return brentq(lambda g:float(law(g))*g-stress,0,stress/CONFIG['muinf_Pa_s']*(1+1e-12),xtol=1e-13,rtol=1e-13)
            return 2*quad(lambda r:r*gamma(r),0,h,epsabs=1e-15 if tight else 1e-13,epsrel=1e-11 if tight else 1e-9)[0]
        gradient=brentq(lambda value:flow(value)-Q,1e-9,100000,xtol=1e-10 if tight else 1e-8,rtol=1e-13)
        integrated_q=flow(gradient)
    np.testing.assert_allclose(integrated_q,Q,rtol=1e-9,atol=1e-15)
    return {'model':model,'pressure_gradient_Pa_per_m':float(gradient),'Umean_m_per_s':Q/H,
            'Umax_m_per_s':float(profile(model,gradient,[H/2],tight)[0]),'q_m2_per_s':Q,
            'wall_WSS_Pa':float(gradient*H/2),'integrated_q_m2_per_s':float(integrated_q)}


def prepare():
    summaries=[]
    for model in ('Newtonian','CY'):
        coarse,fine=reference(model),reference(model,True)
        ys=np.linspace(0,H,101)
        difference=float(np.max(abs(profile(model,coarse['pressure_gradient_Pa_per_m'],ys)-profile(model,fine['pressure_gradient_Pa_per_m'],ys,True))))
        assert difference<1e-10
        fine['tolerance_tightening_max_velocity_change_m_per_s']=difference
        summaries.append(fine)
        for n in CONFIG['resolutions']:
            y=np.linspace(0,H,n+1); u=profile(model,fine['pressure_gradient_Pa_per_m'],y,True)
            factor=Q/np.trapezoid(u,y)
            assert abs(factor-1)<.001, 'Nodal inlet normalization exceeds 0.1%'
            normalized=u*factor
            np.testing.assert_allclose(np.trapezoid(normalized,y),Q,rtol=1e-14,atol=1e-18)
            directory=ROOT/'config/inlets';directory.mkdir(exist_ok=True)
            np.savetxt(directory/f'{model}_N{n}.dat',np.column_stack((y,normalized)),fmt='%.17g',header='y_m ux_m_per_s',comments='# ')
            dump(directory/f'{model}_N{n}.json',{'continuum':fine,'nodal_flux_normalization':float(factor),'discrete_q_m2_per_s':float(np.trapezoid(normalized,y))})
    # Known parabolic limit, independent of the CY root solver.
    test_y=np.linspace(0,H,97); gradient=12*CONFIG['newtonian_mu_Pa_s']*Q/H**3
    expected=6*(Q/H)*(test_y/H)*(1-test_y/H)
    numerical_limit=integrate_profile(gradient,test_y,lambda g:CONFIG['newtonian_mu_Pa_s'],True)
    error=float(max(abs(numerical_limit-expected)))
    assert error<1e-14
    table(ROOT/'results/independent_reference',pd.DataFrame(summaries))
    dump(ROOT/'logs/reference_checks.json',{'status':'PASS','Newtonian_limit_max_absolute_velocity_error_m_per_s':error,'tolerance_tightening_passed':True})
    print('Independent equal-q references and nodal inlet data prepared; no flow simulation executed.')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':prepare()
