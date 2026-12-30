"""Worked Example 3.3. Illustrative extension of WE 3.1, not a member design check."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from mc_civil import RandomVar, run_form_ihlrf, run_chunked_mcs
sys_vars = [
    RandomVar('Zp','normal',1.20e-3,cov=.04),
    RandomVar('fy','lognormal',275.,cov=.07),
    RandomVar('theta_M','lognormal',1.02,cov=.05),
    RandomVar('MD','normal',110.,cov=.10),
    RandomVar('ML','gumbel',95.,cov=.25),
    RandomVar('theta_V','lognormal',1.,cov=.05),
]
def g_mode_flex(x):
    z,fy,t,md,ml,_=np.asarray(x).T
    return 1e3*t*z*fy-(md+ml)
def g_mode_shear(x):
    _,fy,_,md,ml,t=np.asarray(x).T
    return 1e3*t*.0016*fy/np.sqrt(3.)-4*(md+ml)/6.
def g_sys_series(x):
    return np.where((g_mode_flex(x)<=0)|(g_mode_shear(x)<=0),-1.,1.)
def solve(n=10_000_000):
    modes=[run_form_ihlrf(fun,sys_vars) for fun in (g_mode_flex,g_mode_shear)]
    for q in modes:
        if not q['converged'] or q['rel_residual']>1e-6:
            raise RuntimeError('FORM did not meet the acceptance criteria')
    f,s=modes
    rho=float(np.dot(list(f['alpha'].values()),list(s['alpha'].values())))
    # Condition on one standard normal coordinate for a deterministic bivariate integral.
    both,err=quad(lambda u:norm.pdf(u)*norm.cdf((-s['beta']-rho*u)/np.sqrt(1-rho*rho)),
                  -np.inf,-f['beta'],epsabs=1e-14)
    pf=f['pf']+s['pf']-both
    print('FORM flexure shear rho union',f['beta'],s['beta'],rho,pf,flush=True)
    hits=np.zeros(4,dtype=np.int64)
    def count(x):
        a,b=g_mode_flex(x)<=0,g_mode_shear(x)<=0
        hits[:]+=np.count_nonzero([a,b,a&b,a|b],axis=1)
        return np.where(a|b,-1.,1.)
    res=run_chunked_mcs(count,sys_vars,n_total=n,chunk_size=500_000,seed=33)
    assert res['n_fail']==hits[-1]==hits[0]+hits[1]-hits[2]
    return dict(model='WE 3.1 plus independent shear factor, L=6 m, Aw=0.0016 m2',seed=33,
        flex_beta=f['beta'],flex_pf=f['pf'],shear_beta=s['beta'],shear_pf=s['pf'],
        ditlevsen=dict(unimodal_low=max(f['pf'],s['pf']),unimodal_high=f['pf']+s['pf'],
            ditlevsen_low=pf,ditlevsen_high=pf,rho_12=rho,joint=both,quadrature_error=err),
        counts=dict(zip(('flex','shear','intersection','union'),hits.tolist())),
        n_samples=n,chunk_size=500000,mcs_pf=res['pf'],mcs_beta=res['beta'],mcs_ci=res['ci_95_wilson'])
if __name__=='__main__':
    print(json.dumps(solve(),allow_nan=False,indent=2))

