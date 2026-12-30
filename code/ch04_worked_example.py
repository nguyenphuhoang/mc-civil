"""Worked Example 4.1, Tables 4.1–4.3. Run from the repository root.

The older 500 mm beam is a separate problem in legacy_beam_500mm.py.
This script prints its results without changing any reference files.
"""
from __future__ import annotations
import json
from mc_civil import (RandomVar, check_aci318_flexure, check_ec2_flexure,
                      rc_beam_limit_state, run_form_ihlrf, run_sorm_breitung, run_chunked_mcs)

def build_ch04_variables():
    return [
        RandomVar("f_c","lognormal",1.15*30,cov=.145),
        RandomVar("f_y","lognormal",1.145*420,cov=.05),
        RandomVar("A_s","normal",1600.,cov=.02),
        RandomVar("d","normal",.99*540,std=10.),
        RandomVar("theta_R","lognormal",1.02,cov=.06),
        RandomVar("M_D","normal",1.05*120,cov=.10),
        RandomVar("M_L","gumbel",95.,cov=.18),
    ]

def main():
    nominal=(300.,540.,1600.,30.,420.,120.,95.)
    aci=check_aci318_flexure(*nominal)
    ec=check_ec2_flexure(*nominal)
    def g(x):
        return rc_beam_limit_state(x,b_mm=300.)
    rc_vars=build_ch04_variables()
    f=run_form_ihlrf(g,rc_vars)
    if not f["converged"]:
        raise RuntimeError("FORM did not converge")
    s=run_sorm_breitung(g,rc_vars)
    m=run_chunked_mcs(g,rc_vars,n_total=10_000_000,seed=20260401)
    out=dict(ACI_capacity=aci['phiMn_kNm'],ACI_demand=aci['Mu_kNm'],
             EC2_capacity=ec['MRd_kNm'],EC2_demand=ec['MEd_kNm'],
             FORM_beta=f['beta'],SORM_beta=s['beta_sorm'],MCS_beta=m['beta'],
             n_fail=int(m['n_fail']),n_total=10_000_000,pf=m['pf'],seed=20260401)
    print(json.dumps(out,allow_nan=False,indent=2))
    if ([round(out[k],3)for k in ('FORM_beta','SORM_beta','MCS_beta')]!=[3.957,3.932,3.954]
        or m['n_fail']!=385 or m['pf']!=385/10_000_000):
        raise RuntimeError("Reference result differs from Table 4.3")
    return out

if __name__=='__main__':
    main()
