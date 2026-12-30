"""WE 4.4. Compare the default section solver to a higher-resolution FORM search."""
from pathlib import Path
import math,json,sys
import numpy as np
sys.path.insert(0,'scripts')
from rebuild_sus import m,rv,area,col
from scipy.optimize import minimize
from scipy.stats import norm


def g_resolved(x,ecc):
    fc,fy,As,theta,D,L=np.asarray(x).T
    return theta*m.rc_column_pm_capacity(fc,fy,As,ecc_mm=ecc,n_iter=52)[0]-D-L


def variables(ecc,phi):
    P=float(m.rc_column_pm_capacity(35.,420.,area,ecc)[0])*phi/2.8
    return col[:4]+[rv("D","normal",1.05*P,.10),rv("L","gumbel",P,.18)]


def solve_column(eh,phi):
    """Size equal loads at the supplied nominal phi. Count only evaluations within FORM."""
    ecc=400.*eh
    v=variables(ecc,phi)
    count=0
    def counted(x):
        nonlocal count
        count+=np.atleast_2d(x).shape[0]
        return g_resolved(x,ecc)
    f=m.run_form_ihlrf(counted,v)
    f['n_eval']=count
    if not f['converged'] or f['line_search_failed'] or f['rel_residual']>1.e-6:
        raise ArithmeticError('Unresolved FORM search')
    return f


def run():
    rows=json.loads(Path('data/ch04_full_verified_summary.json').read_text('utf8'))['we44_rc_column_pm']
    measured=[]
    for row in rows:
        ecc=row['ecc_mm'];v=variables(ecc,row['phi'])
        original=lambda x:m.rc_column_pm_limit_state(x,ecc_mm=ecc)
        g=lambda x:g_resolved(x,ecc)
        rr=m.run_form_ihlrf(original,v)
        print('original eh,converged,line_search_failed,beta,residual',row['eh'],rr['converged'],rr['line_search_failed'],rr['beta'],rr['rel_residual'])
        f=solve_column(row['eh'],row['phi'])
        print('FORM limit-state evaluations',row['eh'],f['n_eval'])
        if row['eh']==0.25:
            # FORM evaluations printed for the column in Worked Example 6.2.
            assert f['n_eval'] == 164
        print('52 bisections eh,converged,line_search_failed,beta,residual,stored_beta',row['eh'],f['converged'],f['line_search_failed'],f['beta'],f['rel_residual'],row['form_beta'])
        print('importance in %: recomputed, stored',[(round(100*f['alpha_sq'][nm],3),round(100*row['a2_'+nm],3))for nm in ('fc','fy')])
        dist=[vv._scipy_dist() for vv in v]
        def constraint(u):
            x=np.array([dist[j].ppf(norm.cdf(y)) for j,y in enumerate(u)])
            return float(g(x))/1000.
        res=minimize(lambda u:u@u*.5,np.zeros(6),method='SLSQP',jac=lambda u:u,constraints=[dict(type='eq',fun=constraint)],options=dict(eps=2e-5,ftol=1e-10,maxiter=150))
        print('Independent SLSQP, origin start',res.success,np.linalg.norm(res.x),constraint(res.x))
        assert res.success and abs(constraint(res.x))<1e-6 and abs(np.linalg.norm(res.x)-f['beta'])<1e-5
        print('Change versus input record',f['beta']-row['form_beta'])
        assert abs(f['beta']-np.linalg.norm(f['u_star']))<1e-10
        assert math.isclose(sum(f['alpha_sq'].values()),1)
        measured.append(dict(eh=row['eh'],form_beta=float(f['beta']),form_pf=float(f['pf']),
                a2_fc=float(f['alpha_sq']['fc']),a2_fy=float(f['alpha_sq']['fy']),
                a2_th=float(f['alpha_sq']['theta']),a2_pl=float(f['alpha_sq']['L']),
                rel_residual=float(f['rel_residual']),slsqp_beta=float(np.linalg.norm(res.x)),
                default_converged=bool(rr['converged']),default_line_search_failed=bool(rr['line_search_failed'])))
    if len(sys.argv)==3 and sys.argv[1]=='--output':
        Path(sys.argv[2]).write_text(json.dumps(measured,indent=2,allow_nan=False),encoding='utf8')
    else:
        for a,b in zip(measured,rows):
            for key in ['form_beta','form_pf','a2_fc','a2_fy','a2_th','a2_pl']:
                assert math.isclose(a[key],b[key],rel_tol=1e-5,abs_tol=1.e-8),(a['eh'],key)
    print('PASS higher-resolution comparison')
if __name__=='__main__':run()
