"""Independent, offline checks for the numerical reference values in the workbook."""
import sys, csv, json, math, inspect
from pathlib import Path
import numpy as np
from scipy import stats, integrate
if not __debug__:
    raise RuntimeError("Run the verification script without Python optimization")
ROOT=Path(__file__).resolve().parents[1]
def load(name):
    obj=json.loads((ROOT/'data'/name).read_text(encoding='utf8'))
    json.dumps(obj,allow_nan=False)
    return obj
def full(n):return load(f'ch{n:02}_full_verified_summary.json')
def main():
    for d in (ROOT/'data').glob('*.json'):load(d.name)
    n=stats.norm
    u,w=np.polynomial.hermite.hermgauss(100)
    exact=float(w @ n.sf(3+0.4*u*u)/np.sqrt(np.pi))
    raw=load('ch03_verified_summary.json')['we32_curv'][0]
    assert abs(exact-raw['pf_exact_integral'])<1e-13
    assert round(raw['ratio_exact'],2)==round(exact/n.sf(3),2)==.65
    assert np.isclose(raw['pf_sorm'],n.sf(3)/np.sqrt(2.2),rtol=1e-11,atol=0)
    assert [round(100*(v/exact-1),2)for v in (n.sf(3),raw['pf_sorm'])]==[53.61,3.57]
    print('M03 exact, SORM, MCS',exact,raw['pf_sorm'],raw['pf_mcs'])
    scale=36.3*np.sqrt(6)/np.pi
    g=stats.gumbel_r(165-np.euler_gamma*scale,scale)
    z=n.ppf(g.cdf(260))
    assert (round(g.cdf(260),5),round(z,4),round(g.pdf(260)*1e4,3),round(n.pdf(z)/g.pdf(260),1))==(.98062,2.0667,6.781,69.5)
    print('RF03',g.cdf(260),z,g.pdf(260),n.pdf(z)/g.pdf(260))
    model=full(4)['we41']
    assert [round(model[k],3) for k in ('form_beta','sorm_beta','mcs_beta')]==[3.957,3.932,3.954]
    assert round(model['mcs_pf']*1e7)==385
    print('R04 reference 385/10000000. For a full run use python code/ch04_worked_example.py')
    six=full(6)
    budgets=six['we64_scaling']
    assert len(budgets['n_is'])==len(budgets['betas'])==6
    for beta,N in zip(budgets['betas'],budgets['n_is']):
        # Integrate under the shifted density, with the likelihood ratio squared.
        E2=integrate.quad(lambda t: math.exp(-2*beta*t-beta**2)*n.pdf(t),0,12,epsabs=1e-26,epsrel=1e-11)[0]
        v=E2/n.sf(beta)**2-1
        assert isinstance(N,int) and math.sqrt(v/N)<=.15<math.sqrt(v/(N-1))
        print('IS06 beta, min N, COV(N), COV(N-1)',beta,N,math.sqrt(v/N),math.sqrt(v/(N-1)))
    cost=[1e7/six['we65_rc_beam'][k]['n_eval'] for k in ('is','ce','sus')]
    assert [round(min(cost)),round(max(cost))]==[417,725]
    print('VR06',cost)
    seven=full(7)
    for row in seven['we_7_6_sobol_convergence']:
        counts=[]
        def function(X):
            counts.append(X.shape[-1])
            a,b,c=X
            return np.sin(a)*(1+.1*c**4)+7*np.sin(b)**2
        k='rng' if 'rng' in inspect.signature(stats.sobol_indices).parameters else 'random_state'
        stats.sobol_indices(func=function,n=row['n_base'],dists=[stats.uniform(-np.pi,2*np.pi)]*3,**{k:42})
        assert sum(counts)==5*row['n_base']==row['n_evals']
        print('N07 base, evaluated',row['n_base'],sum(counts))
    ishi=seven['we72_ishigami']
    sob=ishi['sobol']
    v1=.5*(1+.1*np.pi**4/5)**2
    v2=49/8
    vi=.005*np.pi**8*(1/9-1/25)
    V=v1+v2+vi
    assert round(v2/V,3)==.442 and round(100*vi/V,2)==24.37
    assert all(round(ishi['reg']['prcc'][key],3)==-.006 for key in ('x2','x3'))
    assert [round(sum(round(v,3)for v in sob[order].values()),3) for order in ['first_order','total_order']]==[.764,1.25]
    print('I07 exact S2 and interaction',v2/V,vi/V)
    ratio=100*seven['we71_rc_beam']['sobol']['total_order']['M_L']
    assert round(ratio,1)==20.3
    print('T07',ratio)
    nb=json.loads(next((ROOT/'notebooks').glob('ch04*.ipynb')).read_text('utf8'))
    from mc_civil import RandomVar
    # Parse the literal inputs for these variables, without executing the notebook.
    import ast
    src=next(''.join(c['source'])for c in nb['cells']if 'rc_vars = [' in ''.join(c['source']))
    vals={}
    for call in ast.walk(ast.parse(src)):
        if isinstance(call,ast.Call)and isinstance(call.func,ast.Name)and call.func.id=='RandomVar' and call.args[0].value in ('A_s','theta_R'):
            rv=RandomVar(*[ast.literal_eval(a)for a in call.args],**{x.arg:ast.literal_eval(x.value) for x in call.keywords})
            vals[rv.name]=1/(rv.mean*rv.cov)
    assert round(vals['theta_R'],2)==16.34 and vals['A_s']==.03125
    print('Z08',vals)
    print('PASS independent numerical checks')
if __name__=='__main__':main()
