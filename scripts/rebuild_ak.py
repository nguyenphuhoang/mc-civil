"""Reproduce the finite pools in Chapter 8. Run on a single BLAS thread."""
import hashlib, json, sys
from pathlib import Path
import mc_civil as m
import numpy as np
import scipy, sklearn
from scipy.stats import norm
from scipy.integrate import quad
seed=20260801
rv=m.RandomVar
beam=[rv('fc','lognormal',34.5,.145),rv('fy','lognormal',480.9,.05),rv('As','normal',1600,.02),rv('d','normal',534.6,std=10),rv('theta','lognormal',1.02,.06),rv('D','normal',126,.1),rv('L','gumbel',95,.18)]
soil=[rv('c','lognormal',15,.3),rv('phi','beta',30,.1,bounds=(15,45)),rv('gamma','normal',19,.05),rv('theta','lognormal',1,.1),rv('D','normal',2100,.1),rv('L','gumbel',1000,.2)]
C=np.eye(6)
C[0,1]=C[1,0]=-.5
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def replay(path):
    out={'versions':dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
         'quad':float(2*norm.sf(3)+quad(lambda d:4*norm.pdf(d)*norm.sf(3+.2*d*d),0,3)[0])}
    for n,g,v,c in [(25000,m.four_branch_limit_state,None,None),(100000,m.four_branch_limit_state,None,None),
                    (200000,m.rc_beam_limit_state,beam,np.eye(7)),(500000,m.shallow_foundation_bearing_limit_state,soil,C)]:
        rng=np.random.default_rng(seed)
        if v is None:
            x=u=rng.normal(size=(n,2))
            kw=dict(X_pool=x,n_init=12)
        else:
            x,_,u=m.sample_nataf(v,c,n,rng,return_u=True)
            kw=dict(variables=v,corr_x=c,n_pool=n,use_u_space=True,n_init=24)
        a=m.run_ak_mcs(g,**kw,seed=seed,n_restarts=2,kernel_type='matern52',u_stop=2.,max_infill=80)
        exact=np.count_nonzero(g(x)<=0)
        row={k:a[k] for k in ('n_init','n_infill','n_calls','pf','beta','min_u','converged','history')}
        row.update(n_pool=n,seed=seed,n_fail=a['n_fail_pool'],exact_hits=int(exact),speedup_x=n/a['n_calls'],
                   train_indices=a['train_idx'].tolist(),sha256_u=digest(u),sha256_x=digest(x),use_u_space=v is not None,
                   kernel='matern52',optimizer='fmin_l_bfgs_b',n_restarts=2,max_infill=80,u_stop=2.0,
                   sampling='internal Nataf' if v else 'external standard normal')
        assert row['converged'] and row['n_calls']==len(row['train_indices'])==row['n_init']+row['n_infill']
        print(n,exact,row['n_fail'],row['n_calls'],row['beta'],row['min_u'],out['quad'],flush=True)
        for step in row["history"]:
            if step["n_fail_pool"] == 0 and np.isposinf(step["beta"]):
                step.update(beta=None,beta_status="no predicted failures")
        out[str(n)]=row
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':
    replay(Path(sys.argv[1]))

