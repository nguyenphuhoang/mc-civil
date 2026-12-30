"""Replay WE 8.2 from repository root with PYTHONPATH pointing to src.
Use --output path to save fresh measurements. Without arguments compare to cache.
"""
from pathlib import Path
import os,sys,math,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import numpy as np,scipy,sklearn
from scipy.stats import norm
import mc_civil as m
from threadpoolctl import threadpool_limits
if not __debug__:raise ValueError('Remove -O')
seed=20260801
n=15000
v=[m.RandomVar('u1','normal',0,std=1),m.RandomVar('u2','normal',0,std=1)]
def simulate():
    x,_,u=m.sample_nataf(v,np.eye(2),n,np.random.default_rng(seed),return_u=True)
    a,b=x.T
    g=np.stack([3+.1*(a-b)**2-(a+b)/np.sqrt(2),3+.1*(a-b)**2+(a+b)/np.sqrt(2),a-b+6/np.sqrt(2),b-a+6/np.sqrt(2)])
    assert np.max(np.abs(g.min(axis=0)-m.four_branch_limit_state(x)))<1.e-11
    truth=g.min(axis=0)<=0
    branch=1+g.argmin(axis=0)
    by=lambda mask:np.bincount(branch[mask],minlength=5)[1:].tolist()
    hits=int(truth.sum())
    baseline=float(norm.isf(hits/n))
    results=dict(environment=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
       settings=dict(n_pool=n,seed=seed,variables='Two independent standard normals, internal sampling via variables, use_u_space=False',u_stop=2.,max_infill=80,n_restarts=2,blas_threads=1),
       sha256_x=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),exact_hits=hits,beta_pool=baseline,by_branch=by(truth),rows=[])
    print('Reference pool',hits,baseline,'by branch',by(truth),results['sha256_x'])
    for k in ['rbf','matern52','matern32']:
        for init in [10,14,20]:
            result=m.run_ak_mcs(m.four_branch_limit_state,variables=v,n_pool=n,n_init=init,kernel_type=k,
                 seed=seed,n_restarts=2,u_stop=2.,max_infill=80,use_u_space=False)
            idx=result['train_idx']
            assert np.array_equal(result['X_phys_train'],x[idx])
            assert np.array_equal(result['y_train'],m.four_branch_limit_state(x[idx]))
            mu,s=m.predict_gp(result['model'],x)
            score=np.abs(mu)/s
            score[idx]=np.inf
            valid=np.ones(n,dtype=bool);valid[idx]=False
            pred=mu<=0;fn=truth&~pred;fp=pred&~truth;wrong=fn|fp
            assert math.isclose(score.min(),result['min_u'],abs_tol=1e-10)
            assert result['pf_low']==np.mean(mu+2*s<=0) and result['pf_high']==np.mean(mu-2*s<=0)
            assert pred.sum()==result['n_fail_pool']
            assert result['converged']==bool(score.min()>=2 and pred.any())
            assert np.all(valid[wrong])
            assert np.all(np.isfinite(score[wrong]))
            beta=float(norm.isf(np.mean(pred)))
            assert np.isclose(beta,result['beta'])
            if k=='matern52' and init==10:
                # Freeze the trained model. The new candidates never enter fitting or acquisition.
                x_val=np.random.default_rng(20260827).normal(size=(100000,2))
                g_val=m.four_branch_limit_state(x_val)
                y_val,std_val=m.predict_gp(result['model'],x_val)
                miss=int(np.sum((y_val>0)&(g_val<=0)))
                false=int(np.sum((y_val<=0)&(g_val>0)))
                results['holdout']=dict(n=100000,seed=20260827,n_init=10,kernel=k,
                  exact_hits=int(np.sum(g_val<=0)),pred_hits=int(np.sum(y_val<=0)),fn=miss,fp=false)
                print('Independent holdout',results['holdout'])
            row=dict(kernel=k,n_init=init,n_infill=result['n_infill'],n_calls=len(idx),beta=beta,d_beta=beta-baseline,converged=result['converged'],
                  min_u=float(score.min()),pf_low=result['pf_low'],pf_high=result['pf_high'],pred_hits=int(pred.sum()),
                  fp=int(fp.sum()),fn=int(fn.sum()),fn_by_branch=by(fn),train_idx=idx.tolist(),
                  errors=[dict(index=int(i),x=x[i].tolist(),branch=int(branch[i]),true_g=float(g[:,i].min()),mu=float(mu[i]),std=float(s[i]),U=float(score[i]))for i in np.flatnonzero(wrong)])
            print(k,init,row['n_infill'],len(idx),'pred fp fn',row['pred_hits'],row['fp'],row['fn'],'by branch',by(fn),'U, delta-beta, lower and upper counts',score.min(),beta-baseline,round(n*row['pf_low']),round(n*row['pf_high']))
            results['rows'].append(row)
    return results
if __name__=='__main__':
    with threadpool_limits(limits=1): res=simulate()
    if len(sys.argv)==3 and sys.argv[1]=='--output':
        Path(sys.argv[2]).write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    else:
        saved=json.loads(Path('data/ch08_ablation_replay.json').read_text('utf-8'))
        assert res['sha256_x']==saved['sha256_x'] and res['exact_hits']==saved['exact_hits']
        assert res['holdout']==saved['holdout']
        assert len(res['rows'])==len(saved['rows'])==9
        for z,r in zip(res['rows'],saved['rows']):
            for field in ['kernel','n_init','n_calls','n_infill','fp','fn','fn_by_branch','converged','pred_hits','train_idx','pf_low','pf_high']:
                assert z[field]==r[field],(z['kernel'],z['n_init'],field)
            for field in ['min_u','beta','d_beta']:
                assert np.isclose(z[field],r[field],atol=1e-7,rtol=1e-5),field
        print('PASS 9/9 fresh WE 8.2 runs, training indices and classification errors')
