import numpy as np, mc_civil as m
from pathlib import Path
import sys,json
R=m.RandomVar
a=[R('c','lognormal',15,.3),R('phi','beta',30,.1,bounds=(15,45)),R('gamma','normal',19,.05),R('theta','lognormal',1,.1),R('D','normal',2100,.1),R('L','gumbel',1000,.2),R('Es','lognormal',55,.30),R('theta_s','lognormal',1,.15)]
C=np.eye(8)
C[0,1]=C[1,0]=-.50
C[1,6]=C[6,1]=.40
wv=[R('phi','beta',32,.1,bounds=(20,45)),a[2],R('delta','beta',26,.12,bounds=(15,38)),R('q','gumbel',15,.25),R('theta','lognormal',1,.10)]
W=np.eye(5)
W[0,2]=W[2,0]=.5
def footing(x):
    return m.shallow_foundation_bearing_limit_state(x[:,:6]),m.shallow_foundation_settlement_limit_state(x[:,[6,7,4,5]])
def wall(x):return m.retaining_wall_limit_states(x,h_m=5.)
out={}
def save():
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')
for name,func,inputs,corr,seed in [('T5.4',footing,a,C,20260520),('T5.7',wall,wv,W,20260550)]:
    counts=np.zeros(4,dtype=int)
    def union(x):
        p,q=func(x)
        fails=(p<=0)|(q<=0)
        counts[:]+=np.count_nonzero([p<=0,q<=0,(p<=0)&(q<=0),fails],axis=1)
        return np.where(fails,-1.,1.)
    r=m.run_chunked_mcs(union,inputs,2_000_000,corr_x=corr,seed=seed)
    print(name,'seed',seed,'mode1,mode2,both,union',counts,r,flush=True)
    out[name]=dict(seed=seed,counts=counts,**r)
    save()
out['sweep']=[]
starts=np.array([[0,0,0,0,0],[-2,1,-1,1,2],[-2,-1,0,4,3],[-3,-1,0,5,5]],float)
out['starts']=starts
for h in [4.,4.5,5.,5.5,6.]:
    row={'h_m':h}
    for j,k in enumerate(('slide','ovt')):
        g=lambda x:m.retaining_wall_limit_states(x,h_m=h)[j]
        chk=m.run_form_ihlrf(g,wv,W)
        s=m.run_form_slsqp(g,wv,W,starts=starts,tol=1e-10,max_iter=400)
        assert s['converged'] and s['rel_residual']<1e-6
        alpha=np.array(list(s['alpha'].values()))
        stationarity=np.linalg.norm(s['u_star']-alpha*s['beta'])
        print(h,k,s['beta'],s['rel_residual'],stationarity,flush=True)
        row[k]=dict(s,stationarity=stationarity,ihlrf_converged=chk['converged'])
    out['sweep'].append(row)
    save()

