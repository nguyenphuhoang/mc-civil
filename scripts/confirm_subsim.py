"""Offline confirmation of the two Gaussian SubSim benchmarks, using the installed package."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,sys,datetime as dt,hashlib,json,csv,os
import numpy as np
import scipy
from scipy.stats import norm,t
import mc_civil as m
from mc_civil import variance_reduction as vr

def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def sample(args):
    d,n,s,p0,sigma,levels=args
    v=[m.RandomVar(str(i),'normal',0,std=1.) for i in range(d)]
    z=m.run_subset_simulation(lambda x:2.5-x.sum(axis=1)/np.sqrt(d),v,n_level=n,p0=p0,proposal_std=sigma,max_levels=levels,seed=s)
    lev=z['levels']
    counts=[h['n_fail'] for h in lev[:-1]]
    ok=(z['converged'] and all(h['n_samples']==n for h in lev)
        and all(k==int(n*p0) for k in counts)
        and all(h['p_cond']==h['n_fail']/n for h in lev)
        and np.isclose(np.prod([h['p_cond'] for h in lev]),z['pf'],rtol=1e-13,atol=0)
        and np.isfinite([z['pf'],z['cov_approx'],z['beta']]).all())
    if not ok:raise ValueError((d,n,s,z))
    return d,n,s,z['pf'],z['cov_approx'],len(lev),z['n_eval'],'/'.join(map(str,counts)),lev[-1]['n_fail']

def main():
    ar=argparse.ArgumentParser()
    ar.add_argument('out',type=Path)
    ar.add_argument('--workers',type=int,default=4)
    args=ar.parse_args()
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    protocol=Path(__file__).with_name('protocol.json')
    spec=json.loads(protocol.read_text('utf8'))
    target=float(norm.sf(2.5))
    primary=[c for c in spec['cohorts'] if c['n']==spec['primary_n']]
    meta={'protocol_sha256':digest(protocol),'script_sha256':digest(__file__),'module_sha256':digest(vr.__file__),
          'start_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'python':sys.version,'numpy':np.__version__,
          'scipy':scipy.__version__,'package':m.__version__,'target':target,'results':[]}
    print(meta,'implementation',vr.__file__,flush=True)
    seq=set()
    with (dest/'runs.csv').open('x',encoding='utf8',newline='')as f,ProcessPoolExecutor(max_workers=args.workers)as pool:
        writer=csv.writer(f)
        writer.writerow('dimension n_level seed pf cov levels n_eval nonfinal_counts terminal_failures'.split())
        for c in spec['cohorts']:
            d,n,count=c['d'],c['n'],c['count']
            seeds=range(c['start'],c['start']+count)
            if not seq.isdisjoint(seeds):raise ValueError("Non-independent seed blocks")
            seq.update(seeds)
            jobs=((d,n,s,spec['p0'],spec['proposal_std'],spec['max_levels']) for s in seeds)
            results=[]
            for row in pool.map(sample,jobs,chunksize=16):
                writer.writerow(row)
                results.append(row[3])
                if len(results)%512==0:
                    f.flush()
                    print('completed',d,n,len(results),flush=True)
            f.flush()
            if len(results)!=count:raise ValueError('Incomplete sample')
            a=np.array(results)
            gate=n==spec['primary_n']
            alpha=spec['family_alpha']/(len(primary) if gate else 1)
            h=float(t.ppf(1-alpha/2,count-1)*a.std(ddof=1)/np.sqrt(count))
            low,high=float(a.mean()-h),float(a.mean()+h)
            e=spec['relative_margin']
            verdict=bool(low>target*(1-e) and high<target*(1+e)) if gate else None
            entry=dict(**c,mean=float(a.mean()),ci=1-alpha,lo=low,hi=high,relative=float(a.mean()/target-1),
                       ref_in_ci=low<=target<=high,gate=gate,passed=verdict)
            print(entry,flush=True)
            meta['results'].append(entry)
    meta.update(passed=len(primary)==2 and all(h['passed'] for h in meta['results'] if h['gate']),
                end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),runs_sha256=digest(dest/'runs.csv'))
    (dest/'summary.json').write_text(json.dumps(meta,allow_nan=False,indent=2)+'\n','utf8')
    if not meta['passed']:sys.exit(1)
if __name__=='__main__':main()
