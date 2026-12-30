"""Audit the full CSV, protocol and statistical decisions of confirm_subsim.py."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from scipy.stats import t
import mc_civil.variance_reduction as vr


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(out):
    here=Path(__file__).resolve().parent
    meta=json.loads((out/'summary.json').read_text('utf8'))
    spec=json.loads((here/'protocol.json').read_text('utf8'))
    for key,path in [('module',vr.__file__),('protocol',here/'protocol.json'),
                     ('script',here/'confirm_subsim.py'),('runs',out/'runs.csv')]:
        require(sha(path)==meta[key+'_sha256'],key+' hash mismatch')
    ref=math.erfc(2.5/math.sqrt(2.))/2
    require(abs(ref-meta['target'])<1e-15,'analytic reference')
    require((spec['primary_n'],spec['family_alpha'],spec['relative_margin'])==(16000,.05,.01),'protocol margins')
    blocks=[(1,16000,461000,4096),(3,16000,471000,4096),(1,1000,481000,1024),
            (3,1000,491000,1024),(1,4000,501000,1024),(3,4000,511000,1024)]
    require(len(meta['results'])==len(spec['cohorts'])==len(blocks),'missing or extra cohort')
    print('Implementation',sha(vr.__file__))
    print('Reference',ref,'acceptance interval',ref*.99,ref*1.01)
    with (out/'runs.csv').open(encoding='utf8',newline='') as stream:
        rows=csv.DictReader(stream)
        for (d,n,first,count),block,reported in zip(blocks,spec['cohorts'],meta['results']):
            require(block==dict(d=d,n=n,start=first,count=count) and all(reported[k]==v for k,v in block.items()),'cohort')
            values=[]
            for seed in range(first,first+count):
                q=next(rows)
                require((int(q['dimension']),int(q['n_level']),int(q['seed']))==(d,n,seed),'seed order')
                levels=int(q['levels'])
                hits=int(q['terminal_failures'])
                require(1<=levels<=12 and n//10<=hits<=n,'final count')
                require(q['nonfinal_counts']=='/'.join([str(n//10)]*(levels-1)),'intermediate mass')
                require(int(q['n_eval'])==n+(levels-1)*(n-n//10),'work')
                pf=float(q['pf'])
                require(math.isfinite(float(q['cov'])) and float(q['cov'])>=0,'COV')
                require(math.isclose(pf,hits/(n*10**(levels-1)),rel_tol=1.e-12),'probability')
                values.append(pf)
            primary=n==16000
            confidence=.975 if primary else .95
            mean=statistics.fmean(values)
            half=t.isf((1-confidence)/2,count-1)*statistics.stdev(values)/math.sqrt(count)
            lo,hi=mean-half,mean+half
            for item,expect in [('mean',mean),('lo',lo),('hi',hi),('ci',confidence),('relative',mean/ref-1)]:
                require(abs(reported[item]-expect)<1.e-12,'bad statistic '+item)
            require(reported['gate']==primary and reported['ref_in_ci']==bool(lo<=ref<=hi),'reported status')
            if primary:
                require(lo>ref*.99 and hi<ref*1.01 and reported['passed'] is True,'failed primary interval')
            else:
                require(reported['passed'] is None,'secondary cohort used for acceptance')
            print(d,n,count,mean,lo,hi,'PASS' if primary else 'descriptive')
        require(next(rows,None) is None,'extra rows')
    require(meta['passed'] is True,'final status')
    print('PASS: all 12288 rows and six intervals verified')


if __name__=='__main__':
    verify(Path(sys.argv[1]))

