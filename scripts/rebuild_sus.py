"""Chapter 6 replay with explicit replacement runs. Run from the repository root."""
from rebuild_ak import m, rv, beam, soil, C, np, json, Path
import sys
area=8*np.pi*11**2
nominal=float(m.rc_column_pm_capacity(35.,420.,area,100.)[0])
gravity=nominal*.65/2.8
col=[rv('fc','lognormal',40.25,.145),beam[1],rv('As','normal',area,.02),
     rv('theta','lognormal',1.02,.08),rv('D','normal',1.05*gravity,.1),rv('L','gumbel',gravity,.18)]
bi=[rv('u1','normal',0,std=1),rv('u2','normal',0,std=1)]
cases=[('we62_rc_col',lambda x:m.rc_column_pm_limit_state(x,ecc_mm=100.),col,None,3000,20260612),
       ('we63_bimodal',lambda x:3.5-np.abs(x[:,0]),bi,None,4000,20260632),
       ('we65_rc_beam',m.rc_beam_limit_state,beam,None,3000,20260653),
       ('we66_footing',m.shallow_foundation_bearing_limit_state,soil,C,3000,20260663)]
def run(dest):
    out={}
    for key,g,variables,c,n,seed in cases:
        rows=[]
        for s in [seed,*range(73001,73033)]:
            res=m.run_subset_simulation(g,variables,n_level=n,corr_x=c,seed=s)
            assert res['converged']
            levels=res['levels']
            pf=np.prod([q['p_cond'] for q in levels])
            v=sum((1-q['p_cond'])*(1+q['gamma'])/(n*q['p_cond']) for q in levels)
            assert abs(pf-res['pf'])<1e-14 and abs(v-res['cov_approx']**2)<1e-12
            assert all(q['n_fail']==n//10 for q in levels[:-1])
            assert sum(q['accepted'] for q in levels)==res['n_accept']
            rows.append(res)
        pf=np.array([a['pf'] for a in rows[1:]])
        summary=dict(n_level=n,p0=.1,proposal_std=1.,primary=rows[0],replicates=rows[1:],
                     empirical_cov=float(pf.std(ddof=1)/pf.mean()),mean_pf=float(pf.mean()),
                     mean_chain_cov=float(np.mean([a['cov_approx'] for a in rows[1:]])))
        out[key]=summary
        print(key,rows[0]['pf'],rows[0]['beta'],rows[0]['cov_approx'],summary['empirical_cov'],summary['mean_chain_cov'],flush=True)
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8')
if __name__=='__main__':run(Path(sys.argv[1]))

