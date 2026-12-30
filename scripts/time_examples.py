"""Run the two computational replays once, sequentially. No downloads."""
import sys,os,subprocess,json,time,platform,importlib.metadata as md,tempfile
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root/'src'))
    env.update({x+'_NUM_THREADS':'1'for x in ['OPENBLAS','MKL','OMP','NUMEXPR']})
    print('Python',platform.python_version(),platform.platform(),platform.machine(),flush=True)
    for name in ('numpy','scipy','scikit-learn','matplotlib','threadpoolctl'):
        print(name,md.version(name),flush=True)
    print('One thread for OpenBLAS, MKL, OMP and NumExpr. Includes child startup and I/O.',flush=True)
    with tempfile.TemporaryDirectory() as folder:
        dst=Path(folder)/'sus.json'
        for tag,args in [('Ch6',['scripts/rebuild_sus.py',str(dst)]),('Ch8',['scripts/verify_ablation.py'])]:
            t=time.perf_counter()
            subprocess.run([sys.executable,'-B',*args],env=env,cwd=root,check=True)
            print(tag,'wall seconds',time.perf_counter()-t,flush=True)
            if tag=='Ch6':
                saved=json.loads((root/'data/ch06_full_verified_summary.json').read_text('utf8'))
                runs=json.loads(dst.read_text('utf8'))
                assert len(runs)==4
                for k,p in runs.items():
                    assert len(p['replicates'])==32
                    print(k,'primary seed',p['primary'].get('seed'),'empirical COV',p['empirical_cov'])
                    if k in ('we62_rc_col','we65_rc_beam'):
                        assert round(100*p['empirical_cov'],1)=={'we62_rc_col':61.6,'we65_rc_beam':36.2}[k]
    print('PASS two timed replays')
if __name__=='__main__':main()
