"""WE 8.6. Diagnostic GP fit, fixed holdout and full FORM verification of the grid.
Run from the companion repository root with PYTHONPATH=src.
"""
from __future__ import annotations
import csv
from pathlib import Path
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from mc_civil import fit_gp_surrogate, predict_gp
if __package__:
    from .independent_grid import foot_factory
else:
    from independent_grid import foot_factory

SEED = 20260801
TARGET = 3.80
CACHE = Path("data/foot_grid.csv")


def evaluate_grid():
    """Recompute the 121 direct FORM labels. Reject failed solves."""
    solve = foot_factory()
    xy = np.array([(i/10, j/10) for i in range(20,31) for j in range(10,21)])
    beta = []
    for b,d in xy:
        value, _, residual, starts = solve(b,d)
        if not (starts and residual < 1e-7 and np.isfinite(value)):
            raise ArithmeticError((b,d,value,residual))
        beta.append(value)
    b,d = xy.T
    cost = 28*(b+.6)**2*d + 220*(.5*b*b+.45**2*(d-.5))
    return xy, np.asarray(beta), cost


def load_grid():
    with CACHE.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    a = np.array([[float(row[k]) for k in ("B","D","beta","cost","residual","starts_ok")] for row in rows])
    if a.shape != (121,6) or not np.isfinite(a).all() or np.max(a[:,4])>=1e-7 or np.any(a[:,5]<1):
        raise ValueError("Invalid reference grid")
    return a[:,:2],a[:,2],a[:,3]


def partition(x):
    """Odd tenths in both coordinates form a 5 x 5 interior training set."""
    ij = np.rint(x*10).astype(int)
    np.testing.assert_allclose(ij/10,x,rtol=0,atol=1.e-12)
    if set(map(tuple,ij)) != {(i,j) for i in range(20,31) for j in range(10,21)}:
        raise ValueError("Unexpected grid")
    train = (ij % 2 == 1).all(axis=1)
    edge = np.any((ij==[20,10]) | (ij==[30,20]),axis=1)
    assert train.sum()==25 and edge.sum()==40 and not (train&edge).any()
    return train,edge


def score(y, predicted, mask, target=TARGET):
    """Test mean is the reference for the reported test R-squared."""
    yt = y[mask]
    err = predicted[mask] - yt
    return dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(err**2))),
                r2=float(1-np.sum(err**2)/np.sum((yt-yt.mean())**2)),
                max_abs=float(np.max(np.abs(err))),
                false_feasible=int(np.sum((predicted[mask]>=target)&(yt<target))),
                false_infeasible=int(np.sum((predicted[mask]<target)&(yt>=target))))


def run(recompute=False):
    cached = load_grid()
    x,y,cost = evaluate_grid() if recompute else cached
    for calc,ref in zip((x,y,cost),cached):
        np.testing.assert_allclose(calc,ref,rtol=1.e-7,atol=1.e-8)
    # No held-out labels enter fitting, scaling, point selection or tuning.
    train,edge = partition(x)
    with threadpool_limits(limits=1):
        model = fit_gp_surrogate(x[train], y[train], kernel_type='matern52',
                                 seed=SEED, n_restarts=2)
        fitted = model['gp']
        pred,sd = predict_gp(model,x)
    np.testing.assert_allclose(model['scaler_x'].mean_,x[train].mean(axis=0))
    np.testing.assert_allclose(model['y_mean'],y[train].mean())
    assert len(fitted.X_train_)==25 and fitted.alpha==1.e-8
    assert fitted.kernel.k2.noise_level==1.e-6
    assert fitted.kernel.k2.noise_level_bounds==(1.e-10,1.e-1)
    assert fitted.random_state==SEED and fitted.n_restarts_optimizer==2
    assert np.isfinite(pred).all() and np.isfinite(sd).all()
    # Feasibility uses the direct model for every point, independent of prediction.
    k = min(np.flatnonzero(y>=TARGET),key=lambda i: cost[i])
    assert tuple(x[k])==(2.5,1.1)
    kernel = fitted.kernel_
    report = dict(seed=SEED,training_n=int(train.sum()),target=TARGET,
                  variance=float(kernel.k1.k1.constant_value),
                  length_scales=kernel.k1.k2.length_scale.tolist(),
                  noise=float(kernel.k2.noise_level),alpha=float(fitted.alpha),
                  heldout=score(y,pred,~train),edge=score(y,pred,edge),
                  interior=score(y,pred,~(train|edge)),
                  optimum=dict(B=float(x[k,0]),D=float(x[k,1]),beta=float(y[k]),cost=float(cost[k])))
    return report, [dict(B=float(p[0]),D=float(p[1]),beta=float(y[i]),prediction=float(pred[i]),
                         sd=float(sd[i]),group='train' if train[i] else ('edge' if edge[i] else 'inside'))
                    for i,p in enumerate(x)]


if __name__=='__main__':
    report,rows=run('--recompute' in sys.argv)
    print(json.dumps(report,indent=2,allow_nan=False))
    file=Path('data/footing_gp_check.json')
    if '--write' in sys.argv:
        file.write_text(json.dumps(dict(summary=report,points=rows),indent=2,allow_nan=False)+'\n','utf8')
    else:
        ref=json.loads(file.read_text('utf8'))
        for key in ('heldout','edge','interior'):
            for name,val in report[key].items():
                np.testing.assert_allclose(val,ref['summary'][key][name],rtol=.005,atol=1.e-6)
        assert len(ref['points'])==len(rows)
        for a,b in zip(rows,ref['points']):
            assert a['group']==b['group']
            np.testing.assert_allclose([a['B'],a['D'],a['beta']],[b['B'],b['D'],b['beta']],rtol=1.e-6)
        print('PASS 25 training, 96 held out, 121 direct labels')

