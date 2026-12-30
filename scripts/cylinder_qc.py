"""Worked Example 2.2. Run at source root. --write updates the figure and bootstrap cache."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from mc_civil import RandomVar, fit_candidate_distributions

DATA = Path('data/ch02_concrete_cylinders.csv')
SUMMARY = Path('data/ch02_verified_summary.json')
SEED_SAMPLE = 20260202
SEED_BOOT = 20260222
B = 2000


def sample_and_check():
    raw = np.loadtxt(DATA, delimiter=',', skiprows=1)
    np.testing.assert_array_equal(raw[:, 0], np.arange(1, 61))
    x = raw[:, 1]
    rv = RandomVar('f_c', 'lognormal', mean=36.5, cov=.14)
    simulated = rv.sample(60, np.random.default_rng(SEED_SAMPLE))
    np.testing.assert_array_equal(np.round(simulated, 2), x)
    return x


def bootstrap(x):
    """Resample the 60 independent observations. No batches or companion specimens exist."""
    y = np.random.default_rng(SEED_BOOT).choice(x, size=(B, len(x)), replace=True)
    mu = y.mean(axis=1)
    cv = y.std(axis=1, ddof=1) / mu
    limits = np.quantile([mu, cv], [.025, .975], axis=1, method='linear').T
    return dict(mu_ci=limits[0].tolist(), cov_ci=limits[1].tolist(),
                seed=SEED_BOOT, resamples=B, ddof=1, method='percentile, linear quantile',
                unit='individual synthetic cylinder')


def plot(x):
    from plot_checks import panels, save, navy, rust
    normal = stats.norm(*stats.norm.fit(x))
    lognormal = stats.lognorm(*stats.lognorm.fit(x, floc=0))
    fig, left, right = panels(left=.113, right=.975, top=.735, bottom=.21,
                              height=2.58, wspace=.40)
    xx = np.linspace(20, 52, 450)
    height, _, _ = left.hist(x, bins=np.arange(21, 54, 3), density=True,
                             color='#DBE5ED', edgecolor='#738DA3', linewidth=.8)
    assert np.isclose(3*height.sum(), 1.)
    p, = left.plot(xx, normal.pdf(xx), '--', color=rust, label='Normal')
    q, = left.plot(xx, lognormal.pdf(xx), color=navy, label='Lognormal')
    left.set(xlabel='Cylinder strength (MPa)', ylabel='Density (1/MPa)',
             xlim=(20,52), ylim=(0,max(.09, 1.08*height.max())), title='(a) Individual cylinders')
    left.set_xticks([20,30,40,50])
    prob = (np.arange(x.size)+.5)/x.size
    theoretical = lognormal.ppf(prob)
    span = [20,54]
    line, = right.plot(span,span,'--',color='#68717B',label='Equality',lw=1.2)
    pts, = right.plot(theoretical,np.sort(x),'o',ms=3.1,color=navy,label='Sorted data')
    right.set(xlabel='Fitted quantile (MPa)', ylabel='Observed (MPa)',
              xlim=span,ylim=span,title='(b) Lognormal Q-Q')
    right.set_xticks([20,30,40,50])
    assert min(x.min(),theoretical.min()) >= span[0] and max(x.max(),theoretical.max()) <= span[1]
    for ax, handles in [(left,[p,q]),(right,[pts,line])]:
        ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.16),
                  frameon=False,ncol=2,handlelength=1.6,handletextpad=.38,
                  borderaxespad=0,columnspacing=.75,fontsize=7.9)
    save(fig,'02_gof_qq')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    x = sample_and_check()
    summary = json.loads(SUMMARY.read_text('utf8'))
    assert len(x) == summary['we22_concrete_n']
    np.testing.assert_allclose([x.mean(),x.std(ddof=1)],
                               [summary['we22_concrete_mean'],summary['we22_concrete_std']])
    print('n, mean, sample s, sample COV',len(x),x.mean(),x.std(ddof=1),x.std(ddof=1)/x.mean())
    models = fit_candidate_distributions(x)
    for fit, stored in zip(models, summary['we22_fits'], strict=True):
        assert fit['model'] == stored['model']
        print(fit['model'],fit['aic'],fit['ks_stat'],fit['ad_stat'])
        for key in ('aic','bic','ad_stat','ks_stat','loglik'):
            np.testing.assert_allclose(fit[key],stored[key],rtol=1.e-5,atol=1.e-6)
    print('Delta AIC',models[1]['aic']-models[0]['aic'])
    result = bootstrap(x)
    print('Independent bootstrap',result)
    if args.write:
        plot(x)
        summary['we22_boot'] = result
        SUMMARY.write_bytes((json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    else:
        ref = summary['we22_boot']
        for key in result:
            if key.endswith('_ci'):
                np.testing.assert_allclose(result[key],ref[key],atol=1e-12,rtol=0)
            else:
                assert result[key]==ref[key]
    print('PASS individual strengths, 4 fits and bootstrap')


if __name__ == '__main__':
    main()
