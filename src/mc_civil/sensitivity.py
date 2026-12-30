"""Global sensitivity analysis (Tornado OAT, SRC/SRRC/PRCC, Sobol S_i / S_Ti via SciPy)."""
from __future__ import annotations

import inspect

from typing import Callable, Sequence

import numpy as np
from scipy import stats

from .distributions import RandomVar


def compute_src_prcc(
    x: np.ndarray,
    y: np.ndarray,
    names: Sequence[str],
) -> dict[str, object]:
    """Compute Standardized Regression Coefficients (SRC), SRRC, PRCC, and R^2."""
    X = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float).ravel()
    _, d = X.shape

    # Standardized linear regression (SRC)
    Xz = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0, ddof=1), 1e-12)
    yz = (yv - yv.mean()) / max(yv.std(ddof=1), 1e-12)
    src_coef, _, _, _ = np.linalg.lstsq(Xz, yz, rcond=None)
    y_hat = Xz @ src_coef
    r2_lin = float(1.0 - np.var(yz - y_hat) / max(np.var(yz), 1e-12))

    # Rank-transformed standardized regression (SRRC)
    Xr = np.column_stack([stats.rankdata(X[:, j]) for j in range(d)])
    yr = stats.rankdata(yv)
    Xrz = (Xr - Xr.mean(axis=0)) / np.maximum(Xr.std(axis=0, ddof=1), 1e-12)
    yrz = (yr - yr.mean()) / max(yr.std(ddof=1), 1e-12)
    srrc_coef, _, _, _ = np.linalg.lstsq(Xrz, yrz, rcond=None)
    yr_hat = Xrz @ srrc_coef
    r2_rank = float(1.0 - np.var(yrz - yr_hat) / max(np.var(yrz), 1e-12))

    # Partial Rank Correlation Coefficients (PRCC) via residual correlation
    prcc = np.empty(d, dtype=float)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        Xo = Xrz[:, others]
        bx, _, _, _ = np.linalg.lstsq(Xo, Xrz[:, j], rcond=None)
        by, _, _, _ = np.linalg.lstsq(Xo, yrz, rcond=None)
        rx = Xrz[:, j] - Xo @ bx
        ry = yrz - Xo @ by
        prcc[j] = float(np.corrcoef(rx, ry)[0, 1])

    return {
        "r2_linear": r2_lin,
        "r2_rank": r2_rank,
        "src": {nm: float(c) for nm, c in zip(names, src_coef)},
        "srrc": {nm: float(c) for nm, c in zip(names, srrc_coef)},
        "prcc": {nm: float(c) for nm, c in zip(names, prcc)},
    }


def compute_sobol_indices(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_pow2: int = 11,
    seed: int = 20260701,
    n_resamples: int = 200,
) -> dict[str, object]:
    """Compute first-order (S_i) and total-order (S_Ti) Sobol indices using scipy.stats.sobol_indices."""
    n = 2**n_pow2
    d = len(variables)

    # scipy.stats.sobol_indices expects func(x) with x shape (d, n) in uniform [0, 1]^d
    dists = [stats.uniform(loc=0.0, scale=1.0) for _ in range(d)]

    def _wrapped(u_dn: np.ndarray) -> np.ndarray:
        u_nd = np.clip(u_dn.T, 1e-10, 1.0 - 1e-10)
        x_nd = np.column_stack([rv.ppf(u_nd[:, j]) for j, rv in enumerate(variables)])
        return np.asarray(g_func(x_nd), dtype=float).ravel()

    _sobol_params = inspect.signature(stats.sobol_indices).parameters
    _rng_kw = "rng" if "rng" in _sobol_params else "random_state"
    res = stats.sobol_indices(func=_wrapped, n=n, dists=dists, **{_rng_kw: np.random.default_rng(seed)})
    boot = res.bootstrap(n_resamples=n_resamples, confidence_level=0.95)
    names = [rv.name for rv in variables]
    return {
        "n_base": n,
        "n_eval": n * (d + 2),
        "first_order": {nm: float(v) for nm, v in zip(names, res.first_order)},
        "total_order": {nm: float(v) for nm, v in zip(names, res.total_order)},
        "interaction": {nm: float(t - f) for nm, f, t in zip(names, res.first_order, res.total_order)},
        "s1_low": {nm: float(v) for nm, v in zip(names, boot.first_order.confidence_interval.low)},
        "s1_high": {nm: float(v) for nm, v in zip(names, boot.first_order.confidence_interval.high)},
        "st_low": {nm: float(v) for nm, v in zip(names, boot.total_order.confidence_interval.low)},
        "st_high": {nm: float(v) for nm, v in zip(names, boot.total_order.confidence_interval.high)},
    }


def compute_tornado(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    q_low: float = 0.05,
    q_high: float = 0.95,
) -> dict[str, object]:
    """Deterministic One-At-A-Time (OAT) Tornado chart swings between [q_low, q_high]."""
    base = np.array([rv.mean for rv in variables], dtype=float)
    y_base = float(np.asarray(g_func(base[None, :]), dtype=float)[0])
    rows = []
    for j, rv in enumerate(variables):
        xl = base.copy(); xl[j] = float(rv.ppf(q_low))
        xh = base.copy(); xh[j] = float(rv.ppf(q_high))
        yl = float(np.asarray(g_func(xl[None, :]), dtype=float)[0])
        yh = float(np.asarray(g_func(xh[None, :]), dtype=float)[0])
        rows.append({
            "name": rv.name,
            "y_low": yl, "y_high": yh,
            "swing": abs(yh - yl),
        })
    rows.sort(key=lambda r: r["swing"], reverse=True)
    return {"y_base": y_base, "rows": rows}
