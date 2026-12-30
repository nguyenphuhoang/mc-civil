"""Gaussian Process (Kriging) surrogate modeling, AK-MCS active learning,
and single-objective RBDO for mc_civil 1.4.0.

Anchor sources:
- Echard, B., Gayton, N., & Lemaire, M. (2011). AK-MCS: An active learning
  reliability method combining Kriging and Monte Carlo Simulation.
  Structural Safety, 33(2), 145-154.
- Rasmussen, C. E., & Williams, C. K. I. (2006). Gaussian Processes for
  Machine Learning. MIT Press.
- Waarts, P. H. (2000). Structural Reliability Using Finite Element Analysis.
  PhD thesis, TU Delft (Four-branch series benchmark).
"""
from __future__ import annotations

import warnings
from typing import Callable, Sequence

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

from .distributions import RandomVar, sample_nataf
from .reliability import _beta_from_pf, _validate_g_batch, _validate_g_scalar


def fit_gp_surrogate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kernel_type: str = "matern52",
    seed: int = 20260801,
    n_restarts: int = 3,
) -> dict[str, object]:
    """Fit a standardized Gaussian Process (Kriging) surrogate model."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    d = X_train.shape[1]

    scaler_x = StandardScaler()
    Xs = scaler_x.fit_transform(X_train)
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std < 1e-12:
        y_std = 1.0
    ys = (y_train - y_mean) / y_std

    ls_init = np.ones(d, dtype=float)
    ls_bounds = (1e-2, 1e2)
    if kernel_type == "matern52":
        base = Matern(length_scale=ls_init, length_scale_bounds=ls_bounds, nu=2.5)
    elif kernel_type == "matern32":
        base = Matern(length_scale=ls_init, length_scale_bounds=ls_bounds, nu=1.5)
    elif kernel_type == "rbf":
        base = RBF(length_scale=ls_init, length_scale_bounds=ls_bounds)
    else:
        raise ValueError(f"Unsupported kernel_type: {kernel_type}")

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * base + WhiteKernel(
        noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1)
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,
        normalize_y=False,
        n_restarts_optimizer=n_restarts,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(Xs, ys)

    return {"gp": gp, "scaler_x": scaler_x, "y_mean": y_mean, "y_std": y_std, "kernel_type": kernel_type}


def predict_gp(model: dict[str, object], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict posterior mean and standard deviation in original response units."""
    X = np.asarray(X, dtype=float)
    Xs = model["scaler_x"].transform(X)
    mu_s, std_s = model["gp"].predict(Xs, return_std=True)
    y_mean = model["y_mean"]
    y_std = model["y_std"]
    return mu_s * y_std + y_mean, np.maximum(std_s * y_std, 1e-12)


def run_ak_mcs(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar] | None = None,
    X_pool: np.ndarray | None = None,
    corr_x: np.ndarray | None = None,
    n_init: int = 16,
    n_pool: int = 50000,
    u_stop: float = 2.0,
    max_infill: int = 60,
    kernel_type: str = "matern52",
    seed: int = 20260801,
    n_restarts: int = 2,
    use_u_space: bool = False,
    U_pool: np.ndarray | None = None,
) -> dict[str, object]:
    """Run Active-Learning Kriging + Monte Carlo Simulation (AK-MCS) using U(x).

    When ``use_u_space=True`` and ``variables`` are supplied, the initial DoE
    and GP surrogate operate in independent standard-normal ``U``-space while
    exact limit-state evaluations remain in physical ``X``-space.

    If the candidate pool contains zero predicted failures (``pf == 0``),
    ``beta`` is returned as ``+inf`` and ``converged`` is ``False`` to prevent
    spurious high-beta certification from an undersized pool.
    """
    rng = np.random.default_rng(seed)
    if X_pool is None:
        if variables is None:
            raise ValueError("Provide either X_pool or variables.")
        d = len(variables)
        C = np.eye(d) if corr_x is None else np.asarray(corr_x, dtype=float)
        X_phys, _, U_indep = sample_nataf(variables, C, n=n_pool, rng=rng, return_u=True)
        X_work = U_indep if use_u_space else X_phys
    else:
        X_phys = np.asarray(X_pool, dtype=float)
        d = X_phys.shape[1]
        if use_u_space:
            if U_pool is None:
                raise ValueError(
                    "External X_pool with use_u_space=True requires paired independent "
                    "standard-normal U_pool (StandardScaler on physical X is not U-space)."
                )
            U_arr = np.asarray(U_pool, dtype=float)
            if U_arr.shape != X_phys.shape or not np.all(np.isfinite(U_arr)):
                raise ValueError("U_pool must be finite and match X_pool shape.")
            X_work = U_arr
        else:
            X_work = X_phys

    n_total = X_work.shape[0]

    # Diverse initial DoE picked via random + farthest-point heuristic in standardized coordinates
    X_dist = StandardScaler().fit_transform(X_work)
    init_idx = [int(rng.integers(0, n_total))]
    cand_sub = rng.choice(n_total, size=min(4000, n_total), replace=False)
    Xd_sub = X_dist[cand_sub]
    dist_min = np.linalg.norm(Xd_sub - X_dist[init_idx[0]], axis=1)
    for _ in range(n_init - 1):
        nxt_pos = int(np.argmax(dist_min))
        nxt_idx = int(cand_sub[nxt_pos])
        init_idx.append(nxt_idx)
        d_new = np.linalg.norm(Xd_sub - X_dist[nxt_idx], axis=1)
        dist_min = np.minimum(dist_min, d_new)

    train_idx = list(dict.fromkeys(init_idx))
    y_train = _validate_g_batch(g_func(X_phys[train_idx]), len(train_idx))

    history = []
    model = None
    infill_added = 0
    for step in range(max_infill + 1):
        model = fit_gp_surrogate(
            X_work[train_idx],
            y_train,
            kernel_type=kernel_type,
            seed=seed + step,
            n_restarts=n_restarts if (step == 0 or step % 10 == 0) else 0,
        )
        mu, std = predict_gp(model, X_work)
        n_fail_pool = int(np.sum(mu <= 0.0))
        pf_hat = n_fail_pool / n_total
        pf_low = float(np.mean((mu + 2.0 * std) <= 0.0))
        pf_high = float(np.mean((mu - 2.0 * std) <= 0.0))
        beta_hat = _beta_from_pf(pf_hat)

        u_vals = np.abs(mu) / np.maximum(std, 1e-12)
        u_vals[train_idx] = np.inf
        min_idx = int(np.argmin(u_vals))
        min_u = float(u_vals[min_idx])

        history.append({
            "step": step,
            "n_calls": len(train_idx),
            "n_fail_pool": n_fail_pool,
            "pf": pf_hat,
            "pf_low": pf_low,
            "pf_high": pf_high,
            "beta": beta_hat,
            "min_u": min_u,
        })

        if min_u >= u_stop or step == max_infill:
            break
        train_idx.append(min_idx)
        y_new = _validate_g_scalar(g_func(X_phys[min_idx : min_idx + 1]), context='AK-MCS')
        y_train = np.append(y_train, y_new)
        infill_added += 1

    last = history[-1]
    return {
        "model": model,
        "train_idx": np.array(train_idx, dtype=int),
        "n_init": n_init,
        "n_infill": infill_added,
        "n_calls": len(train_idx),
        "n_fail_pool": last["n_fail_pool"],
        "pf": last["pf"],
        "pf_low": last["pf_low"],
        "pf_high": last["pf_high"],
        "beta": last["beta"],
        "min_u": last["min_u"],
        "u_converged": last["min_u"] >= u_stop,
        "converged": bool(last["min_u"] >= u_stop and last["n_fail_pool"] > 0),
        "use_u_space": use_u_space,
        "history": history,
        "X_work_train": X_work[train_idx],
        "X_phys_train": X_phys[train_idx],
        "y_train": y_train,
    }


def four_branch_limit_state(x: np.ndarray) -> np.ndarray:
    """Waarts (2000) 2D four-branch series system benchmark."""
    x = np.asarray(x, dtype=float)
    x1, x2 = x[:, 0], x[:, 1]
    g1 = 3.0 + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / np.sqrt(2.0)
    g2 = 3.0 + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / np.sqrt(2.0)
    g3 = (x1 - x2) + 6.0 / np.sqrt(2.0)
    g4 = (x2 - x1) + 6.0 / np.sqrt(2.0)
    return np.minimum.reduce([g1, g2, g3, g4])
