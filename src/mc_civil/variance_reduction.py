"""Variance reduction and rare-event simulation methods (LHS, Sobol QMC, IS, CE-IS, Subset Simulation)."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats
from scipy.stats import qmc

from .distributions import RandomVar, nataf_correlation_matrix
from .reliability import _beta_from_pf, _validate_g_batch


def _map_u_to_x(
    u: np.ndarray,
    variables: Sequence[RandomVar],
    corr_x: np.ndarray | None = None,
) -> np.ndarray:
    """Map standard-normal U-space samples (n, d) to physical X-space (n, d) via Nataf."""
    if corr_x is not None:
        r0 = nataf_correlation_matrix(variables, corr_x)
        chol = np.linalg.cholesky(r0)
        z = u @ chol.T
    else:
        z = u
    cdf = np.clip(stats.norm.cdf(z), 1e-12, 1.0 - 1e-12)
    return np.column_stack([rv.ppf(cdf[:, j]) for j, rv in enumerate(variables)])


def _au_beck_gamma(ind_matrix: np.ndarray, p_cond: float) -> float:
    """Au & Beck (2001) chain-correlation factor gamma_i for indicator matrix (n_chains, chain_len)."""
    n_c, m_len = ind_matrix.shape
    if m_len <= 1 or p_cond <= 0.0 or p_cond >= 1.0:
        return 0.0
    var_0 = p_cond * (1.0 - p_cond)
    gamma = 0.0
    for lag in range(1, m_len):
        prod_mean = float(np.mean(ind_matrix[:, :-lag] * ind_matrix[:, lag:]))
        r_lag = (prod_mean - p_cond * p_cond) / var_0
        gamma += 2.0 * (1.0 - lag / m_len) * r_lag
    return max(0.0, gamma)


def sample_lhs(
    variables: Sequence[RandomVar],
    n: int,
    seed: int = 20260601,
    corr_x: np.ndarray | None = None,
    scramble: bool = True,
) -> np.ndarray:
    """Generate stratified Latin Hypercube Samples mapped to physical X-space."""
    d = len(variables)
    sampler = qmc.LatinHypercube(d=d, scramble=scramble, seed=seed)
    u01 = np.clip(sampler.random(n=n), 1e-12, 1.0 - 1e-12)
    u = stats.norm.ppf(u01)
    return _map_u_to_x(u, variables, corr_x=corr_x)


def sample_sobol_qmc(
    variables: Sequence[RandomVar],
    m_pow2: int,
    seed: int = 20260602,
    corr_x: np.ndarray | None = None,
) -> np.ndarray:
    """Generate randomized low-discrepancy Sobol sequence of size ``2**m_pow2``."""
    d = len(variables)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    u01 = np.clip(sampler.random_base2(m=m_pow2), 1e-12, 1.0 - 1e-12)
    u = stats.norm.ppf(u01)
    return _map_u_to_x(u, variables, corr_x=corr_x)


def run_importance_sampling_mpp(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    u_star: np.ndarray,
    n_samples: int = 25_000,
    seed: int = 20260610,
    corr_x: np.ndarray | None = None,
    sigma_prop: float = 1.0,
) -> dict[str, object]:
    """Unbiased Gaussian Importance Sampling centered at MPP ``u_star`` in U-space."""
    rng = np.random.default_rng(seed)
    u_s = np.asarray(u_star, dtype=float)
    d = len(variables)
    z = rng.standard_normal((n_samples, d))
    u = u_s + sigma_prop * z
    x = _map_u_to_x(u, variables, corr_x=corr_x)
    g_val = _validate_g_batch(g_func(x), n_samples)
    fail = (g_val <= 0.0).astype(float)

    log_phi = -0.5 * np.sum(u**2, axis=1)
    log_q = -d * math.log(sigma_prop) - 0.5 * np.sum(z**2, axis=1)
    w = np.exp(log_phi - log_q)

    fw = fail * w
    pf_hat = float(np.mean(fw))
    se_pf = float(np.std(fw, ddof=1) / math.sqrt(n_samples))
    cov_pf = float(se_pf / pf_hat) if pf_hat > 0 else float("inf")
    beta_hat = _beta_from_pf(pf_hat)
    w_fail = w[fail > 0.5]
    ess = float((np.sum(w_fail) ** 2) / np.sum(w_fail**2)) if w_fail.size > 0 else 0.0
    return {
        "pf": pf_hat,
        "beta": beta_hat,
        "se_pf": se_pf,
        "cov": cov_pf,
        "n_eval": int(n_samples),
        "n_fail": int(np.sum(fail)),
        "ess": ess,
    }


def run_subset_simulation(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_level: int = 2_000,
    p0: float = 0.10,
    seed: int = 20260620,
    corr_x: np.ndarray | None = None,
    max_levels: int = 12,
    proposal_std: float = 1.0,
) -> dict[str, object]:
    """Au & Beck (2001) Subset Simulation in U-space via Modified Metropolis Algorithm (MMA).

    Includes Au & Beck chain-correlation factor ``(1 + gamma_i)`` in ``cov_approx``
    and returns ``converged=False`` with ``pf=nan`` if ``max_levels`` is exhausted
    before the failure threshold ``g <= 0`` is reached.
    """
    if not (0.0 < float(p0) < 1.0):
        raise ValueError(f"Conditional probability p0 must satisfy 0 < p0 < 1, got {p0}.")
    rng = np.random.default_rng(seed)
    rng_tie = np.random.default_rng(int(seed) + 1_000_003)
    d = len(variables)
    n_seeds = max(int(round(n_level * p0)), 1)
    chain_len = n_level // n_seeds
    n_actual = n_seeds * chain_len

    u_curr = rng.standard_normal((n_actual, d))
    x_curr = _map_u_to_x(u_curr, variables, corr_x=corr_x)
    g_curr = _validate_g_batch(g_func(x_curr), n_actual)
    xi_curr = rng_tie.random(n_actual)
    n_eval = n_actual

    levels_info = []
    pf_prod = 1.0
    cov2_sum = 0.0
    total_acc = 0
    total_prop = 0
    reached_failure = False

    for lvl in range(max_levels):
        order = np.lexsort((xi_curr, g_curr))
        thresh = float(g_curr[order[n_seeds - 1]])
        xi_thresh = float(xi_curr[order[n_seeds - 1]])
        if thresh <= 0.0:
            reached_failure = True
            n_f = int(np.sum(g_curr <= 0.0))
            p_last = n_f / n_actual
            pf_prod *= p_last
            if n_f > 0 and p_last < 1.0:
                if lvl == 0:
                    gamma_i = 0.0
                else:
                    # Reshape g_curr (stored step-major: step * n_seeds + seed_idx) into (n_seeds, chain_len)
                    ind_mat = (g_curr <= 0.0).reshape(chain_len, n_seeds).T.astype(float)
                    gamma_i = _au_beck_gamma(ind_mat, p_last)
                cov2_sum += ((1.0 - p_last) / (p_last * n_actual)) * (1.0 + gamma_i)
            levels_info.append({"level": lvl, "threshold": 0.0, "p_cond": float(p_last), "n_fail": n_f, "gamma": float(gamma_i if (n_f > 0 and p_last < 1.0) else 0.0)})
            levels_info[-1].update(accepted=0, proposed=0, n_samples=n_actual,
                                   n_chains=n_seeds if lvl else 0,
                                   chain_len=chain_len if lvl else 0)
            break

        # Single ranked-array selection: guarantees identical seed set and exact n_seeds count
        in_lvl = np.zeros(n_actual, dtype=bool)
        in_lvl[order[:n_seeds]] = True
        n_below = int(np.sum(in_lvl))
        if n_below != n_seeds:
            raise RuntimeError(f"Subset Simulation level {lvl} selected {n_below} seeds != {n_seeds}.")
        p_lvl = n_below / n_actual
        pf_prod *= p_lvl
        if lvl == 0:
            gamma_i = 0.0
        else:
            ind_mat = in_lvl.reshape(chain_len, n_seeds).T.astype(float)
            gamma_i = _au_beck_gamma(ind_mat, p_lvl)
        if 0.0 < p_lvl < 1.0:
            cov2_sum += ((1.0 - p_lvl) / (p_lvl * n_actual)) * (1.0 + gamma_i)
        levels_info.append({
            "level": lvl,
            "threshold": thresh,
            "p_cond": float(p_lvl),
            "n_fail": n_below,
            "gamma": float(gamma_i),
            "n_chains": int(n_seeds),
            "chain_len": int(chain_len),
        })

        u_seeds = u_curr[order[:n_seeds]].copy()
        g_seeds = g_curr[order[:n_seeds]].copy()
        xi_seeds = xi_curr[order[:n_seeds]].copy()

        u_next = np.empty((n_actual, d), dtype=float)
        g_next = np.empty(n_actual, dtype=float)
        xi_next = np.empty(n_actual, dtype=float)
        u_next[:n_seeds] = u_seeds
        g_next[:n_seeds] = g_seeds
        xi_next[:n_seeds] = xi_seeds

        state_u = u_seeds.copy()
        state_g = g_seeds.copy()
        state_xi = xi_seeds.copy()
        accepted_before = total_acc
        for step in range(1, chain_len):
            cand_u = state_u + rng.normal(0.0, proposal_std, size=(n_seeds, d))
            log_r = -0.5 * (cand_u**2 - state_u**2)
            accept_1d = np.log(np.clip(rng.random((n_seeds, d)), 1e-15, 1.0)) <= log_r
            prop_u = np.where(accept_1d, cand_u, state_u)
            prop_xi = rng_tie.random(n_seeds)

            prop_x = _map_u_to_x(prop_u, variables, corr_x=corr_x)
            prop_g = _validate_g_batch(g_func(prop_x), n_seeds)
            n_eval += n_seeds

            in_region = (prop_g < thresh) | ((prop_g == thresh) & (prop_xi <= xi_thresh))
            state_u[in_region] = prop_u[in_region]
            state_g[in_region] = prop_g[in_region]
            # Exact conditional Gibbs refresh of auxiliary xi given retained state_g and cutoff (thresh, xi_thresh)
            # Eliminates duplicate (g, xi) pairs created by rejected proposals (guarantees exact n_seeds cut mass)
            at_cut = state_g == thresh
            fresh_xi = rng_tie.random(n_seeds)
            state_xi = np.where(at_cut, fresh_xi * xi_thresh, fresh_xi)
            total_acc += int(np.sum(in_region))
            total_prop += n_seeds

            sl = slice(step * n_seeds, (step + 1) * n_seeds)
            u_next[sl] = state_u
            g_next[sl] = state_g
            xi_next[sl] = state_xi

        levels_info[-1].update(accepted=total_acc-accepted_before,
                               proposed=(chain_len-1)*n_seeds, n_samples=n_actual)
        u_curr = u_next
        g_curr = g_next
        xi_curr = xi_next

    if not reached_failure:
        pf_out = float("nan")
        beta_hat = float("nan")
        cov_out = float("nan")
    else:
        pf_out = float(pf_prod)
        beta_hat = _beta_from_pf(pf_out)
        cov_out = float(math.sqrt(cov2_sum))

    acc_rate = float(total_acc / total_prop) if total_prop > 0 else 1.0
    return {
        "converged": reached_failure,
        "pf": pf_out,
        "beta": beta_hat,
        "cov_approx": cov_out,
        "n_eval": int(n_eval),
        "n_levels": len(levels_info),
        "levels": levels_info,
        "accept_rate": acc_rate,
        "n_accept": int(total_acc),
        "n_proposals": int(total_prop),
        "n_chains": int(n_seeds),
        "chain_len": int(chain_len),
        "n_level_actual": int(n_actual),
        "seed": int(seed),
    }


def run_cross_entropy_is(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_iter_samples: int = 4_000,
    n_final: int = 20_000,
    rho_quantile: float = 0.10,
    seed: int = 20260630,
    corr_x: np.ndarray | None = None,
    max_iters: int = 8,
) -> dict[str, object]:
    """Adaptive Cross-Entropy Importance Sampling with a fitted Gaussian proposal N(mu, diag(sig^2))."""
    if n_iter_samples < 20:
        raise ValueError(f"n_iter_samples must be >= 20 (got {n_iter_samples}).")
    if not (0.0 < rho_quantile < 1.0):
        raise ValueError(f"rho_quantile must lie in (0, 1) (got {rho_quantile}).")
    if n_final < 1:
        raise ValueError(f"n_final must be >= 1 (got {n_final}).")
    rng = np.random.default_rng(seed)
    d = len(variables)
    mu = np.zeros(d, dtype=float)
    sig = np.ones(d, dtype=float)
    n_eval = 0

    for _ in range(max_iters):
        z = rng.standard_normal((n_iter_samples, d))
        u = mu + sig * z
        x = _map_u_to_x(u, variables, corr_x=corr_x)
        g_val = _validate_g_batch(g_func(x), n_iter_samples)
        n_eval += n_iter_samples

        idx_sort = np.argsort(g_val)
        n_elite = max(int(round(rho_quantile * n_iter_samples)), 20)
        g_thresh = float(g_val[idx_sort[n_elite - 1]])
        if g_thresh <= 0.0:
            break
        elite_mask = g_val <= g_thresh
        u_e = u[elite_mask]
        z_e = z[elite_mask]
        log_phi = -0.5 * np.sum(u_e**2, axis=1)
        log_q = -np.sum(np.log(sig)) - 0.5 * np.sum(z_e**2, axis=1)
        lw = log_phi - log_q
        lw -= np.max(lw)
        w_e = np.exp(lw)
        w_norm = w_e / np.sum(w_e)

        mu = np.sum(w_norm[:, None] * u_e, axis=0)
        var = np.sum(w_norm[:, None] * (u_e - mu) ** 2, axis=0)
        sig = np.sqrt(np.maximum(var, 0.25**2))

    z = rng.standard_normal((n_final, d))
    u = mu + sig * z
    x = _map_u_to_x(u, variables, corr_x=corr_x)
    g_val = _validate_g_batch(g_func(x), n_final)
    n_eval += n_final
    fail = (g_val <= 0.0).astype(float)
    log_phi = -0.5 * np.sum(u**2, axis=1)
    log_q = -np.sum(np.log(sig)) - 0.5 * np.sum(z**2, axis=1)
    w = np.exp(log_phi - log_q)
    fw = fail * w
    pf_hat = float(np.mean(fw))
    se_pf = float(np.std(fw, ddof=1) / math.sqrt(n_final))
    cov_pf = float(se_pf / pf_hat) if pf_hat > 0 else float("inf")
    beta_hat = _beta_from_pf(pf_hat)
    return {
        "pf": pf_hat,
        "beta": beta_hat,
        "cov": cov_pf,
        "n_eval": int(n_eval),
        "mu_final": mu.tolist(),
        "sig_final": sig.tolist(),
    }
