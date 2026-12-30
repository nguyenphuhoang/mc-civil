"""Structural reliability engines: damped iHL-RF FORM (with Nataf), SORM, Chunked MCS, and LHS."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import optimize, stats

from .distributions import RandomVar, nataf_correlation_matrix, sample_gaussian_copula


def _validate_g_batch(g_raw: object, n_expected: int) -> np.ndarray:
    """Validate batch limit-state output shape and reject NaN/Inf entries."""
    g = np.asarray(g_raw, dtype=float)
    if g.ndim != 1 or g.shape[0] != n_expected:
        raise ValueError(
            f"Limit-state function must return a 1D array of length {n_expected}; "
            f"got shape {g.shape}."
        )
    if not np.all(np.isfinite(g)):
        raise ValueError("Limit-state function returned non-finite (NaN or Inf) values.")
    return g


def _validate_g_scalar(g_raw: object, context: str = "FORM") -> float:
    """Validate single-point limit-state output is exactly one finite scalar."""
    arr = np.asarray(g_raw, dtype=float)
    if arr.size != 1:
        raise ValueError(
            f"Limit-state function must return a single scalar in {context}; "
            f"got shape {arr.shape} with {arr.size} elements."
        )
    val = float(arr.reshape(()))
    if not np.isfinite(val):
        raise ValueError(f"Limit-state function returned non-finite value ({val}) during {context}.")
    return val


def _beta_from_pf(pf: float) -> float:
    """Exact signed reliability index beta = -Phi^{-1}(pf) including 0 and 1 endpoints."""
    if pf <= 0.0:
        return float("inf")
    if pf >= 1.0:
        return float("-inf")
    return float(-stats.norm.ppf(pf))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for binomial failure probability.

    Remains well-behaved for rare events including ``k = 0`` failures, where
    the Wald normal approximation collapses to ``[0, 0]``.
    """
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    z = float(stats.norm.ppf(1.0 - 0.5 * alpha))
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def run_form_ihlrf(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    corr_x: np.ndarray | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    fd_step: float = 1e-5,
    return_history: bool = False,
) -> dict[str, object]:
    """Improved Hasofer-Lind Rackwitz-Fiessler (damped iHL-RF) FORM solver.

    Supports both independent and Nataf-correlated random variables (via
    Cholesky factor ``L`` of the equivalent Nataf matrix ``R_0``). Uses
    step-halving merit damping on ``0.5 * ||u||^2 + c * |g(u)|``.

    Sign conventions:
    - ``beta > 0`` when the origin ``u = 0`` is in the safe domain ``G(0) >= 0``;
      ``beta < 0`` when ``G(0) < 0``.
    - ``alpha = -grad G(u*) / ||grad G(u*)||`` always points into the failure
      domain (``G < 0``), satisfying ``u* = beta * alpha`` for both signs.
    """
    k = len(variables)
    u = np.zeros(k, dtype=float)
    chol = None
    if corr_x is not None:
        corr_u = nataf_correlation_matrix(variables, corr_x)
        chol = np.linalg.cholesky(corr_u)

    def u_to_physical(u_vec: np.ndarray) -> np.ndarray:
        y_vec = chol @ u_vec if chol is not None else u_vec
        return np.array([rv.u_to_x(y_vec[i]) for i, rv in enumerate(variables)], dtype=float)

    def eval_g(u_vec: np.ndarray) -> float:
        return _validate_g_scalar(g_func(u_to_physical(u_vec)), context="FORM")

    def eval_grad(u_vec: np.ndarray) -> np.ndarray:
        gr = np.zeros(k, dtype=float)
        for i in range(k):
            du = np.zeros(k, dtype=float)
            du[i] = fd_step
            gr[i] = (eval_g(u_vec + du) - eval_g(u_vec - du)) / (2.0 * fd_step)
        return gr

    g_origin = eval_g(np.zeros(k, dtype=float))
    g_scale = max(1.0, abs(g_origin))
    converged = False
    line_search_failed = False
    iters = 0
    history: list[dict[str, float]] = []

    for iters in range(1, max_iter + 1):
        g_val = eval_g(u)
        grad = eval_grad(u)
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-14:
            raise RuntimeError("Zero limit-state gradient encountered in iHL-RF.")

        u_hlrf = (float(np.dot(grad, u)) - g_val) / (gnorm**2) * grad
        d_vec = u_hlrf - u

        # Merit function damping (step halving) — never accept a rejected full step
        c_pen = max(2.0 * float(np.linalg.norm(u)) / gnorm, 10.0 / g_scale)
        m_curr = 0.5 * float(np.dot(u, u)) + c_pen * abs(g_val)
        step = 1.0
        accepted = False
        u_next = u
        for _ in range(16):
            u_try = u + step * d_vec
            m_try = 0.5 * float(np.dot(u_try, u_try)) + c_pen * abs(eval_g(u_try))
            if m_try <= m_curr + 1e-12:
                u_next = u_try
                accepted = True
                break
            step *= 0.5

        if not accepted:
            line_search_failed = True
            history.append({"iter": iters, "beta": float(np.linalg.norm(u)), "abs_g": abs(g_val), "step": 0.0})
            break

        rel_u = float(np.linalg.norm(u_next - u)) / max(1.0, float(np.linalg.norm(u_next)))
        g_next = eval_g(u_next)
        rel_g = abs(g_next) / g_scale
        u = u_next
        history.append({"iter": iters, "beta": float(np.linalg.norm(u)), "abs_g": abs(g_next), "step": step})
        if rel_u < tol and rel_g < tol:
            converged = True
            break

    if g_origin == 0.0:
        beta = 0.0
    else:
        sign_beta = 1.0 if g_origin > 0.0 else -1.0
        beta = sign_beta * float(np.linalg.norm(u))
    pf = float(stats.norm.cdf(-beta))

    # Unit normal pointing into failure region: alpha = -grad G(u*) / ||grad G(u*)||
    grad_final = eval_grad(u)
    gnorm_final = float(np.linalg.norm(grad_final))
    if gnorm_final > 1e-14:
        alpha_vec = -grad_final / gnorm_final
    else:
        alpha_vec = np.zeros(k, dtype=float)
    alpha_sq = alpha_vec**2
    x_star = u_to_physical(u)
    out: dict[str, object] = {
        "beta": beta,
        "pf": pf,
        "iterations": iters,
        "converged": converged,
        "line_search_failed": line_search_failed,
        "g_residual": float(history[-1]["abs_g"] if history else abs(g_origin)),
        "rel_residual": float(history[-1]["abs_g"] if history else abs(g_origin)) / g_scale,
        "u_star": u,
        "x_star": x_star,
        "alpha": {rv.name: float(alpha_vec[i]) for i, rv in enumerate(variables)},
        "alpha_sq": {rv.name: float(alpha_sq[i]) for i, rv in enumerate(variables)},
    }
    if return_history:
        out["history"] = history
    return out




def run_form_slsqp(
    g_func: Callable[[np.ndarray], float],
    variables: Sequence[RandomVar],
    corr_x: np.ndarray | None = None,
    starts: Sequence[np.ndarray] | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
    fd_step: float = 1e-5,
) -> dict[str, object]:
    """Fallback FORM solver using SciPy SLSQP constrained minimization of 0.5*||u||^2 s.t. G(u)=0."""
    k = len(variables)
    chol = None
    if corr_x is not None:
        corr_u = nataf_correlation_matrix(variables, corr_x)
        chol = np.linalg.cholesky(corr_u)

    # In deep tails, forming 1 - Phi(z) loses the finite differences used by SLSQP.
    marginals = [rv._scipy_dist() for rv in variables]

    def u_to_physical(u_vec: np.ndarray) -> np.ndarray:
        z = chol @ u_vec if chol is not None else u_vec
        small = stats.norm.cdf(-np.abs(z))
        return np.array([dist.isf(prob) if zi > 0 else dist.ppf(prob)
                         for dist, zi, prob in zip(marginals, z, small)], dtype=float)

    def eval_g(u_vec: np.ndarray) -> float:
        x_vec = u_to_physical(u_vec)
        return _validate_g_scalar(g_func(x_vec), context='FORM-SLSQP')

    def eval_grad(u_vec: np.ndarray) -> np.ndarray:
        gr = np.zeros(k, dtype=float)
        for i in range(k):
            du = np.zeros(k, dtype=float)
            du[i] = fd_step
            gr[i] = (eval_g(u_vec + du) - eval_g(u_vec - du)) / (2.0 * fd_step)
        return gr

    g_origin = eval_g(np.zeros(k, dtype=float))
    g_scale = max(1.0, abs(g_origin))
    if starts is None:
        starts = [np.zeros(k, dtype=float), np.full(k, 0.25, dtype=float)]

    best = None
    for s_idx, u0 in enumerate(starts):
        res = optimize.minimize(
            fun=lambda u: 0.5 * float(np.dot(u, u)),
            x0=np.asarray(u0, dtype=float),
            jac=lambda u: np.asarray(u, dtype=float),
            method="SLSQP",
            constraints={"type": "eq", "fun": lambda u: eval_g(u) / g_scale},
            options={"ftol": tol, "maxiter": max_iter},
        )
        u_sol = np.asarray(res.x, dtype=float)
        g_res = abs(eval_g(u_sol))
        rel_res = g_res / g_scale
        ok = bool(res.success and np.all(np.isfinite(u_sol)) and rel_res < 1e-5)
        if ok:
            norm_u = float(np.linalg.norm(u_sol))
            if best is None or norm_u < best[0]:
                best = (norm_u, u_sol, g_res, rel_res, int(res.nit), s_idx, res.message)

    if best is None:
        return {
            "beta": float("nan"),
            "pf": float("nan"),
            "iterations": max_iter,
            "converged": False,
            "solver": "slsqp",
            "g_residual": float("nan"),
            "rel_residual": float("nan"),
            "u_star": np.full(k, np.nan),
            "x_star": np.full(k, np.nan),
            "alpha": {rv.name: float("nan") for rv in variables},
            "alpha_sq": {rv.name: float("nan") for rv in variables},
        }

    norm_u, u_sol, g_res, rel_res, nit, s_idx, msg = best
    sign_beta = 0.0 if g_origin == 0.0 else (1.0 if g_origin > 0.0 else -1.0)
    beta = sign_beta * norm_u
    pf = float(stats.norm.cdf(-beta))
    grad_final = eval_grad(u_sol)
    gnorm_final = float(np.linalg.norm(grad_final))
    alpha_vec = (-grad_final / gnorm_final) if gnorm_final > 1e-14 else np.zeros(k, dtype=float)
    return {
        "beta": float(beta),
        "pf": pf,
        "iterations": nit,
        "converged": True,
        "solver": "slsqp",
        "start_index": s_idx,
        "g_residual": float(g_res),
        "rel_residual": float(rel_res),
        "u_star": u_sol,
        "x_star": u_to_physical(u_sol),
        "alpha": {rv.name: float(alpha_vec[i]) for i, rv in enumerate(variables)},
        "alpha_sq": {rv.name: float(alpha_vec[i] ** 2) for i, rv in enumerate(variables)},
    }


def run_crude_mcs(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_samples: int,
    seed: int,
    return_g: bool = False,
) -> dict[str, object]:
    """Vectorized Crude Monte Carlo simulation with Wilson & Wald 95% CIs."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([rv.sample(n_samples, rng) for rv in variables])
    g = _validate_g_batch(g_func(x), n_samples)
    n_fail = int(np.sum(g <= 0.0))
    pf = n_fail / n_samples
    se = np.sqrt(pf * (1.0 - pf) / n_samples) if 0.0 < pf < 1.0 else 0.0
    ci_wilson = wilson_ci(n_fail, n_samples, alpha=0.05)
    z95 = float(stats.norm.ppf(0.975))
    ci_wald = (max(0.0, pf - z95 * se), min(1.0, pf + z95 * se))
    beta = _beta_from_pf(pf)
    out: dict[str, object] = {
        "n_samples": n_samples,
        "n_fail": n_fail,
        "pf": pf,
        "se": se,
        "cov": (se / pf) if pf > 0.0 else float("inf"),
        "ci_95_wilson": ci_wilson,
        "ci_95_wald": ci_wald,
        "beta": beta,
    }
    if return_g:
        out["g_samples"] = g
    return out


def run_chunked_mcs(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_total: int,
    chunk_size: int = 500_000,
    seed: int = 20260301,
    corr_x: np.ndarray | None = None,
    target_cov: float | None = None,
    record_trace: bool = False,
) -> dict[str, object]:
    """Memory-safe chunked Monte Carlo engine using ``SeedSequence.spawn()``.

    Streams fixed-size chunks to cap peak RAM at ``O(chunk_size * k)``, supports
    optional Nataf correlation ``corr_x``, and can stop early once ``target_cov``
    is achieved (with at least 20 observed failures to avoid premature stop).
    """
    n_chunks = int(np.ceil(n_total / chunk_size))
    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(n_chunks)
    corr_u = nataf_correlation_matrix(variables, corr_x) if corr_x is not None else None

    n_done = 0
    n_fail = 0
    trace: list[dict[str, float]] = []

    for idx in range(n_chunks):
        m = min(chunk_size, n_total - n_done)
        rng = np.random.default_rng(child_seeds[idx])
        if corr_u is not None:
            x = sample_gaussian_copula(variables, corr_u, n=m, rng=rng)
        else:
            x = np.column_stack([rv.sample(m, rng) for rv in variables])
        g = _validate_g_batch(g_func(x), m)
        n_fail += int(np.sum(g <= 0.0))
        n_done += m

        pf_now = n_fail / n_done
        se_now = np.sqrt(pf_now * (1.0 - pf_now) / n_done) if 0.0 < pf_now < 1.0 else 0.0
        cov_now = (se_now / pf_now) if pf_now > 0.0 else float("inf")
        if record_trace:
            lo, hi = wilson_ci(n_fail, n_done)
            trace.append({"n": n_done, "pf": pf_now, "ci_lo": lo, "ci_hi": hi, "cov": cov_now})
        if target_cov is not None and n_fail >= 20 and cov_now <= target_cov:
            break

    pf = n_fail / n_done
    se = np.sqrt(pf * (1.0 - pf) / n_done) if 0.0 < pf < 1.0 else 0.0
    ci_wilson = wilson_ci(n_fail, n_done, alpha=0.05)
    beta = _beta_from_pf(pf)
    out: dict[str, object] = {
        "n_samples": n_done,
        "n_fail": n_fail,
        "pf": pf,
        "se": se,
        "cov": (se / pf) if pf > 0.0 else float("inf"),
        "ci_95_wilson": ci_wilson,
        "beta": beta,
        "chunks_used": len(trace) if record_trace else int(np.ceil(n_done / chunk_size)),
    }
    if record_trace:
        out["trace"] = trace
    return out


def run_lhs_single(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_samples: int,
    rng: np.random.Generator,
) -> float:
    """Single vectorized Latin Hypercube Sampling (LHS) run returning ``pf``."""
    k = len(variables)
    x = np.empty((n_samples, k), dtype=float)
    base_idx = np.arange(n_samples, dtype=float)
    for j, rv in enumerate(variables):
        perm = rng.permutation(base_idx)
        u_strat = (perm + rng.random(n_samples)) / n_samples
        x[:, j] = rv.ppf(u_strat)
    g = _validate_g_batch(g_func(x), n_samples)
    return float(np.mean(g <= 0.0))


def compare_mcs_vs_lhs(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    n_samples: int = 100_000,
    n_reps: int = 30,
    base_seed: int = 20260402,
) -> dict[str, object]:
    """Compare empirical variance of Crude MCS vs. LHS across ``n_reps`` runs."""
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(2 * n_reps)
    mcs_pfs = np.empty(n_reps, dtype=float)
    lhs_pfs = np.empty(n_reps, dtype=float)

    for r in range(n_reps):
        rng_m = np.random.default_rng(children[r])
        x_m = np.column_stack([rv.sample(n_samples, rng_m) for rv in variables])
        g_m = _validate_g_batch(g_func(x_m), n_samples)
        mcs_pfs[r] = float(np.mean(g_m <= 0.0))

        rng_l = np.random.default_rng(children[n_reps + r])
        lhs_pfs[r] = run_lhs_single(g_func, variables, n_samples, rng_l)

    var_mcs = float(np.var(mcs_pfs, ddof=1))
    var_lhs = float(np.var(lhs_pfs, ddof=1))
    vrf = var_mcs / var_lhs if var_lhs > 0 else float("inf")
    return {
        "n_samples": n_samples,
        "n_reps": n_reps,
        "mcs_pfs": mcs_pfs,
        "lhs_pfs": lhs_pfs,
        "mcs_mean": float(np.mean(mcs_pfs)),
        "mcs_std": float(np.std(mcs_pfs, ddof=1)),
        "lhs_mean": float(np.mean(lhs_pfs)),
        "lhs_std": float(np.std(lhs_pfs, ddof=1)),
        "vrf": vrf,
    }


def run_sorm_breitung(
    g_func: Callable[[np.ndarray], np.ndarray],
    variables: Sequence[RandomVar],
    corr_x: np.ndarray | None = None,
    fd_step: float = 1e-4,
) -> dict[str, object]:
    """Second-Order Reliability Method (SORM) using Breitung (1984) formula.

    Computes principal curvatures ``kappa_i`` of ``G(u) = 0`` at the FORM MPP
    ``u*`` via an orthogonal rotation matrix ``R`` whose last row is ``alpha``,
    then evaluates ``Pf_SORM = Phi(-beta) * prod((1 + beta * kappa_i)^(-0.5))``.
    Propagates ``converged=False`` if the underlying FORM solver fails to converge.
    """
    form = run_form_ihlrf(g_func, variables, corr_x=corr_x)
    u_star = np.asarray(form["u_star"], dtype=float)
    beta = float(form["beta"])
    if not form["converged"]:
        return {
            "converged": False,
            "form_converged": False,
            "breitung_valid": False,
            "invalid_reason": "form_did_not_converge",
            "beta_form": beta,
            "pf_form": float(form["pf"]),
            "kappas": [],
            "pf_sorm": float("nan"),
            "beta_sorm": float("nan"),
        }

    k = len(variables)
    chol = None
    if corr_x is not None:
        chol = np.linalg.cholesky(nataf_correlation_matrix(variables, corr_x))

    def eval_g(u_vec: np.ndarray) -> float:
        y_vec = chol @ u_vec if chol is not None else u_vec
        x_vec = np.array([rv.u_to_x(y_vec[i]) for i, rv in enumerate(variables)], dtype=float)
        return _validate_g_scalar(g_func(x_vec), context="SORM")

    # Gradient and Hessian at u* via central finite differences
    g0 = eval_g(u_star)
    grad = np.zeros(k, dtype=float)
    hess = np.zeros((k, k), dtype=float)
    h = fd_step
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h
        gp = eval_g(u_star + ei)
        gm = eval_g(u_star - ei)
        grad[i] = (gp - gm) / (2.0 * h)
        hess[i, i] = (gp - 2.0 * g0 + gm) / (h * h)
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h
            gpp = eval_g(u_star + ei + ej)
            gpm = eval_g(u_star + ei - ej)
            gmp = eval_g(u_star - ei + ej)
            gmm = eval_g(u_star - ei - ej)
            val = (gpp - gpm - gmp + gmm) / (4.0 * h * h)
            hess[i, j] = val
            hess[j, i] = val

    gnorm = float(np.linalg.norm(grad))
    alpha = -grad / gnorm  # Unit normal pointing into failure region

    q_mat, _ = np.linalg.qr(np.column_stack([alpha, np.eye(k)]))
    if np.dot(q_mat[:, 0], alpha) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    tangent_basis = q_mat[:, 1:k]  # shape (k, k-1)

    if k > 1:
        a_mat = (tangent_basis.T @ hess @ tangent_basis) / gnorm
        kappas = np.linalg.eigvalsh(a_mat)
    else:
        kappas = np.array([], dtype=float)

    factors = 1.0 + beta * kappas
    breitung_valid = True
    invalid_reason = None
    if np.any(factors <= 0.0):
        breitung_valid = False
        invalid_reason = "nonpositive_curvature_factor"
        pf_sorm = float("nan")
        beta_sorm = float("nan")
    else:
        pf_raw = float(stats.norm.cdf(-beta) * np.prod(factors ** (-0.5)))
        if not np.isfinite(pf_raw) or pf_raw < 0.0 or pf_raw > 1.0:
            breitung_valid = False
            invalid_reason = f"pf_out_of_unit_interval ({pf_raw:.4g})"
            pf_sorm = float("nan")
            beta_sorm = float("nan")
        else:
            pf_sorm = pf_raw
            beta_sorm = _beta_from_pf(pf_sorm)

    return {
        "converged": breitung_valid,
        "form_converged": True,
        "breitung_valid": breitung_valid,
        "invalid_reason": invalid_reason,
        "beta_form": beta,
        "pf_form": float(form["pf"]),
        "kappas": [float(v) for v in kappas],
        "pf_sorm": pf_sorm,
        "beta_sorm": beta_sorm,
    }


def ditlevsen_series_bounds(
    betas: Sequence[float],
    alphas: Sequence[np.ndarray],
) -> dict[str, float]:
    """Compute first-order (unimodal) and second-order Ditlevsen series bounds.

    Applies strictly to the linearized FORM half-space union in standard normal
    ``u``-space (not exact nonlinear MCS when limit-state surfaces are curved).
    """
    m = len(betas)
    pfs = [float(stats.norm.cdf(-b)) for b in betas]
    uni_lo = max(pfs)
    uni_hi = min(1.0, sum(pfs))

    p_joint = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            rho_ij = float(np.clip(np.dot(alphas[i], alphas[j]), -0.999999, 0.999999))
            cov = np.array([[1.0, rho_ij], [rho_ij, 1.0]])
            pij = float(stats.multivariate_normal.cdf([-betas[i], -betas[j]], mean=[0.0, 0.0], cov=cov))
            p_joint[i, j] = pij
            p_joint[j, i] = pij

    order = np.argsort(pfs)[::-1]
    dit_lo = pfs[order[0]]
    dit_hi = pfs[order[0]]
    for idx_pos in range(1, m):
        i = order[idx_pos]
        prev = order[:idx_pos]
        dit_lo += max(0.0, pfs[i] - sum(p_joint[i, j] for j in prev))
        dit_hi += pfs[i] - max(p_joint[i, j] for j in prev)

    return {
        "unimodal_low": float(uni_lo),
        "unimodal_high": float(uni_hi),
        "ditlevsen_low": float(dit_lo),
        "ditlevsen_high": float(min(1.0, dit_hi)),
        "rho_12": float(np.dot(alphas[0], alphas[1])) if m >= 2 else 0.0,
    }
