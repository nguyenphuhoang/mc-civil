"""Engineering probability distributions, MLE fitting, and Nataf copula sampling.

All distributions are parameterized by physical mean and coefficient of
variation (COV) or standard deviation, matching JCSS Probabilistic Model Code
and Nowak & Collins (2013) conventions.

Anchor Sources
--------------
- JCSS Probabilistic Model Code (Parts 2 & 3).
- Nowak & Collins (2013), Reliability of Structures, 2nd Ed.
- Liu & Der Kiureghian (1986), Probabilistic Engineering Mechanics 1(2): 105-112.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import optimize, special, stats


def _weibull_shape_from_cov(cov: float) -> float:
    """Solve exact Weibull (min) shape k > 0 from target COV = sigma / mu."""
    if cov <= 0:
        raise ValueError("Weibull COV must be strictly positive.")
    target = 1.0 + cov**2

    def obj(k: float) -> float:
        g1 = special.gamma(1.0 + 1.0 / k)
        g2 = special.gamma(1.0 + 2.0 / k)
        return (g2 / (g1 * g1)) - target

    # Larger k -> smaller COV; bracket robustly
    return float(optimize.brentq(obj, 0.25, 200.0, xtol=1e-12, rtol=1e-12))


@dataclass(frozen=True)
class RandomVar:
    """Stochastic engineering variable defined by physical moments.

    Parameters
    ----------
    name : str
        Symbol or short identifier (e.g., ``"f_c"`` or ``"phi"``).
    dist : str
        Distribution family: ``"normal"``, ``"lognormal"``, ``"gumbel"``,
        ``"weibull"``, ``"beta"``, ``"uniform"``, or ``"triangular"``.
    mean : float
        Physical mean value in SI units (ignored for ``"uniform"`` if bounds given).
    cov : float or None, optional
        Coefficient of variation (``std / mean``). Mutually exclusive with ``std``
        for moment-based distributions.
    std : float or None, optional
        Physical standard deviation.
    bounds : tuple of (float, float) or None, optional
        Physical support ``(low, high)`` required for ``"beta"``, ``"uniform"``,
        and ``"triangular"``.
    mode : float or None, optional
        Mode value for ``"triangular"`` distribution (defaults to ``mean``).
    source : str, optional
        Anchor citation string (e.g., JCSS PMC or Cherubini 2000).
    """

    name: str
    dist: str
    mean: float
    cov: float | None = None
    std: float | None = None
    bounds: tuple[float, float] | None = None
    mode: float | None = None
    source: str = ""

    def __post_init__(self) -> None:
        supported = {"normal", "lognormal", "gumbel", "weibull", "beta", "uniform", "triangular"}
        if self.dist not in supported:
            raise ValueError(f"Unsupported distribution '{self.dist}' for {self.name}.")
        if self.dist in {"uniform", "triangular"}:
            if self.bounds is None or self.bounds[1] <= self.bounds[0]:
                raise ValueError(f"{self.dist} requires valid bounds=(low, high) for {self.name}.")
            return
        if (self.cov is None) == (self.std is None):
            raise ValueError(f"Specify exactly one of cov or std for {self.name}.")
        if self.cov is not None and self.cov < 0:
            raise ValueError(f"COV must be non-negative for {self.name}.")
        if self.std is not None and self.std < 0:
            raise ValueError(f"Standard deviation must be non-negative for {self.name}.")
        if self.dist in {"lognormal", "weibull"} and self.mean <= 0:
            raise ValueError(f"{self.dist} mean must be > 0 for {self.name}.")
        if self.dist == "beta":
            if self.bounds is None or self.bounds[1] <= self.bounds[0]:
                raise ValueError(f"Beta distribution requires bounds=(low, high) for {self.name}.")
            lo, hi = self.bounds
            if not (lo < self.mean < hi):
                raise ValueError(f"Beta mean {self.mean} must lie strictly inside {self.bounds}.")

    def _parent_sigma(self) -> float:
        """Return parent (untruncated) scale parameter for Normal/Lognormal/etc."""
        if self.std is not None:
            return float(self.std)
        assert self.cov is not None
        return float(abs(self.mean) * self.cov)

    @property
    def sigma(self) -> float:
        """Return exact physical standard deviation (truncated moments if bounded)."""
        if self.dist == "uniform":
            assert self.bounds is not None
            return float((self.bounds[1] - self.bounds[0]) / np.sqrt(12.0))
        if self.dist == "triangular":
            assert self.bounds is not None
            a, b = self.bounds
            c = self.mode if self.mode is not None else self.mean
            return float(np.sqrt((a*a + b*b + c*c - a*b - a*c - b*c) / 18.0))
        if self.dist == "normal" and self.bounds is not None:
            _, var = self._scipy_dist().stats(moments="mv")
            return float(np.sqrt(max(float(var), 0.0)))
        return self._parent_sigma()

    @property
    def physical_mean(self) -> float:
        """Return exact physical mean (truncated moments if bounded)."""
        if self.dist == "uniform":
            assert self.bounds is not None
            return float(0.5 * (self.bounds[0] + self.bounds[1]))
        if self.dist == "triangular":
            assert self.bounds is not None
            a, b = self.bounds
            c = self.mode if self.mode is not None else self.mean
            return float((a + b + c) / 3.0)
        if self.dist == "normal" and self.bounds is not None:
            mu, _ = self._scipy_dist().stats(moments="mv")
            return float(mu)
        return float(self.mean)

    def _scipy_dist(self):
        """Construct the underlying frozen SciPy distribution."""
        p_sig = self._parent_sigma() if self.dist not in ("uniform", "triangular") else 0.0
        if self.dist == "normal":
            if self.bounds is not None:
                lo, hi = self.bounds
                if lo >= hi:
                    raise ValueError(f"Invalid bounds {self.bounds} for {self.name}.")
                a_std = (lo - self.mean) / p_sig
                b_std = (hi - self.mean) / p_sig
                return stats.truncnorm(a=a_std, b=b_std, loc=self.mean, scale=p_sig)
            return stats.norm(loc=self.mean, scale=p_sig)
        if self.dist == "lognormal":
            cv = self.sigma / self.mean
            zeta = np.sqrt(np.log1p(cv**2))
            lam = np.log(self.mean) - 0.5 * zeta**2
            return stats.lognorm(s=zeta, scale=np.exp(lam))
        if self.dist == "gumbel":
            beta_g = self.sigma * np.sqrt(6.0) / np.pi
            loc_g = self.mean - np.euler_gamma * beta_g
            return stats.gumbel_r(loc=loc_g, scale=beta_g)
        if self.dist == "weibull":
            cv = self.sigma / self.mean
            k = _weibull_shape_from_cov(cv)
            lam = self.mean / special.gamma(1.0 + 1.0 / k)
            return stats.weibull_min(c=k, loc=0.0, scale=lam)
        if self.dist == "beta":
            assert self.bounds is not None
            lo, hi = self.bounds
            span = hi - lo
            m_u = (self.mean - lo) / span
            v_u = (self.sigma / span) ** 2
            max_v = m_u * (1.0 - m_u)
            if v_u >= max_v:
                raise ValueError(
                    f"Beta variance {v_u:.4f} exceeds bound limit {max_v:.4f} for {self.name}."
                )
            common = (m_u * (1.0 - m_u) / v_u) - 1.0
            alpha = m_u * common
            beta_p = (1.0 - m_u) * common
            return stats.beta(a=alpha, b=beta_p, loc=lo, scale=span)
        if self.dist == "uniform":
            assert self.bounds is not None
            lo, hi = self.bounds
            return stats.uniform(loc=lo, scale=hi - lo)
        if self.dist == "triangular":
            assert self.bounds is not None
            lo, hi = self.bounds
            c_val = self.mode if self.mode is not None else self.mean
            c_rel = (c_val - lo) / (hi - lo)
            return stats.triang(c=c_rel, loc=lo, scale=hi - lo)
        raise ValueError(f"Unsupported distribution: {self.dist}")

    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Evaluate probability density function."""
        return np.asarray(self._scipy_dist().pdf(x), dtype=float)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Evaluate cumulative distribution function."""
        return np.asarray(self._scipy_dist().cdf(x), dtype=float)

    def ppf(self, q: np.ndarray) -> np.ndarray:
        """Evaluate inverse CDF (percent-point function) at probabilities ``q``."""
        q_clip = np.clip(np.asarray(q, dtype=float), 1e-15, 1.0 - 1e-15)
        return np.asarray(self._scipy_dist().ppf(q_clip), dtype=float)

    def u_to_x(self, u: np.ndarray) -> np.ndarray:
        """Map standard normal variate ``u`` to physical space ``x``."""
        return self.ppf(stats.norm.cdf(u))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` independent samples using a NumPy ``Generator``."""
        if self.dist == "normal":
            if self.bounds is not None:
                u = rng.uniform(0.0, 1.0, size=n)
                return self.ppf(u)
            return rng.normal(self.mean, self.sigma, size=n)
        if self.dist == "lognormal":
            cv = self.sigma / self.mean
            zeta = np.sqrt(np.log1p(cv**2))
            lam = np.log(self.mean) - 0.5 * zeta**2
            return rng.lognormal(mean=lam, sigma=zeta, size=n)
        if self.dist == "gumbel":
            beta_g = self.sigma * np.sqrt(6.0) / np.pi
            loc_g = self.mean - np.euler_gamma * beta_g
            return rng.gumbel(loc=loc_g, scale=beta_g, size=n)
        u = rng.uniform(0.0, 1.0, size=n)
        return self.ppf(u)


def nataf_rho0_pair(
    rv_i: RandomVar,
    rv_j: RandomVar,
    rho_target: float,
    n_gh: int = 32,
) -> float:
    """Solve exact Nataf equivalent standard-normal correlation ``rho_0``.

    Uses exact closed-form identities for Normal-Normal, Normal-Lognormal, and
    Lognormal-Lognormal pairs, and 2D Gauss-Hermite quadrature + Brent's root
    finder for arbitrary continuous marginal pairs (Liu & Der Kiureghian, 1986).
    """
    if abs(rho_target) < 1e-12:
        return 0.0
    if not (-1.0 < rho_target < 1.0):
        raise ValueError(f"Target correlation {rho_target} must lie strictly inside (-1, 1).")

    # Fast exact closed-form identities (unbounded Normal/Lognormal pairs)
    unbounded_i = rv_i.bounds is None
    unbounded_j = rv_j.bounds is None
    rho0_cf = None
    if rv_i.dist == "normal" and rv_j.dist == "normal" and unbounded_i and unbounded_j:
        rho0_cf = float(rho_target)
    elif rv_i.dist == "normal" and unbounded_i and rv_j.dist == "lognormal":
        cv_j = rv_j.sigma / rv_j.physical_mean
        rho0_cf = float(rho_target * cv_j / np.sqrt(np.log1p(cv_j**2)))
    elif rv_i.dist == "lognormal" and rv_j.dist == "normal" and unbounded_j:
        cv_i = rv_i.sigma / rv_i.physical_mean
        rho0_cf = float(rho_target * cv_i / np.sqrt(np.log1p(cv_i**2)))
    elif rv_i.dist == "lognormal" and rv_j.dist == "lognormal":
        cv_i = rv_i.sigma / rv_i.physical_mean
        cv_j = rv_j.sigma / rv_j.physical_mean
        if 1.0 + rho_target * cv_i * cv_j <= 0.0:
            raise ValueError("Target negative correlation infeasible for Lognormal pair.")
        rho0_cf = float(
            np.log1p(rho_target * cv_i * cv_j)
            / np.sqrt(np.log1p(cv_i**2) * np.log1p(cv_j**2))
        )
    if rho0_cf is not None:
        if not np.isfinite(rho0_cf) or abs(rho0_cf) >= 1.0:
            raise ValueError(
                f"Target Pearson correlation {rho_target:.4f} yields infeasible Nataf "
                f"latent correlation rho_0 = {rho0_cf:.5f} outside (-1, 1) for ({rv_i.dist}, {rv_j.dist})."
            )
        return rho0_cf

    mu_i, sig_i = rv_i.physical_mean, rv_i.sigma
    mu_j, sig_j = rv_j.physical_mean, rv_j.sigma

    # High-accuracy 1D Gauss-Hermite Fréchet bounds at exact comonotone/countermonotone limits (±1)
    n1d, w1d = np.polynomial.hermite.hermgauss(170)
    z_1d = np.sqrt(2.0) * n1d
    wt_1d = w1d / np.sqrt(np.pi)
    x1_1d = (rv_i.u_to_x(z_1d) - mu_i) / sig_i
    x2_pos = (rv_j.u_to_x(z_1d) - mu_j) / sig_j
    x2_neg = (rv_j.u_to_x(-z_1d) - mu_j) / sig_j
    rho_min_exact = float(np.sum(wt_1d * x1_1d * x2_neg))
    rho_max_exact = float(np.sum(wt_1d * x1_1d * x2_pos))

    if rho_target < rho_min_exact or rho_target > rho_max_exact:
        raise ValueError(
            f"Target Pearson correlation {rho_target:.6f} is outside feasible Fréchet bounds "
            f"[{rho_min_exact:.6f}, {rho_max_exact:.6f}] for ({rv_i.dist}, {rv_j.dist})."
        )

    # Adaptive 2D Gauss-Hermite quadrature on uncorrelated (z1, z2)
    def _build_rho_fn(order: int):
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        z = np.sqrt(2.0) * nodes
        w = weights / np.sqrt(np.pi)
        z1, z2 = np.meshgrid(z, z, indexing="ij")
        w2d = np.outer(w, w)
        x1_std = (rv_i.u_to_x(z1) - mu_i) / sig_i

        def _eval(rho0: float) -> float:
            u2 = rho0 * z1 + np.sqrt(max(1.0 - rho0 * rho0, 0.0)) * z2
            x2_std = (rv_j.u_to_x(u2) - mu_j) / sig_j
            return float(np.sum(w2d * x1_std * x2_std))

        return _eval

    orders = [n_gh] if n_gh >= 120 else [n_gh, 64, 120]
    for order in orders:
        rho_from_rho0 = _build_rho_fn(order)
        for eps in (5e-4, 1e-5, 1e-8, 1e-12):
            lo_r, hi_r = -(1.0 - eps), (1.0 - eps)
            f_lo = rho_from_rho0(lo_r) - rho_target
            f_hi = rho_from_rho0(hi_r) - rho_target
            if f_lo * f_hi <= 0.0:
                return float(optimize.brentq(lambda r0: rho_from_rho0(r0) - rho_target, lo_r, hi_r, xtol=1e-11))
        # Check exact ±1 limit inside current quadrature order if target is within 1e-12 of boundary
        f_m1 = rho_from_rho0(-1.0) - rho_target
        f_p1 = rho_from_rho0(1.0) - rho_target
        if f_m1 * f_p1 <= 0.0:
            root = float(optimize.brentq(lambda r0: rho_from_rho0(r0) - rho_target, -1.0, 1.0, xtol=1e-11))
            if abs(root) < 1.0:
                return root

    raise ValueError(
        f"Target Pearson correlation {rho_target:.6f} lies within Fréchet bounds "
        f"[{rho_min_exact:.6f}, {rho_max_exact:.6f}] but exceeds numerical Nataf quadrature precision "
        f"near |rho_0| -> 1 for ({rv_i.dist}, {rv_j.dist})."
    )


def nataf_correlation_matrix(
    variables: Sequence[RandomVar],
    corr_x: np.ndarray,
) -> np.ndarray:
    """Convert physical Pearson correlation matrix ``corr_x`` to Nataf ``corr_u``."""
    k = len(variables)
    rx = np.asarray(corr_x, dtype=float)
    if rx.shape != (k, k):
        raise ValueError(f"corr_x shape {rx.shape} does not match {k} variables.")
    if not np.all(np.isfinite(rx)):
        raise ValueError("corr_x must contain only finite numeric entries.")
    if not np.allclose(rx, rx.T, rtol=0.0, atol=1e-10):
        raise ValueError("corr_x must be symmetric.")
    if not np.allclose(np.diag(rx), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("corr_x must have unit diagonal entries.")
    if np.any(np.abs(rx) > 1.0 + 1e-10):
        raise ValueError("corr_x off-diagonal entries must lie in [-1, 1].")
    eig_x = np.linalg.eigvalsh(rx)
    if np.min(eig_x) <= 0.0:
        raise ValueError(
            f"Physical correlation matrix corr_x is not positive definite (min eigenvalue = {np.min(eig_x):.6f})."
        )
    ru = np.eye(k, dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            r0 = nataf_rho0_pair(variables[i], variables[j], float(rx[i, j]))
            ru[i, j] = r0
            ru[j, i] = r0
    eigvals = np.linalg.eigvalsh(ru)
    if np.min(eigvals) <= 0.0:
        raise ValueError(
            f"Equivalent Nataf matrix is not positive definite (min eigenvalue = {np.min(eigvals):.4e})."
        )
    return ru


def sample_gaussian_copula(
    variables: Sequence[RandomVar],
    corr_u: np.ndarray,
    n: int,
    rng: np.random.Generator,
    return_u: bool = False,
):
    """Generate correlated non-normal samples given standard-normal ``corr_u``.

    When ``return_u=True``, returns ``(x, u_indep)`` where ``u_indep`` are the
    underlying independent standard-normal draws ``z`` such that ``y = z @ L.T``.
    """
    k = len(variables)
    corr = np.asarray(corr_u, dtype=float)
    if corr.shape != (k, k):
        raise ValueError(f"corr_u shape {corr.shape} does not match {k} variables.")
    chol = np.linalg.cholesky(corr)
    u_indep = rng.standard_normal(size=(n, k))
    y = u_indep @ chol.T
    x = np.empty_like(y)
    for j, rv in enumerate(variables):
        x[:, j] = rv.u_to_x(y[:, j])
    if return_u:
        return x, u_indep
    return x


def sample_nataf(
    variables: Sequence[RandomVar],
    corr_x: np.ndarray,
    n: int,
    rng: np.random.Generator,
    return_u: bool = False,
):
    """Generate correlated samples matching physical Pearson matrix ``corr_x``.

    Returns
    -------
    samples : ndarray of shape (n, k)
    corr_u : ndarray of shape (k, k)
        Equivalent standard-normal correlation matrix used in Cholesky step.
    u_indep : ndarray of shape (n, k), optional
        Returned as third element when ``return_u=True``.
    """
    corr_u = nataf_correlation_matrix(variables, corr_x)
    if return_u:
        samples, u_indep = sample_gaussian_copula(variables, corr_u, n=n, rng=rng, return_u=True)
        return samples, corr_u, u_indep
    samples = sample_gaussian_copula(variables, corr_u, n=n, rng=rng)
    return samples, corr_u


def fit_candidate_distributions(data: np.ndarray) -> list[dict]:
    """Fit Normal, Lognormal, Gumbel, and Weibull (2-param) via MLE and score GoF.

    Returns a list of dicts sorted by AIC (lowest = best balance of fit and parsimony),
    including Log-Likelihood, AIC, BIC, Kolmogorov-Smirnov D, and tail-sensitive
    Anderson-Darling A^2 computed on the fitted CDF.
    """
    x = np.sort(np.asarray(data, dtype=float))
    n = len(x)
    idx = np.arange(1, n + 1, dtype=float)

    candidates = [
        ("Normal", stats.norm, {}),
        ("Lognormal", stats.lognorm, {"floc": 0.0}),
        ("Gumbel (Max)", stats.gumbel_r, {}),
        ("Weibull (Min)", stats.weibull_min, {"floc": 0.0}),
    ]
    rows: list[dict] = []
    for label, dist_obj, fit_kwargs in candidates:
        params = dist_obj.fit(x, **fit_kwargs)
        frozen = dist_obj(*params)
        ll = float(np.sum(frozen.logpdf(x)))
        k_free = 2  # All four models have exactly 2 free parameters
        aic = float(2 * k_free - 2.0 * ll)
        bic = float(k_free * np.log(n) - 2.0 * ll)
        ks_stat = float(stats.kstest(x, frozen.cdf).statistic)
        # Tail-sensitive Anderson-Darling A^2 statistic
        u = np.clip(frozen.cdf(x), 1e-15, 1.0 - 1e-15)
        ad_stat = float(-n - np.mean((2.0 * idx - 1.0) * (np.log(u) + np.log1p(-u[::-1]))))
        rows.append(
            {
                "model": label,
                "params": [float(p) for p in params],
                "loglik": ll,
                "aic": aic,
                "bic": bic,
                "ks_stat": ks_stat,
                "ad_stat": ad_stat,
                "mean_fit": float(frozen.mean()),
                "std_fit": float(frozen.std()),
            }
        )
    rows.sort(key=lambda r: r["aic"])
    return rows
