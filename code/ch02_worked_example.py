"""Chapter 2 Standalone Reproducible Script: Distributions, MLE GoF & Nataf Copula."""
from __future__ import annotations
import math
import numpy as np
from scipy import integrate, stats
from mc_civil import (
    RandomVar,
    fit_candidate_distributions,
    nataf_rho0_pair,
    run_crude_mcs,
    sample_nataf,
)

def main() -> None:
    rv_r = RandomVar("R", "lognormal", mean=3.20, cov=0.12)
    for dist_name in ["normal", "lognormal", "gumbel"]:
        rv_w = RandomVar("W", dist_name, mean=1.20, cov=0.35)
        res = run_crude_mcs(lambda x: x[:, 0] - x[:, 1], [rv_r, rv_w], n_samples=1_000_000, seed=20260201)
        print(f"WE 2.1 Wind ({dist_name:9s}): Pf = {res['pf']:.3e}, beta = {res['beta']:.3f}")

    rv_c = RandomVar("c", "lognormal", mean=12.0, cov=0.35)
    rv_phi = RandomVar("phi", "beta", mean=26.0, cov=0.15, bounds=(15.0, 45.0))
    alpha = math.radians(28.0)
    sigma_n = 19.0 * 4.0 * math.cos(alpha) ** 2
    tau_d = 19.0 * 4.0 * math.sin(alpha) * math.cos(alpha)
    rng = np.random.default_rng(20260204)
    for rho in [-0.50, 0.00, +0.50]:
        samp, r0 = sample_nataf([rv_c, rv_phi], np.array([[1.0, rho], [rho, 1.0]]), n=500_000, rng=rng)
        pf = float(np.mean((samp[:, 0] + sigma_n * np.tan(np.radians(samp[:, 1])) - tau_d) <= 0.0))
        print(f"WE 2.3 Slope (rho={rho:+.2f}, rho0={r0[0,1]:+.4f}): Pf = {pf:.4e}, beta = {-stats.norm.ppf(pf):.3f}")

if __name__ == "__main__":
    main()
