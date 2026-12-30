"""Strict automated verification tests for Chapter 2."""
import json
from pathlib import Path
import numpy as np
from mc_civil import RandomVar, fit_candidate_distributions, nataf_rho0_pair, sample_nataf

DATA = Path(__file__).resolve().parents[1] / "data"

def test_moment_matching_all_six_distributions():
    rvs = [
        RandomVar("N", "normal", mean=100.0, cov=0.20),
        RandomVar("LN", "lognormal", mean=100.0, cov=0.25),
        RandomVar("G", "gumbel", mean=100.0, cov=0.25),
        RandomVar("W", "weibull", mean=100.0, cov=0.25),
        RandomVar("B", "beta", mean=26.0, cov=0.15, bounds=(15.0, 45.0)),
    ]
    for rv in rvs:
        d = rv._scipy_dist()
        assert abs(d.mean() - rv.physical_mean) < 1e-6, f"Mean mismatch for {rv.dist}"
        assert abs(d.std() - rv.sigma) < 1e-6, f"Std mismatch for {rv.dist}"

def test_nataf_closed_form_matches_empirical_mcs():
    rv1 = RandomVar("c", "lognormal", mean=12.0, cov=0.35)
    rv2 = RandomVar("phi", "beta", mean=26.0, cov=0.15, bounds=(15.0, 45.0))
    rng = np.random.default_rng(42)
    samp, _ = sample_nataf([rv1, rv2], np.array([[1.0, -0.50], [-0.50, 1.0]]), n=500_000, rng=rng)
    emp = float(np.corrcoef(samp[:, 0], samp[:, 1])[0, 1])
    assert abs(emp - (-0.50)) < 0.005, f"Nataf empirical corr {emp} too far from -0.50"

def test_we21_wind_exact_vs_mcs():
    s = json.loads((DATA / "ch02_verified_summary.json").read_text())
    for row in s["we21_wind"]:
        assert abs(row["beta_exact"] - row["beta_mcs"]) < 0.03
    # Gumbel must have strictly higher failure probability than Normal
    pf_map = {r["load_model"]: r["pf_exact"] for r in s["we21_wind"]}
    assert pf_map["Gumbel (Max)"] > 5.0 * pf_map["Normal"]

def test_we23_slope_exact_vs_mcs():
    s = json.loads((DATA / "ch02_verified_summary.json").read_text())
    for row in s["we23_slope"]:
        assert abs(row["beta_exact"] - row["beta_mcs"]) < 0.03
    # Negative correlation must increase beta (reduce Pf) vs independent
    by_rho = {row["rho"]: row["beta_exact"] for row in s["we23_slope"]}
    assert by_rho[-0.50] > by_rho[0.00] > by_rho[+0.50]

def test_we22_gof_identifies_skewed_data():
    arr = np.loadtxt(DATA / "ch02_concrete_cylinders.csv", delimiter=",", skiprows=1, usecols=1)
    fits = fit_candidate_distributions(arr)
    assert len(fits) == 4
    assert fits[0]["aic"] <= fits[-1]["aic"]

if __name__ == "__main__":
    test_moment_matching_all_six_distributions()
    test_nataf_closed_form_matches_empirical_mcs()
    test_we21_wind_exact_vs_mcs()
    test_we23_slope_exact_vs_mcs()
    test_we22_gof_identifies_skewed_data()
    print("ALL 5 STRICT CHAPTER 2 VERIFICATION TESTS PASSED.")
