"""Strict automated verification tests for Chapter 3."""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats
from mc_civil import RandomVar, run_chunked_mcs, run_form_ihlrf, wilson_ci

DATA = Path(__file__).resolve().parents[1] / "data"

def test_invariance_of_hasofer_lind():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    betas_form = [r["beta_form"] for r in s["inv_rows"]]
    betas_mv = [r["beta_mvfosm"] for r in s["inv_rows"]]
    assert max(betas_form) - min(betas_form) < 1e-4, "FORM must be strictly invariant!"
    assert max(betas_mv) - min(betas_mv) > 0.3, "MVFOSM should demonstrate non-invariance!"

def test_we31_beam_form_vs_mcs():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    assert abs(s["we31"]["form_beta"] - s["we31"]["mcs_beta"]) < 0.08
    total_imp = sum(r["alpha_sq_pct"] for r in s["we31"]["mpp_rows"])
    assert abs(total_imp - 100.0) < 0.2

def test_we32_curvature_behavior():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    ratios = {r["case"]: r["ratio"] for r in s["we32_curv"]}
    assert ratios[r"Convex ($\kappa = -0.20$)"] < 0.75
    assert abs(ratios[r"Linear ($\kappa = 0.00$)"] - 1.0) < 0.05
    assert ratios[r"Concave ($\kappa = +0.20$)"] > 1.5
    assert abs(ratios[r"2-Mode Series ($\min(g_1, g_2)$)"] - 2.0) < 0.05

def test_nataf_correlated_form_matches_ch02():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    # Ch 2 exact quadrature for rho=-0.50 was beta = 2.285
    assert 2.05 < s["exercises"]["ex2_slope_form"]["beta"] < 2.25  # Convex u-space boundary -> FORM conservative vs 2.285 exact

def test_chunked_adaptive_stopping():
    rv_r = RandomVar("R", "normal", mean=300.0, std=25.0)
    rv_s = RandomVar("S", "normal", mean=200.0, std=25.0)
    res = run_chunked_mcs(lambda X: X[:, 0] - X[:, 1], [rv_r, rv_s],
                          n_total=5_000_000, chunk_size=100_000, seed=7, target_cov=0.05)
    assert res["cov"] <= 0.05 and res["n_samples"] < 5_000_000


def test_sorm_breitung_improves_convex():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    # Breitung SORM on convex kappa=-0.20 (curv_mcs=8.94e-4, form=1.35e-3)
    pf_sorm = s["sorm_breitung"]["convex"]["pf_sorm"]
    assert 8.0e-4 < pf_sorm < 9.6e-4

def test_we33_ditlevsen_brackets_mcs():
    s = json.loads((DATA / "ch03_verified_summary.json").read_text())
    w = s["we33_series"]
    k = w["counts"]
    assert k["flex"] + k["shear"] - k["intersection"] == k["union"] == 19847
    assert k["union"] / w["n_samples"] == w["mcs_pf"]
    assert np.allclose(wilson_ci(k["union"], w["n_samples"]), w["mcs_ci"])
    assert abs(w["flex_beta"]-s["we31"]["form_beta"]) < 1e-4
    # Both modes share yield stress and the two load effects.
    assert w["ditlevsen"]["rho_12"] > 0.85
    # MCS system beta must be close to Ditlevsen band
    assert abs(w["mcs_beta"] - (-stats.norm.ppf(w["ditlevsen"]["ditlevsen_high"]))) < 0.12

if __name__ == "__main__":
    test_invariance_of_hasofer_lind()
    test_we31_beam_form_vs_mcs()
    test_we32_curvature_behavior()
    test_nataf_correlated_form_matches_ch02()
    test_chunked_adaptive_stopping()
    test_sorm_breitung_improves_convex()
    test_we33_ditlevsen_brackets_mcs()
    print("ALL 7 STRICT CHAPTER 3 VERIFICATION TESTS PASSED.")
