"""Verification tests for Chapter 8 (mc_civil 1.5.0 surrogate & RBDO)."""
import json
from pathlib import Path
import numpy as np

from mc_civil.mechanics import check_aci318_flexure, rc_beam_limit_state
from mc_civil.distributions import RandomVar
from mc_civil.reliability import run_form_ihlrf
from mc_civil.surrogate import four_branch_limit_state, run_ak_mcs

BOOK = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((BOOK / "data" / "ch08_full_verified_summary.json").read_text())


def test_four_branch_ak_mcs_accuracy():
    w = SUMMARY["we_8_1_four_branch"]
    assert abs(w["ak_beta"] - w["mcs_beta"]) < 0.08
    assert w["ak_n_calls"] < 120
    rvs_fb = [RandomVar("U1", "normal", mean=0.0, std=1.0), RandomVar("U2", "normal", mean=0.0, std=1.0)]
    res = run_ak_mcs(four_branch_limit_state, X_pool=np.random.default_rng(20260801).normal(size=(25000, 2)), n_init=12, max_infill=60, seed=20260801)
    assert res["converged"] is True
    assert abs(res["beta"] - w["mcs_beta"]) < 0.12
    assert res["n_calls"] == w["pool_25k"]["n_calls"] == 45
    assert res["n_fail_pool"] == w["pool_25k"]["n_fail"] == 79
    for key in ("pool_25k", "pool_100k"):
        pool = w[key]
        assert pool["n_calls"] == pool["n_init"] + pool["n_infill"]
        assert pool["history"][-1]["n_calls"] == pool["n_calls"]
        assert pool["n_fail"] == pool["exact_hits"]
        assert pool["pf"] == pool["n_fail"]/pool["n_pool"]
    assert w["ak_n_calls"] == w["pool_100k"]["n_calls"] == 65


def test_rc_beam_ak_mcs_matches_form():
    w = SUMMARY["we_8_3_rc_beam"]
    assert abs(w["ak_beta"] - w["form_beta"]) < 0.25
    for key in ("we_8_3_rc_beam", "we_8_4_ec7_footing"):
        case = SUMMARY[key]
        result = case["reproducible_run"]
        assert case["ak_calls"] == result["n_calls"] == len(result["train_indices"])
        assert case["ak_beta"] == result["beta"]
        assert result["converged"] and result["min_u"] >= 2.0
        assert result["n_fail"] == result["exact_hits"] > 0
        assert 0 < result["n_calls"] <= 80


def test_beam_rbdo_feasible_and_cheaper_or_tight():
    w = SUMMARY["we_8_5_beam_rbdo"]
    for key in ("rbdo_b300", "rbdo_global"):
        cand = w[key]
        assert cand["beta"] >= 3.80
        assert cand["cost"] <= w["baseline"]["cost"]
        b_mm = float(cand["b_mm"])
        d_nom = float(cand["h_mm"]) - 60.0
        as_nom = float(cand["As_mm2"])
        aci = check_aci318_flexure(
            b_mm=b_mm, d_mm=d_nom, as_mm2=as_nom,
            fc_mpa=30.0, fy_mpa=420.0, m_d_knm=120.0, m_l_knm=95.0,
        )
        assert aci["is_tension_controlled"] is True
        assert aci["phiMn_kNm"] >= aci["Mu_kNm"]
        rvs = [
            RandomVar("fc", "lognormal", mean=34.5, cov=0.145),
            RandomVar("fy", "lognormal", mean=480.9, cov=0.050),
            RandomVar("As", "normal", mean=as_nom, cov=0.020),
            RandomVar("d", "normal", mean=0.99 * d_nom, std=10.0),
            RandomVar("theta_R", "lognormal", mean=1.02, cov=0.060),
            RandomVar("M_D", "normal", mean=126.0, cov=0.100),
            RandomVar("M_L", "gumbel", mean=95.0, cov=0.180),
        ]
        form_chk = run_form_ihlrf(lambda x, b=b_mm: rc_beam_limit_state(x, b_mm=b), rvs)
        assert form_chk["converged"] is True
        assert form_chk["rel_residual"] < 1e-5
        assert form_chk["beta"] >= 3.80
        assert aci["eps_t"] >= 0.0051 and aci["phiMn_kNm"] >= 296.
        h = cand["h_mm"]
        cost = 160*b_mm*h/1e6 + 1.8*7850*as_nom/1e6 + 35*(b_mm+2*h)/1000
        assert abs(cand["cost"] - cost) <= 0.0051
        assert abs(form_chk["beta"] - cand["beta"]) < 0.02


def test_footing_rbdo_monotonic_cost_vs_beta():
    rows = SUMMARY["we_8_6_footing_rbdo"]
    costs = [r["cost_usd"] for r in rows]
    assert all(costs[i] <= costs[i + 1] for i in range(len(costs) - 1))
    assert all(r["beta_ach"] >= r["beta_target"] for r in rows)
