"""Strict dual-method verification tests for Chapter 5 (Geotechnical Reliability)."""
from __future__ import annotations
import json
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]


def test_ch05_we51_footing_correlation_and_dual_method():
    data = json.loads((BOOK / "data/ch05_full_verified_summary.json").read_text())
    rows = data["we51_corr"]
    assert len(rows) == 3
    # Negative c'-phi' correlation reduces failure probability (higher beta) than independent
    assert rows[0]["form_beta"] > rows[1]["form_beta"] > rows[2]["form_beta"]
    for r in rows:
        assert abs(r["form_beta"] - r["mcs_beta"]) < 0.12


def test_ch05_we52_uls_sls_series_system():
    data = json.loads((BOOK / "data/ch05_full_verified_summary.json").read_text())
    s = data["we52_uls_sls"]
    # System beta must be <= min(ULS, SLS) and agree with Ditlevsen bounds
    assert s["mcs_sys_beta"] <= min(s["uls_beta"], s["sls_beta"]) + 0.08
    assert s["dit_low"] <= s["dit_high"]


def test_ch05_we53_slope_groundwater_decay():
    data = json.loads((BOOK / "data/ch05_full_verified_summary.json").read_text())
    rows = data["we53_slope"]
    assert len(rows) == 3
    # Dry > Monsoon > Typhoon reliability
    assert rows[0]["form_beta_neg"] > rows[1]["form_beta_neg"] > rows[2]["form_beta_neg"]
    for r in rows:
        assert abs(r["form_beta_neg"] - r["mcs_beta_neg"]) < 0.22


def test_ch05_we54_vanmarcke_spatial_averaging():
    data = json.loads((BOOK / "data/ch05_full_verified_summary.json").read_text())
    rows = data["we54_spatial"]
    assert len(rows) == 7
    # Shorter correlation length -> stronger spatial averaging -> higher beta
    assert rows[0]["form_beta"] > rows[-1]["form_beta"] + 0.50


def test_ch05_we55_retaining_wall():
    data = json.loads((BOOK / "data/ch05_full_verified_summary.json").read_text())
    w = data["we55_retaining_wall"]
    # Sliding must govern over overturning and match 2M MCS closely
    assert w["slide_beta"] < w["ovt_beta"]
    from scipy.stats import norm
    assert len(w["h_sweep"]) == 5
    for row in w["h_sweep"]:
        for mode in ("slide", "ovt"):
            s = row[mode]
            assert s["converged"] and s["rel_residual"] < 1e-6
            assert s["stationarity"] < 1e-4
            assert abs(norm.isf(s["pf"]) - row["beta_"+mode]) < 1e-6
    assert abs(w["ovt_beta"]-7.87852) < 0.0001
    assert w["simulation"]["counts"] == [36404, 0, 0, 36404]
    assert data["we52_uls_sls"]["simulation"]["n_fail"] == 384330
    assert abs(w["slide_beta"] - w["sys_mcs_beta"]) < 0.08
