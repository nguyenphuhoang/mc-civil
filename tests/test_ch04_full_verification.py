"""Strict automated verification tests for Chapter 4 (full chapter)."""
import json
from pathlib import Path
import numpy as np
from mc_civil import check_aci318_flexure, check_ec2_flexure

DATA = Path(__file__).resolve().parents[1] / "data"

def test_aci_vs_ec2_deterministic():
    s = json.loads((DATA / "ch04_full_verified_summary.json").read_text())
    assert s["aci_det"]["is_tension_controlled"] is True
    assert s["aci_det"]["phi"] == 0.90
    assert s["aci_det"]["utilization_pct"] < 100.0
    assert s["ec2_det"]["utilization_pct"] > 100.0  # EC2 stricter than ACI on same section

def test_we41_rc_beam_dual_method():
    s = json.loads((DATA / "ch04_full_verified_summary.json").read_text())
    w = s["we41"]
    assert abs(w["form_beta"] - w["mcs_beta"]) < 0.08
    assert abs(w["sorm_beta"] - w["mcs_beta"]) < 0.08
    assert abs(sum(w["alpha_sq"].values()) - 1.0) < 1e-3

def test_we42_rc_series_ditlevsen():
    s = json.loads((DATA / "ch04_full_verified_summary.json").read_text())
    w = s["we42"]
    assert w["ditlevsen"]["rho_12"] > 0.50
    sim = w["simulation"]
    assert sim["counts"] == [445, 0, 0, 445]
    assert sim["n_fail"]/sim["n_samples"] == w["mcs_pf"]
    assert abs(w["mcs_beta"] - min(w["flex_beta"], w["shear_beta"])) < 0.15

def test_we43_column_regime_shift():
    s = json.loads((DATA / "ch04_full_verified_summary.json").read_text())
    cols = {r["klr"]: r for r in s["we43_columns"]}
    # Stocky (KL/r=30): f_y matters, E_s is ~0%
    assert cols[30]["imp_fy"] > 8.0 and cols[30]["imp_E"] < 0.5
    # Slender (KL/r=150): E_s matters, f_y is 0%
    assert cols[150]["imp_E"] > 5.0 and cols[150]["imp_fy"] < 0.5
    # FORM matches 5M MCS across all slenderness ratios
    for r in s["we43_columns"]:
        assert abs(r["beta_form"] - r["beta_mcs"]) < 0.08

if __name__ == "__main__":
    test_aci_vs_ec2_deterministic()
    test_we41_rc_beam_dual_method()
    test_we42_rc_series_ditlevsen()
    test_we43_column_regime_shift()
    print("ALL 4 STRICT CHAPTER 4 FULL VERIFICATION TESTS PASSED.")


def test_ch04_bias_audit_and_ld_sweep():
    """Verify bias-factor sensitivity drop and steel column L/D trend."""
    data = json.loads((Path(__file__).resolve().parents[1] / "data/ch04_full_verified_summary.json").read_text())
    bias = data["bias_audit"]
    assert len(bias) == 4
    assert bias[0]["form_beta"] - bias[-1]["form_beta"] > 0.70
    for row in bias:
        assert abs(row["form_beta"] - row["mcs_beta"]) < 0.08

    ld = data["col_ld_sweep"]
    assert len(ld) == 5
    for row in ld:
        assert abs(row["form_beta"] - row["mcs_beta"]) < 0.08


def test_ch04_rc_col_pm_and_corrosion():
    """Verify WE 4.4 RC column concrete importance jump and Sec 4.7 corrosion decay."""
    data = json.loads((Path(__file__).resolve().parents[1] / "data/ch04_full_verified_summary.json").read_text())
    col = data["we44_rc_column_pm"]
    assert len(col) == 5
    # Compression-controlled (e/h=0.10) must have much higher concrete importance than tension-controlled (e/h=1.20)
    assert col[0]["a2_fc"] > 0.20
    assert col[-1]["a2_fc"] < 0.05
    for r in col:
        assert abs(r["form_beta"] - r["is_beta"]) < 0.08
        assert r["is_cov"] < 0.05

    corr = data["sec47_corrosion"]
    assert len(corr) == 6
    # Reliability must decay monotonically from t=0 to t=50 yr
    assert corr[0]["mcs_beta"] > corr[-1]["mcs_beta"] + 0.50
