"""Strict verification tests for Chapter 7 (Global Sensitivity Analysis)."""
from __future__ import annotations
import json
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]


def test_ch07_we71_rc_beam_dominant_variable():
    d = json.loads((BOOK / "data/ch07_full_verified_summary.json").read_text())["we71_rc_beam"]
    # Gumbel tail discovery: theta_R dominates global variance (Sobol), M_L dominates failure tail (FORM)!
    assert max(d["sobol"]["total_order"], key=d["sobol"]["total_order"].get) == "theta_R"
    assert max(d["form_a2"], key=d["form_a2"].get) == "M_L"


def test_ch07_we72_ishigami_exact_sobol():
    d = json.loads((BOOK / "data/ch07_full_verified_summary.json").read_text())["we72_ishigami"]
    # PRCC must miss non-monotonic x2, while Sobol S1/ST match analytical exact within 0.05
    assert abs(d["reg"]["prcc"]["x2"]) < 0.08
    for k in ["x1", "x2", "x3"]:
        assert abs(d["sobol"]["first_order"][k] - d["exact_s1"][k]) < 0.05
        assert abs(d["sobol"]["total_order"][k] - d["exact_st"][k]) < 0.05


def test_ch07_we75_factor_fixing_error_bound():
    d = json.loads((BOOK / "data/ch07_full_verified_summary.json").read_text())["we75_fixing"]
    # Fixing fc, As, d keeps beta within 0.12; fixing ALL resistance overstates beta sharply!
    assert abs(d["r4_beta"] - d["full_beta"]) < 0.12
    assert d["r2_beta"] - d["full_beta"] > 0.40
