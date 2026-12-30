"""Strict dual-method verification tests for Chapter 6 (Variance Reduction)."""
from __future__ import annotations
import json
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]


def test_ch06_we61_lhs_sobol_dominate_crude():
    d = json.loads((BOOK / "data/ch06_full_verified_summary.json").read_text())["we61_qmc"]
    assert d["rmse_sobol" if "rmse_sobol" in d else "rmse_sob"][-1] < d["rmse_mcs"][-1]
    assert d["rmse_lhs"][-1] < d["rmse_mcs"][-1]


def test_ch06_we62_rc_column_rare_event():
    d = json.loads((BOOK / "data/ch06_full_verified_summary.json").read_text())["we62_rc_col"]
    assert abs(d["is"]["beta"] - d["ce"]["beta"]) < 0.08
    assert abs(d["is"]["beta"] - d["sus"]["beta"]) < 0.25
    assert d["is"]["cov"] < 0.03
    import math
    records = json.loads((BOOK / "data" / "ch06_full_verified_summary.json").read_text())
    for name in ("we62_rc_col", "we63_bimodal", "we65_rc_beam", "we66_footing"):
        trial = records[name]["sus"]
        history = trial["levels"]
        assert sum(z["accepted"] for z in history) == trial["n_accept"]
        assert sum(z["proposed"] for z in history) == trial["n_proposals"]
        assert math.isclose(math.prod(z["p_cond"] for z in history), trial["pf"])
        variance = sum((1-z["p_cond"])*(1+z["gamma"])/z["n_fail"] for z in history)
        assert math.isclose(variance, trial["cov_approx"]**2)
        import statistics
        rep = records[name]["replication"]
        values = [x["pf"] for x in rep["runs"]]
        assert len(values) == 32
        assert math.isclose(statistics.stdev(values)/statistics.mean(values), rep["empirical_cov"])
    assert d["speedup_is"] > 1e5


def test_ch06_we63_bimodal_single_mpp_trap():
    d = json.loads((BOOK / "data/ch06_full_verified_summary.json").read_text())["we63_bimodal"]
    # Single-MPP IS must miss ~50% of exact probability
    assert abs(d["is_single"]["pf"] / d["pf_exact"] - 0.50) < 0.05
    # Mixture IS and Subset Sim must capture BOTH modes
    assert abs(d["pf_mix_is"] / d["pf_exact"] - 1.00) < 0.05
    assert abs(d["sus"]["beta"] - d["beta_exact"]) < 0.20


def test_ch06_we65_rc_beam_vr_agreement():
    d = json.loads((BOOK / "data/ch06_full_verified_summary.json").read_text())["we65_rc_beam"]
    assert abs(d["is"]["beta"] - 3.954) < 0.08
    assert abs(d["ce"]["beta"] - 3.954) < 0.08
    assert abs(d["sus"]["beta"] - 3.954) < 0.20
