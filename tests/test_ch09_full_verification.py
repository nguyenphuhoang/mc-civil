"""Verification tests for Chapter 9 (mc_civil 1.4.0 hydrology capstone)."""
import json
from pathlib import Path
import sys
import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "src"))
from mc_civil.hydrology import scs_runoff_depth_mm, manning_capacity_m3s

SUMMARY = json.loads((BOOK / "data" / "ch09_full_verified_summary.json").read_text())

def test_scs_zero_below_ia():
    # CN=80 -> S=63.5 mm -> Ia=12.7 mm
    assert float(scs_runoff_depth_mm(10.0, 80.0)) == 0.0
    assert float(scs_runoff_depth_mm(100.0, 80.0)) > 40.0

def test_compound_surge_increases_risk():
    rows = SUMMARY["we_9_1_compound_corr"]
    assert rows[2]["ead_musd"] > rows[1]["ead_musd"] > rows[0]["ead_musd"]

def test_climate_increases_ead():
    rows = SUMMARY["we_9_2_climate"]
    assert rows[3]["ead_musd"] > rows[2]["ead_musd"] > rows[1]["ead_musd"] > rows[0]["ead_musd"]
    assert [s["n_fail"] for s in rows] == [6757, 20183, 22428, 37982]
    for row in rows:
        assert row["return_yr"] == row["n_samples"]/row["n_fail"]
    assert [round(rows[i]["loss_100yr"],2) for i in (0,1,3)] == [0.,44.35,88.92]

def test_mitigation_bcr_positive():
    rows = SUMMARY["we_9_4_mitigation"]["rows"]
    for row in rows[1:]:
        benefit = rows[0]["pv_ead_musd"] - row["pv_ead_musd"]
        assert abs(row["bcr"] - benefit / row["capex_musd"]) < 1e-10
        assert row["tot_lcc_musd"] == row["capex_musd"] + row["pv_ead_musd"]
    assert rows[1]["bcr"] > 1.0 and rows[3]["bcr"] > 1.0 and rows[1]["bcr"] > rows[2]["bcr"]
