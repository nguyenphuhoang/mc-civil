"""Strict unit & dual-method verification suite for Chapter 1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import ch01_worked_example as ch01
import numpy as np
from scipy import stats


def test_we11_normal_and_lognormal_vs_mcs() -> None:
    ana_a = ch01.analytical_normal_rs(300.0, 0.05, 200.0, 0.10)
    assert abs(ana_a["beta"] - 4.0) < 1e-12
    ana_b = ch01.analytical_normal_rs(300.0, 0.20, 200.0, 0.25)
    assert ana_b["pf"] / ana_a["pf"] > 3000.0

    ana_c = ch01.analytical_lognormal_rs(300.0, 0.10, 200.0, 0.20)
    vars_c = [
        ch01.RandomVar("R", "lognormal", mean=300.0, cov=0.10),
        ch01.RandomVar("S", "lognormal", mean=200.0, cov=0.20),
    ]
    mcs_c = ch01.run_crude_mcs(ch01.rs_limit_state, vars_c, n_samples=500_000, seed=101)
    assert abs(mcs_c["pf"] - ana_c["pf"]) < 3.5 * mcs_c["se"]


def test_we12_calibration_strict_wilson_containment() -> None:
    cal = ch01.calibrate_fs_for_target_beta(mu_s=200.0, cov_s=0.15, cov_r=0.10, beta_target=3.80)
    assert abs(cal["beta_exact"] - 3.80) < 1e-4
    lo, hi = cal["mcs_10M"]["ci_95_wilson"]
    assert lo <= cal["pf_exact"] <= hi, f"{cal['pf_exact']} outside [{lo}, {hi}]"


def test_we13_pi_convergence_rate() -> None:
    n_grid = np.array([100, 1_000, 10_000, 100_000])
    res = ch01.run_pi_convergence_study(n_grid, n_reps=40, base_seed=999)
    assert -0.58 < res["empirical_slope"] < -0.42


def test_wilson_zero_failure_table() -> None:
    lo, hi = ch01.wilson_ci(0, 10_000)
    assert abs(lo) < 1e-12
    assert abs(hi - 3.840e-4) < 2e-6
    assert abs(-stats.norm.ppf(hi) - 3.36) < 0.01


def test_ch01_exercises() -> None:
    ex = ch01.solve_ch01_exercises()
    assert abs(ex["ex1"]["beta_check"] - 3.80) < 1e-9
    assert ex["ex2"]["n_req_pi"] == 2_696_767
    assert abs(ex["ex3"]["beta_exact"] - ex["ex3"]["beta_mcs"]) < 0.03


if __name__ == "__main__":
    test_we11_normal_and_lognormal_vs_mcs()
    test_we12_calibration_strict_wilson_containment()
    test_we13_pi_convergence_rate()
    test_wilson_zero_failure_table()
    test_ch01_exercises()
    print("ALL 5 STRICT CHAPTER 1 VERIFICATION TESTS PASSED.")
