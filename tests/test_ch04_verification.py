"""Unit & verification suite for mc_civil (run with pytest or python3)."""

from __future__ import annotations

import numpy as np

from mc_civil import (
    RandomVar,
    check_aci318_flexure,
    check_ec2_flexure,
    compare_mcs_vs_lhs,
    rc_beam_limit_state,
    run_crude_mcs,
    run_form_ihlrf,
    run_lhs_single,
    sample_gaussian_copula,
    wilson_ci,
)


def test_deterministic_aci_and_ec2() -> None:
    aci = check_aci318_flexure(300.0, 500.0, 1570.8, 30.0, 420.0, 135.0, 67.5)
    assert abs(aci["Mn_kNm"] - 301.42) < 0.05
    assert abs(aci["phiMn_kNm"] - 271.28) < 0.05
    assert aci["is_tension_controlled"] is True
    assert abs(aci["eps_tc_limit"] - 0.0051) < 1e-6

    ec2 = check_ec2_flexure(300.0, 500.0, 1570.8, 30.0, 420.0, 135.0, 67.5)
    assert abs(ec2["MRd_kNm"] - 259.42) < 0.05
    assert abs(ec2["MEd_kNm"] - 283.50) < 0.05


def test_random_var_moments_and_copula() -> None:
    rng = np.random.default_rng(12345)
    for dist in ("normal", "lognormal", "gumbel"):
        rv = RandomVar("X", dist, mean=100.0, cov=0.15)
        s = rv.sample(200_000, rng)
        assert abs(np.mean(s) - 100.0) < 0.6
        assert abs(np.std(s) - 15.0) < 0.6

    # Gaussian copula preserves negative correlation (e.g., soil c' - phi)
    rv_c = RandomVar("c", "lognormal", mean=20.0, cov=0.25)
    rv_phi = RandomVar("phi", "normal", mean=30.0, cov=0.10)
    corr = np.array([[1.0, -0.5], [-0.5, 1.0]])
    samp = sample_gaussian_copula([rv_c, rv_phi], corr, 100_000, rng)
    emp_r = float(np.corrcoef(samp[:, 0], samp[:, 1])[0, 1])
    assert -0.55 < emp_r < -0.42


def test_wilson_ci_zero_failure_safe() -> None:
    lo, hi = wilson_ci(0, 1000)
    assert abs(lo) < 1e-12 and hi > 0.003


def test_form_mcs_lhs_pipeline() -> None:
    vars_7 = [
        RandomVar("f'_c", "lognormal", mean=1.235 * 30.0, cov=0.145),
        RandomVar("f_y", "lognormal", mean=1.145 * 420.0, cov=0.05),
        RandomVar("A_s", "normal", mean=1570.8, cov=0.02),
        RandomVar("d", "normal", mean=500.0, std=5.0),
        RandomVar("theta_R", "lognormal", mean=1.02, cov=0.06),
        RandomVar("M_D", "normal", mean=1.05 * 135.0, cov=0.10),
        RandomVar("M_L", "gumbel", mean=1.00 * 67.5, cov=0.18),
    ]
    form_res = run_form_ihlrf(rc_beam_limit_state, vars_7)
    assert form_res["converged"] is True
    assert 4.0 < form_res["beta"] < 4.4

    mcs = run_crude_mcs(rc_beam_limit_state, vars_7, n_samples=200_000, seed=42)
    assert mcs["ci_95_wilson"][1] > mcs["ci_95_wilson"][0]

    lhs_pf = run_lhs_single(rc_beam_limit_state, vars_7, 50_000, np.random.default_rng(7))
    assert 0.0 <= lhs_pf < 1e-3

    comp = compare_mcs_vs_lhs(rc_beam_limit_state, vars_7, n_samples=20_000, n_reps=5)
    assert comp["n_reps"] == 5


if __name__ == "__main__":
    test_deterministic_aci_and_ec2()
    test_random_var_moments_and_copula()
    test_wilson_ci_zero_failure_safe()
    test_form_mcs_lhs_pipeline()
    print("ALL 4 VERIFICATION TESTS PASSED.")
