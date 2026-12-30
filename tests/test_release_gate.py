"""Adversarial release-gate contract tests for mc_civil 1.5.0 (Round-2 Audit Closure)."""

from __future__ import annotations

import math
import numpy as np

from mc_civil import (
    RandomVar,
    nataf_rho0_pair,
    nataf_correlation_matrix,
    run_form_ihlrf,
    run_sorm_breitung,
    run_crude_mcs,
    run_chunked_mcs,
    check_aci318_flexure,
    vanmarcke_variance_reduction,
    retaining_wall_limit_states,
    run_subset_simulation,
    run_cross_entropy_is,
    run_ak_mcs,
    peak_discharge_m3s,
)


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")


def test_pair_infeasible_extreme_cv():
    rv_n = RandomVar("N", "normal", 10.0, std=1.0)
    rv_ln = RandomVar("LN", "lognormal", 10.0, std=30.0)  # COV = 3.0
    _assert_raises(ValueError, nataf_rho0_pair, rv_n, rv_ln, 0.90)


def test_matrix_tolerance():
    rvs = [RandomVar("X1", "normal", 0.0, std=1.0), RandomVar("X2", "normal", 0.0, std=1.0)]
    bad_diag = np.array([[0.999995, 0.6], [0.6, 1.0]])
    _assert_raises(ValueError, nataf_correlation_matrix, rvs, bad_diag)
    bad_asym = np.array([[1.0, 0.600000], [0.600004, 1.0]])
    _assert_raises(ValueError, nataf_correlation_matrix, rvs, bad_asym)


def test_crude_inf():
    rvs = [RandomVar("X", "normal", 0.0, std=1.0)]
    _assert_raises(ValueError, run_crude_mcs, lambda x: np.full(x.shape[0], np.inf), rvs, n_samples=100, seed=1)
    _assert_raises(ValueError, run_chunked_mcs, lambda x: np.full(x.shape[0], np.inf), rvs, n_total=100, chunk_size=50, seed=1)


def test_form_multi_output():
    rvs = [RandomVar("X1", "normal", 0.0, std=1.0), RandomVar("X2", "normal", 0.0, std=1.0)]
    _assert_raises(ValueError, run_form_ihlrf, lambda x: np.array([3.0 - x[0], -1.0 - x[1]]), rvs)


def test_sorm_invalid_curvature():
    rvs = [RandomVar("U1", "normal", 0.0, std=1.0), RandomVar("U2", "normal", 0.0, std=1.0)]
    res = run_sorm_breitung(lambda x: 3.0 - x[1] - 0.40 * x[0] ** 2, rvs)
    assert res["converged"] is False
    assert res["breitung_valid"] is False
    assert math.isnan(res["pf_sorm"])
    assert math.isnan(res["beta_sorm"])


def test_sorm_probability_range():
    rvs = [RandomVar(f"U{i}", "normal", 0.0, std=1.0) for i in range(1, 5)]
    res = run_sorm_breitung(lambda x: 1.0 - x[0] - 0.49 * (x[1] ** 2 + x[2] ** 2 + x[3] ** 2), rvs)
    assert res["converged"] is False
    assert res["breitung_valid"] is False
    assert math.isnan(res["pf_sorm"])
    assert math.isnan(res["beta_sorm"])


def test_wall_impossible():
    x = np.array([[32.0, 18.5, 22.0, 15.0, 1.0]])
    _assert_raises(ValueError, retaining_wall_limit_states, x, h_m=5.0, b_m=1.0, b_toe_m=0.8, t_stem_m=0.4)


def test_unyielded():
    _assert_raises(
        ValueError,
        check_aci318_flexure,
        b_mm=300.0, d_mm=540.0, as_mm2=6000.0, fc_mpa=28.0, fy_mpa=420.0, m_d_knm=120.0, m_l_knm=95.0,
    )
    res_exact = check_aci318_flexure(
        b_mm=300.0, d_mm=540.0, as_mm2=6000.0, fc_mpa=28.0, fy_mpa=420.0,
        m_d_knm=120.0, m_l_knm=95.0, allow_unyielded=True,
    )
    assert res_exact["eps_t"] < 420.0 / 200_000.0
    assert res_exact["phi"] == 0.65


def test_sus_fraction():
    rvs = [RandomVar("U", "normal", 0.0, std=1.0)]
    res = run_subset_simulation(lambda x: 5.0 - x[:, 0], rvs, n_level=100, p0=0.30, seed=42, max_levels=2)
    assert math.isclose(res["levels"][0]["p_cond"], 30.0 / 90.0, rel_tol=1e-9)


def test_ak_supplied_lognormal_pool():
    rvs = [RandomVar("R", "lognormal", 10.0, std=2.0), RandomVar("S", "lognormal", 5.0, std=1.0)]
    rng = np.random.default_rng(7)
    x_pool = np.column_stack([rv.sample(200, rng) for rv in rvs])
    _assert_raises(
        ValueError,
        run_ak_mcs,
        lambda x: x[:, 0] - x[:, 1],
        X_pool=x_pool,
        use_u_space=True,
        n_init=8,
        max_infill=2,
    )


def test_slope_bounded():
    rv_s = RandomVar("S", "normal", 0.002, std=0.0002, bounds=(0.001, 0.004))
    assert 0.001 <= float(rv_s.u_to_x(-7.0)) <= 0.004
    assert 0.001 <= float(rv_s.u_to_x(7.0)) <= 0.004


def test_ce_small_budget():
    rvs = [RandomVar("U", "normal", 0.0, std=1.0)]
    _assert_raises(ValueError, run_cross_entropy_is, lambda x: 3.0 - x[:, 0], rvs, n_iter_samples=10, n_final=100, seed=1)
    _assert_raises(ValueError, run_cross_entropy_is, lambda x: 3.0 - x[:, 0], rvs, n_iter_samples=19, n_final=100, seed=1)
    res20 = run_cross_entropy_is(lambda x: 2.0 - x[:, 0], rvs, n_iter_samples=20, n_final=200, seed=1, max_iters=2)
    assert math.isfinite(res20["pf"])


def test_boundary_and_contract_sanity():
    assert math.isclose(vanmarcke_variance_reduction(2.5, float("inf")), 1.0, rel_tol=1e-12)
    assert math.isclose(vanmarcke_variance_reduction(2.5, 1e6), 1.0, rel_tol=1e-5)
    q6 = peak_discharge_m3s(np.array([185.0]), np.array([84.0]))
    assert np.all(np.isfinite(q6))


def test_readme_version_matches_package():
    from pathlib import Path
    import mc_civil
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    first_line = readme.splitlines()[0]
    assert f"v{mc_civil.__version__}" in first_line, f"README header {first_line!r} != v{mc_civil.__version__}"


def test_nataf_high_normal_pair_spd():
    rvs = [RandomVar("X1", "normal", 0.0, std=1.0), RandomVar("X2", "normal", 0.0, std=1.0)]
    corr = np.array([[1.0, 0.9995], [0.9995, 1.0]])
    ru = nataf_correlation_matrix(rvs, corr)
    assert math.isclose(ru[0, 1], 0.9995, rel_tol=1e-12)
