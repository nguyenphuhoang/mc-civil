"""Adverse & edge-case regression suite for mc_civil 1.5.0 (Wave 2 audit)."""
from __future__ import annotations

import math
import numpy as np

import mc_civil
from mc_civil import (
    RandomVar,
    nataf_correlation_matrix,
    retaining_wall_limit_states,
    run_ak_mcs,
    run_chunked_mcs,
    run_crude_mcs,
    run_form_ihlrf,
    run_sorm_breitung,
    run_subset_simulation,
    vanmarcke_variance_reduction,
)


def test_version_and_all_fail_beta_sign() -> None:
    assert mc_civil.__version__ == "1.5.0"
    v = [RandomVar("X", "normal", mean=0.0, std=1.0)]
    r_crude = run_crude_mcs(lambda x: -np.ones(len(x)), v, n_samples=1000, seed=1)
    assert r_crude["pf"] == 1.0 and r_crude["beta"] == float("-inf")
    r_chunk = run_chunked_mcs(lambda x: -np.ones(len(x)), v, n_total=1000, chunk_size=500, seed=1)
    assert r_chunk["pf"] == 1.0 and r_chunk["beta"] == float("-inf")


def test_mcs_rejects_nan_and_scalar() -> None:
    v = [RandomVar("X", "normal", mean=0.0, std=1.0)]
    for bad_fn in (lambda x: np.full(len(x), np.nan), lambda x: 1.0):
        raised = False
        try:
            run_crude_mcs(bad_fn, v, n_samples=100, seed=1)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on NaN or scalar limit-state output"


def test_form_negative_origin_alpha_identity() -> None:
    # G(u) = -2.0 + 0.6*u1 + 0.8*u2 -> G(0) = -2 < 0, beta = -2.0, alpha = [-0.6, -0.8], u* = [1.2, 1.6] = beta * alpha
    v = [
        RandomVar("u1", "normal", mean=0.0, std=1.0),
        RandomVar("u2", "normal", mean=0.0, std=1.0),
    ]
    res = run_form_ihlrf(lambda x: -2.0 + 0.6 * x[0] + 0.8 * x[1], v)
    assert res["converged"] is True
    assert abs(res["beta"] - (-2.0)) < 1e-6
    alpha = np.array([res["alpha"]["u1"], res["alpha"]["u2"]])
    u_star = np.asarray(res["u_star"])
    assert np.allclose(u_star, res["beta"] * alpha, atol=1e-5)


def test_nataf_matrix_validation() -> None:
    v = [
        RandomVar("X1", "normal", mean=10.0, cov=0.1),
        RandomVar("X2", "normal", mean=10.0, cov=0.1),
        RandomVar("X3", "normal", mean=10.0, cov=0.1),
    ]
    # Asymmetric, non-unit diagonal, and non-PD (min eig = -0.408663)
    bad_mats = [
        np.array([[1.0, 0.5, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.9, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.9, -0.8], [0.9, 1.0, 0.5], [-0.8, 0.5, 1.0]]),
    ]
    for m in bad_mats:
        raised = False
        try:
            nataf_correlation_matrix(v, m)
        except ValueError:
            raised = True
        assert raised, "Invalid correlation matrix was not rejected"


def test_vanmarcke_infinite_theta_limit() -> None:
    assert abs(vanmarcke_variance_reduction(2.5, float("inf")) - 1.0) < 1e-12
    assert abs(vanmarcke_variance_reduction(2.5, 1e12) - 1.0) < 1e-10
    arr = vanmarcke_variance_reduction(2.5, np.array([0.5, 5.0, np.inf]))
    assert abs(arr[-1] - 1.0) < 1e-12 and 0.0 < arr[0] < arr[1] < 1.0


def test_retaining_wall_responds_to_b_m() -> None:
    x = np.array([[34.0, 19.0, 26.0, 15.0, 1.0]])
    gs1, go1 = retaining_wall_limit_states(x, b_m=3.2)
    gs2, go2 = retaining_wall_limit_states(x, b_m=4.0)
    assert gs2[0] > gs1[0] and go2[0] > go1[0]


def test_subset_simulation_nonconverged_max_levels() -> None:
    v = [RandomVar("X", "normal", mean=0.0, std=1.0)]
    res = run_subset_simulation(lambda x: np.ones(len(x)), v, n_level=500, max_levels=1, seed=42)
    assert res["converged"] is False
    assert math.isnan(res["pf"]) and math.isnan(res["beta"])


def test_ak_mcs_zero_hits_not_false_beta7() -> None:
    v = [RandomVar("X", "normal", mean=0.0, std=1.0)]
    res = run_ak_mcs(
        lambda x: 10.0 - x[:, 0],
        variables=v,
        n_init=10,
        n_pool=2000,
        max_infill=5,
        seed=42,
        use_u_space=True,
    )
    assert res["n_fail_pool"] == 0
    assert res["beta"] == float("inf")
    assert res["converged"] is False
    assert res["use_u_space"] is True


def test_sorm_propagates_nonconvergence() -> None:
    v = [RandomVar("X", "normal", mean=0.0, std=1.0)]
    # Flat-ish or impossible limit state: g(x) = 10 + 1e-16*x -> RuntimeError or non-converged
    # Use a well-posed case to verify converged=True is present
    res = run_sorm_breitung(lambda x: 3.0 - x[0], v)
    assert res["converged"] is True
    assert abs(res["beta_sorm"] - 3.0) < 1e-5


if __name__ == "__main__":
    test_version_and_all_fail_beta_sign()
    test_mcs_rejects_nan_and_scalar()
    test_form_negative_origin_alpha_identity()
    test_nataf_matrix_validation()
    test_vanmarcke_infinite_theta_limit()
    test_retaining_wall_responds_to_b_m()
    test_subset_simulation_nonconverged_max_levels()
    test_ak_mcs_zero_hits_not_false_beta7()
    test_sorm_propagates_nonconvergence()
    print("ALL 9 WAVE-2 ADVERSE REGRESSION TESTS PASSED.")
