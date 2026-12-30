"""Inputs for selected printed examples. See LISTINGS.md at the repository root."""
import numpy as np
from mc_civil import (
    RandomVar, run_chunked_mcs, shallow_foundation_bearing_limit_state,
    shallow_foundation_settlement_limit_state,
)
from scripts.rebuild_ak import beam as rc_vars, soil as foot_vars

# Example 3.1. Order: plastic modulus, yield stress, model factor, dead and live moments.
variables = [
    RandomVar("Zp", "normal", 1.20e-3, cov=.04),
    RandomVar("fy", "lognormal", 275., cov=.07),
    RandomVar("theta_M", "lognormal", 1.02, cov=.05),
    RandomVar("MD", "normal", 110., cov=.10),
    RandomVar("ML", "gumbel", 95., cov=.25),
]


def g_func(x):
    a = np.atleast_2d(x)
    return 1e3 * a[:, 0] * a[:, 1] * a[:, 2] - (a[:, 3] + a[:, 4])


# Shared footing inputs in the order used by scripts/rebuild_wall.py.
sys_vars = foot_vars + [
    RandomVar("Es", "lognormal", 55., cov=.30),
    RandomVar("theta_s", "lognormal", 1., cov=.15),
]


def g_uls_8(x, b_m=2.5):
    return shallow_foundation_bearing_limit_state(np.atleast_2d(x)[:, :6], b_m=b_m, l_m=b_m)


def g_sls_8(x, b_m=2.5, s_allow=25.):
    a = np.atleast_2d(x)[:, [6, 7, 4, 5]]
    return shallow_foundation_settlement_limit_state(a, b_m=b_m, l_m=b_m, s_allow_mm=s_allow)


wall_vars = [
    RandomVar("phi", "beta", 32., cov=.10, bounds=(20., 45.)),
    foot_vars[2],
    RandomVar("delta", "beta", 26., cov=.12, bounds=(15., 38.)),
    RandomVar("q", "gumbel", 15., cov=.25),
    RandomVar("theta", "lognormal", 1., cov=.10),
]
R_w = np.eye(5)
R_w[0, 2] = R_w[2, 0] = .50

