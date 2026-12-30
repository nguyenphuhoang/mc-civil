"""Urban flood risk, SCS-CN runoff, Manning channel capacity, and Expected Annual
Damage (EAD) helpers for mc_civil 1.4.0 (Chapter 9 Capstone).

Anchor sources:
- USDA NRCS (2004). National Engineering Handbook, Part 630, Ch. 9-10 (SCS-CN).
- Chow, V. T., Maidment, D. R., & Mays, L. W. (1988). Applied Hydrology. McGraw-Hill.
- FEMA / USACE (1996). Risk-Based Analysis for Flood Damage Reduction Studies (EAD).
"""
from __future__ import annotations

import numpy as np


def scs_runoff_depth_mm(p_mm: np.ndarray | float, cn: np.ndarray | float) -> np.ndarray:
    """Compute effective runoff depth Q (mm) using the SCS-CN equation."""
    p = np.asarray(p_mm, dtype=float)
    c = np.clip(np.asarray(cn, dtype=float), 30.0, 99.5)
    s_mm = 25400.0 / c - 254.0
    ia = 0.2 * s_mm
    eff = np.maximum(p - ia, 0.0)
    return np.where(p > ia, (eff ** 2) / (p + 0.8 * s_mm), 0.0)


def peak_discharge_m3s(
    p_mm: np.ndarray | float,
    cn: np.ndarray | float,
    area_km2: float = 6.0,
    tc_hr: float = 2.0,
) -> np.ndarray:
    """SCS triangular unit hydrograph peak discharge (m^3/s)."""
    q_mm = scs_runoff_depth_mm(p_mm, cn)
    tp_hr = 0.6 * tc_hr + 0.5 * 2.0  # effective duration D = 2 hr storm core
    return 0.208 * area_km2 * q_mm / tp_hr


def manning_capacity_m3s(
    b_m: float,
    h_m: float,
    n_mann: np.ndarray | float,
    slope: np.ndarray | float,
    z_side: float = 1.5,
) -> np.ndarray:
    """Full-bank trapezoidal drainage channel capacity (m^3/s) via Manning's equation."""
    n = np.maximum(np.asarray(n_mann, dtype=float), 1e-4)
    s0 = np.maximum(np.asarray(slope, dtype=float), 1e-6)
    area = (b_m + z_side * h_m) * h_m
    wp = b_m + 2.0 * h_m * np.sqrt(1.0 + z_side ** 2)
    rh = area / wp
    return (1.0 / n) * area * (rh ** (2.0 / 3.0)) * np.sqrt(s0)


def urban_flood_limit_state(
    X: np.ndarray,
    b_m: float = 10.0,
    h_m: float = 4.0,
    area_km2: float = 6.0,
    tc_hr: float = 2.0,
    cn_shift: float = 0.0,
    p_scale: float = 1.0,
) -> np.ndarray:
    """6-RV urban flood limit state: g(x) = Q_cap - (Q_peak + Q_tide_eq) (m^3/s).

    Columns of X: [P_24h (mm), CN, n_mann, S_0, theta_Q, Q_tide (m^3/s)]
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    p_24 = X[:, 0] * p_scale
    cn = np.clip(X[:, 1] + cn_shift, 40.0, 99.0)
    n_mann = X[:, 2]
    slope = X[:, 3]
    theta_q = X[:, 4]
    q_tide = X[:, 5]

    q_cap = manning_capacity_m3s(b_m=b_m, h_m=h_m, n_mann=n_mann, slope=slope)
    q_pk = theta_q * peak_discharge_m3s(p_24, cn, area_km2=area_km2, tc_hr=tc_hr)
    return q_cap - (q_pk + q_tide)


def flood_damage_musd(overflow_m3s: np.ndarray) -> np.ndarray:
    """Illustrative urban flood damage curve ($M) vs. excess discharge (m^3/s)."""
    ov = np.maximum(np.asarray(overflow_m3s, dtype=float), 0.0)
    return np.where(ov > 0.0, 2.40 * (ov ** 0.95), 0.0)
