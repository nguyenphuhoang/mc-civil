"""Geotechnical reliability mechanics (Eurocode 7 Annex D, SLS, Infinite Slope, Vanmarcke)."""
from __future__ import annotations

import numpy as np


def ec7_bearing_factors(phi_deg: np.ndarray, b_m: float = 2.5, l_m: float = 2.5) -> dict[str, np.ndarray]:
    """Vectorized Eurocode 7 (EN 1997-1 Annex D) bearing capacity and shape factors."""
    phi = np.deg2rad(np.clip(np.asarray(phi_deg, dtype=float), 1.0, 55.0))
    tan_phi = np.tan(phi)
    sin_phi = np.sin(phi)

    nq = np.exp(np.pi * tan_phi) * (np.tan(0.25 * np.pi + 0.5 * phi) ** 2)
    nc = (nq - 1.0) / tan_phi
    ng = 2.0 * (nq - 1.0) * tan_phi

    bl = b_m / l_m
    sq = 1.0 + bl * sin_phi
    sc = (sq * nq - 1.0) / (nq - 1.0)
    sg = np.maximum(1.0 - 0.3 * bl, 0.7)
    return {"Nq": nq, "Nc": nc, "Ng": ng, "sq": sq, "sc": sc, "sg": sg}


def shallow_foundation_qu_kpa(
    c_kpa: np.ndarray,
    phi_deg: np.ndarray,
    gamma_knm3: np.ndarray,
    b_m: float = 2.5,
    l_m: float = 2.5,
    df_m: float = 1.5,
) -> np.ndarray:
    """Vectorized EN 1997-1 Annex D drained ultimate bearing stress ``q_ult`` (kPa)."""
    f = ec7_bearing_factors(phi_deg, b_m=b_m, l_m=l_m)
    q_over = np.asarray(gamma_knm3, dtype=float) * df_m
    qu = (
        np.asarray(c_kpa, dtype=float) * f["Nc"] * f["sc"]
        + q_over * f["Nq"] * f["sq"]
        + 0.5 * np.asarray(gamma_knm3, dtype=float) * b_m * f["Ng"] * f["sg"]
    )
    return qu


def shallow_foundation_bearing_limit_state(
    x: np.ndarray,
    b_m: float = 2.5,
    l_m: float = 2.5,
    df_m: float = 1.5,
) -> np.ndarray:
    """Vectorized 6-RV shallow foundation bearing limit state ``g = R_ult - (V_D + V_L)`` (kN).

    Columns of ``x``: ``[c_kPa, phi_deg, gamma_kNm3, theta_R, VD_kN, VL_kN]``.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    qu = shallow_foundation_qu_kpa(arr[:, 0], arr[:, 1], arr[:, 2], b_m=b_m, l_m=l_m, df_m=df_m)
    r_ult = arr[:, 3] * qu * (b_m * l_m)
    g = r_ult - (arr[:, 4] + arr[:, 5])
    return g if np.asarray(x).ndim == 2 else float(g[0])


def shallow_foundation_settlement_limit_state(
    x: np.ndarray,
    b_m: float = 2.5,
    l_m: float = 2.5,
    nu: float = 0.30,
    i_s: float = 0.88,
    s_allow_mm: float = 25.0,
) -> np.ndarray:
    """Vectorized 4-RV elastic settlement SLS limit state ``g = s_allow - s_calc`` (mm).

    Columns of ``x``: ``[Es_MPa, theta_s, VD_kN, VL_kN]``.
    ``s_calc (mm) = theta_s * (q_kPa * B_m * (1 - nu^2) * I_s) / Es_MPa`` (since kPa/MPa * m = mm).
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    es_mpa = np.maximum(arr[:, 0], 1.0)
    theta_s = arr[:, 1]
    q_kpa = (arr[:, 2] + arr[:, 3]) / (b_m * l_m)
    s_mm = theta_s * q_kpa * b_m * (1.0 - nu**2) * i_s / es_mpa
    g = s_allow_mm - s_mm
    return g if np.asarray(x).ndim == 2 else float(g[0])


def infinite_slope_water_limit_state(
    x: np.ndarray,
    alpha_deg: float = 28.0,
    z_m: float = 4.0,
    gamma_w: float = 9.81,
) -> np.ndarray:
    """Vectorized 4-RV infinite slope limit state with groundwater ratio ``m = h_w / z``.

    Columns of ``x``: ``[c_kPa, phi_deg, gamma_kNm3, m_water]``.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    c_p = arr[:, 0]
    phi = np.deg2rad(arr[:, 1])
    gam = arr[:, 2]
    m_w = np.clip(arr[:, 3], 0.0, 1.0)
    a = np.deg2rad(alpha_deg)
    tau_r = c_p + (gam - m_w * gamma_w) * z_m * (np.cos(a) ** 2) * np.tan(phi)
    tau_d = gam * z_m * np.sin(a) * np.cos(a)
    g = tau_r - tau_d
    return g if np.asarray(x).ndim == 2 else float(g[0])


def vanmarcke_variance_reduction(length_m: np.ndarray | float, theta_m: np.ndarray | float) -> np.ndarray | float:
    """Vanmarcke (1983) 1D spatial averaging variance reduction factor ``Gamma^2(L/theta)``
    for exponential autocorrelation ``rho(tau) = exp(-2|tau|/theta)``.

    Uses a 4-term Taylor expansion for small ``r = L / theta < 1e-3`` (including
    the exact homogeneous limit ``theta = inf -> r = 0 -> Gamma^2 = 1.0``) to
    prevent catastrophic floating-point cancellation.
    """
    l_arr, th_arr = np.broadcast_arrays(np.asarray(length_m, dtype=float), np.asarray(theta_m, dtype=float))
    if np.any(l_arr < 0.0) or np.any(th_arr <= 0.0):
        raise ValueError("length_m must be >= 0 and theta_m must be > 0.")
    r = np.where(np.isinf(th_arr), 0.0, l_arr / th_arr)
    small = r < 1e-3
    r_safe = np.where(small, 1.0, r)
    exact_expr = (1.0 / (2.0 * r_safe**2)) * (2.0 * r_safe - 1.0 + np.exp(-2.0 * r_safe))
    taylor_expr = 1.0 - (2.0 / 3.0) * r + (1.0 / 3.0) * (r**2) - (2.0 / 15.0) * (r**3)
    gamma2 = np.where(small, taylor_expr, exact_expr)
    return float(gamma2) if np.ndim(length_m) == 0 and np.ndim(theta_m) == 0 else gamma2


def retaining_wall_limit_states(
    x: np.ndarray,
    h_m: float = 5.0,
    b_m: float = 3.2,
    w_conc_kn_m: float = 135.0,
    x_conc_m: float = 1.35,
    b_toe_m: float = 0.8,
    t_stem_m: float = 0.4,
    t_base_m: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 5-RV cantilever retaining wall Sliding & Overturning limit states (per m run).

    Columns of ``x``: ``[phi_back_deg, gamma_back_kNm3, delta_base_deg, q_surcharge_kPa, theta_a]``.
    Uses Rankine active earth pressure ``K_a = tan^2(45 - phi'/2)`` with surcharge ``q``.
    Heel width ``b_heel = b_m - b_toe_m - t_stem_m`` and backfill height
    ``h_soil = h_m - t_base_m`` must both be strictly positive (raises ``ValueError``
    otherwise), with lever arm ``x_heel = b_toe_m + t_stem_m + 0.5 * b_heel``.
    Returns ``(g_slide_kN, g_overturn_kNm)``.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    phi_b = np.deg2rad(np.clip(arr[:, 0], 15.0, 48.0))
    gam_b = arr[:, 1]
    delta = np.deg2rad(np.clip(arr[:, 2], 10.0, 42.0))
    q_sur = np.maximum(arr[:, 3], 0.0)
    th_a = arr[:, 4]

    b_heel = float(b_m) - float(b_toe_m) - float(t_stem_m)
    h_soil = float(h_m) - float(t_base_m)
    if float(b_m) <= 0.0 or float(h_m) <= 0.0 or b_heel <= 0.0 or h_soil <= 0.0:
        raise ValueError(
            f"Impossible retaining-wall geometry: b_m={b_m}, h_m={h_m}, "
            f"b_heel={b_heel:.4f}, h_soil={h_soil:.4f} (all must be > 0)."
        )
    area_soil = b_heel * h_soil
    x_heel = float(b_toe_m) + float(t_stem_m) + 0.5 * b_heel

    ka = np.tan(0.25 * np.pi - 0.5 * phi_b) ** 2
    w_soil = gam_b * area_soil
    w_sur = q_sur * b_heel
    v_total = w_conc_kn_m + w_soil + w_sur

    pa_soil = th_a * 0.5 * ka * gam_b * (h_m ** 2)
    pa_sur = th_a * ka * q_sur * h_m
    h_drive = pa_soil + pa_sur

    # Mode 1: Base sliding
    r_slide = v_total * np.tan(delta)
    g_slide = r_slide - h_drive

    # Mode 2: Toe overturning moment
    m_res = w_conc_kn_m * x_conc_m + w_soil * x_heel + w_sur * x_heel
    m_ovt = pa_soil * (h_m / 3.0) + pa_sur * (0.5 * h_m)
    g_ovt = m_res - m_ovt

    if np.asarray(x).ndim == 1:
        return float(g_slide[0]), float(g_ovt[0])
    return g_slide, g_ovt
