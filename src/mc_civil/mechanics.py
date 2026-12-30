"""Deterministic and stochastic structural mechanics limit-state models (SI)."""

from __future__ import annotations

import numpy as np


def check_aci318_flexure(
    b_mm: float,
    d_mm: float,
    as_mm2: float,
    fc_mpa: float,
    fy_mpa: float,
    m_d_knm: float,
    m_l_knm: float,
    es_mpa: float = 200_000.0,
    allow_unyielded: bool = False,
) -> dict[str, float | bool]:
    """Deterministic ACI 318-19 flexural capacity check (strict SI units).

    Handles tension-controlled, transition, and compression-controlled zones
    per ACI 318-19 Table 21.2.2 (``eps_ty = fy / Es``; tension-controlled
    threshold ``eps_t >= eps_ty + 0.003``).
    """
    a_mm = (as_mm2 * fy_mpa) / (0.85 * fc_mpa * b_mm)
    beta1 = float(np.clip(0.85 - 0.05 * (fc_mpa - 28.0) / 7.0, 0.65, 0.85))
    c_mm = a_mm / beta1
    eps_t = 0.003 * (d_mm - c_mm) / c_mm
    eps_ty = fy_mpa / es_mpa
    eps_tc = eps_ty + 0.003

    steel_yielded = bool(eps_t >= eps_ty)
    fs_mpa = fy_mpa
    if not steel_yielded:
        if not allow_unyielded:
            raise ValueError(
                f"Tension steel does not yield (eps_t={eps_t:.5f} < eps_ty={eps_ty:.5f}); "
                "yielded-steel rectangular stress-block formula is invalid. "
                "Pass allow_unyielded=True to solve exact strain-compatibility equilibrium."
            )
        # Solve exact quadratic equilibrium: 0.85*fc*b*beta1*c^2 + As*Es*0.003*c - As*Es*0.003*d = 0
        qa = 0.85 * fc_mpa * b_mm * beta1
        qb = as_mm2 * es_mpa * 0.003
        qc = -as_mm2 * es_mpa * 0.003 * d_mm
        c_mm = (-qb + float(np.sqrt(qb * qb - 4.0 * qa * qc))) / (2.0 * qa)
        a_mm = beta1 * c_mm
        eps_t = 0.003 * (d_mm - c_mm) / c_mm
        fs_mpa = es_mpa * eps_t

    if eps_t >= eps_tc:
        phi = 0.90
        is_tc = True
    elif eps_t <= eps_ty:
        phi = 0.65
        is_tc = False
    else:
        phi = 0.65 + 0.25 * (eps_t - eps_ty) / 0.003
        is_tc = False

    mn_knm = as_mm2 * fs_mpa * (d_mm - 0.5 * a_mm) / 1e6
    phi_mn_knm = phi * mn_knm
    mu_knm = 1.2 * m_d_knm + 1.6 * m_l_knm
    fs_nom = mn_knm / (m_d_knm + m_l_knm)
    return {
        "a_mm": a_mm,
        "beta1": beta1,
        "c_mm": c_mm,
        "eps_t": eps_t,
        "eps_tc_limit": eps_tc,
        "is_tension_controlled": is_tc,
        "phi": phi,
        "Mn_kNm": mn_knm,
        "phiMn_kNm": phi_mn_knm,
        "Mu_kNm": mu_knm,
        "utilization_pct": 100.0 * mu_knm / phi_mn_knm,
        "FS_nom": fs_nom,
    }


def check_ec2_flexure(
    b_mm: float,
    d_mm: float,
    as_mm2: float,
    fck_mpa: float,
    fyk_mpa: float,
    m_g_knm: float,
    m_q_knm: float,
    alpha_cc: float = 1.0,
    gamma_c: float = 1.5,
    gamma_s: float = 1.15,
) -> dict[str, float]:
    """Deterministic Eurocode 2 (EN 1992-1-1) & EN 1990 flexural check (SI)."""
    fcd = alpha_cc * fck_mpa / gamma_c
    fyd = fyk_mpa / gamma_s
    lam = 0.80  # valid for fck <= 50 MPa
    x_mm = (as_mm2 * fyd) / (lam * fcd * b_mm)
    m_rd_knm = as_mm2 * fyd * (d_mm - 0.5 * lam * x_mm) / 1e6
    m_ed_knm = 1.35 * m_g_knm + 1.50 * m_q_knm
    return {
        "fcd_MPa": fcd,
        "fyd_MPa": fyd,
        "x_over_d": x_mm / d_mm,
        "MRd_kNm": m_rd_knm,
        "MEd_kNm": m_ed_knm,
        "utilization_pct": 100.0 * m_ed_knm / m_rd_knm,
    }


def rc_beam_limit_state(
    x: np.ndarray,
    b_mm: float = 300.0,
    es_mpa: float = 200_000.0,
    allow_unyielded: bool = True,
) -> np.ndarray:
    """Vectorized 7-RV RC beam flexural limit-state function ``g(X) = R - S``.

    Columns of ``x`` (shape ``(N, 7)``):
    ``[fc_MPa, fy_MPa, As_mm2, d_mm, theta_R, MD_kNm, ML_kNm]``.
    Checks tension steel yielding per realization; when ``eps_t < eps_ty``,
    solves exact quadratic strain-compatibility equilibrium (or raises
    ``ValueError`` when ``allow_unyielded=False``).
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    fc = arr[:, 0]
    fy = arr[:, 1]
    area_s = arr[:, 2]
    d_eff = arr[:, 3]
    theta_r = arr[:, 4]
    m_d = arr[:, 5]
    m_l = arr[:, 6]

    a_mm = (area_s * fy) / (0.85 * fc * b_mm)
    beta1 = np.clip(0.85 - 0.05 * (fc - 28.0) / 7.0, 0.65, 0.85)
    c_mm = a_mm / beta1
    eps_t = 0.003 * (d_eff - c_mm) / c_mm
    eps_ty = fy / es_mpa
    unyielded = eps_t < eps_ty
    fs_mpa = fy.copy()
    if np.any(unyielded):
        if not allow_unyielded:
            raise ValueError(
                f"Tension steel unyielded in {int(np.sum(unyielded))} realization(s); "
                "set allow_unyielded=True to solve exact strain-compatibility equilibrium."
            )
        qa = 0.85 * fc[unyielded] * b_mm * beta1[unyielded]
        qb = area_s[unyielded] * es_mpa * 0.003
        qc = -area_s[unyielded] * es_mpa * 0.003 * d_eff[unyielded]
        c_u = (-qb + np.sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa)
        a_u = beta1[unyielded] * c_u
        eps_u = 0.003 * (d_eff[unyielded] - c_u) / c_u
        a_mm = a_mm.copy()
        a_mm[unyielded] = a_u
        fs_mpa[unyielded] = es_mpa * eps_u

    m_r_knm = theta_r * area_s * fs_mpa * (d_eff - 0.5 * a_mm) / 1e6
    g = m_r_knm - (m_d + m_l)
    return g if np.asarray(x).ndim == 2 else float(g[0])


def rc_beam_shear_limit_state(
    x: np.ndarray,
    b_mm: float = 300.0,
    av_mm2: float = 157.08,
    s_mm: float = 200.0,
) -> np.ndarray:
    """Vectorized ACI 318-19 simplified RC beam shear limit-state ``g = V_R - V_S`` (kN).

    Columns of ``x`` (shape ``(N, 6)``):
    ``[fc_MPa, fyt_MPa, d_mm, theta_V, VD_kN, VL_kN]``.
    Uses SI ACI 318-19 Eq. 22.5.5.1: ``V_c = 0.17 * sqrt(f'_c) * b_w * d`` (N -> kN)
    and ``V_s = A_v * f_yt * d / s`` (N -> kN).
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    fc = np.maximum(arr[:, 0], 1.0)
    fyt = arr[:, 1]
    d_eff = arr[:, 2]
    theta_v = arr[:, 3]
    v_d = arr[:, 4]
    v_l = arr[:, 5]

    vc_kn = 0.17 * np.sqrt(fc) * b_mm * d_eff / 1e3
    vs_kn = av_mm2 * fyt * d_eff / (s_mm * 1e3)
    g = theta_v * (vc_kn + vs_kn) - (v_d + v_l)
    return g if np.asarray(x).ndim == 2 else float(g[0])


def aisc_column_fcr_mpa(fy_mpa: np.ndarray, e_mpa: np.ndarray, kl_r: float) -> np.ndarray:
    """Vectorized AISC 360-22 Chapter E critical buckling stress ``F_cr`` (MPa)."""
    fy = np.asarray(fy_mpa, dtype=float)
    es = np.asarray(e_mpa, dtype=float)
    fe = (np.pi**2) * es / (kl_r**2)
    ratio = fy / fe
    # Transition at KL/r = 4.71 * sqrt(E/Fy) <=> Fy/Fe = 2.25
    inelastic = (0.658**ratio) * fy
    elastic = 0.877 * fe
    return np.where(ratio <= 2.25, inelastic, elastic)


def steel_column_limit_state(
    x: np.ndarray,
    kl_r: float,
) -> np.ndarray:
    """Vectorized 6-RV steel column buckling limit-state ``g = P_R - (P_D + P_L)`` (kN).

    Columns of ``x`` (shape ``(N, 6)``):
    ``[fy_MPa, E_MPa, Ag_mm2, theta_R, PD_kN, PL_kN]``.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    fy = arr[:, 0]
    es = arr[:, 1]
    ag = arr[:, 2]
    theta_r = arr[:, 3]
    p_d = arr[:, 4]
    p_l = arr[:, 5]

    fcr = aisc_column_fcr_mpa(fy, es, kl_r)
    pr_kn = theta_r * ag * fcr / 1e3
    g = pr_kn - (p_d + p_l)
    return g if np.asarray(x).ndim == 2 else float(g[0])


def rc_column_pm_capacity(
    fc_mpa: np.ndarray,
    fy_mpa: np.ndarray,
    ast_mm2: np.ndarray,
    ecc_mm: float,
    b_mm: float = 400.0,
    h_mm: float = 400.0,
    cover_c_mm: float = 60.0,
    n_iter: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ACI 318-19 symmetric RC column axial capacity ``P_n`` (kN) at fixed eccentricity ``e``.

    Uses exact strain compatibility (``eps_cu = 0.003``, Whitney block ``beta_1``)
    and vectorized bisection on neutral-axis depth ``c`` to enforce ``M_n(c)/P_n(c) = ecc_mm``.
    Returns ``(Pn_kN, Mn_kNm, eps_t)``.
    """
    fc = np.maximum(np.asarray(fc_mpa, dtype=float), 5.0)
    fy = np.asarray(fy_mpa, dtype=float)
    ast = np.asarray(ast_mm2, dtype=float)
    fc, fy, ast = np.broadcast_arrays(fc, fy, ast)
    shape = fc.shape
    fc = fc.ravel()
    fy = fy.ravel()
    ast = ast.ravel()

    d = h_mm - cover_c_mm
    dp = cover_c_mm
    as_half = 0.5 * ast
    es = 200_000.0
    eps_cu = 0.003
    beta1 = np.clip(0.85 - 0.05 * (fc - 28.0) / 7.0, 0.65, 0.85)

    def _pm_from_c(c_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.minimum(beta1 * c_val, h_mm)
        cc = 0.85 * fc * a * b_mm  # N
        eps_s = eps_cu * (d - c_val) / c_val
        eps_sp = eps_cu * (c_val - dp) / c_val
        fs = np.clip(eps_s * es, -fy, fy)
        fsp = np.clip(eps_sp * es, -fy, fy)
        # Subtract displaced concrete stress 0.85*fc where compression steel is in block
        fsp_net = np.where(a >= dp, fsp - 0.85 * fc, fsp)
        p_n = cc + as_half * fsp_net - as_half * fs
        m_n = (
            cc * (0.5 * h_mm - 0.5 * a)
            + as_half * fsp_net * (0.5 * h_mm - dp)
            + as_half * fs * (d - 0.5 * h_mm)
        )
        return p_n, m_n, eps_s

    # Vectorized bisection: f(c) = M_n(c) - ecc_mm * P_n(c) decreases monotonically with c
    c_lo = np.full_like(fc, 15.0)
    c_hi = np.full_like(fc, 4.0 * h_mm)
    for _ in range(n_iter):
        c_mid = 0.5 * (c_lo + c_hi)
        p_m, m_m, _ = _pm_from_c(c_mid)
        res = m_m - ecc_mm * p_m
        c_lo = np.where(res > 0.0, c_mid, c_lo)
        c_hi = np.where(res <= 0.0, c_mid, c_hi)

    c_star = 0.5 * (c_lo + c_hi)
    p_n, m_n, eps_t = _pm_from_c(c_star)
    # Cap at ACI 318-19 tied column maximum 0.80 * P_0
    p0 = 0.85 * fc * (b_mm * h_mm - ast) + fy * ast
    p_cap = 0.80 * p0
    capped = p_n > p_cap
    p_n = np.where(capped, p_cap, p_n)
    m_n = np.where(capped, p_cap * ecc_mm, m_n)
    return (
        (p_n / 1e3).reshape(shape),
        (m_n / 1e6).reshape(shape),
        eps_t.reshape(shape),
    )


def rc_column_pm_limit_state(
    x: np.ndarray,
    ecc_mm: float,
    b_mm: float = 400.0,
    h_mm: float = 400.0,
    cover_c_mm: float = 60.0,
) -> np.ndarray:
    """Vectorized 6-RV RC column eccentric compression limit state ``g = P_R - (P_D + P_L)`` (kN).

    Columns of ``x``: ``[fc_MPa, fy_MPa, Ast_mm2, theta_R, PD_kN, PL_kN]``.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    pn_kn, _, _ = rc_column_pm_capacity(
        arr[:, 0], arr[:, 1], arr[:, 2],
        ecc_mm=ecc_mm, b_mm=b_mm, h_mm=h_mm, cover_c_mm=cover_c_mm,
    )
    g = arr[:, 3] * pn_kn - (arr[:, 4] + arr[:, 5])
    return g if np.asarray(x).ndim == 2 else float(g[0])


def corroded_rebar_area_mm2(
    t_years: float,
    t_init: np.ndarray,
    i_corr: np.ndarray,
    n_bars: int = 4,
    d0_mm: float = 22.5676,
) -> np.ndarray:
    """Faraday's law uniform chloride corrosion residual steel area ``A_s(t)`` (mm^2).

    ``delta_D(t) = 0.0232 * i_corr (uA/cm^2) * max(t - t_init, 0)`` (mm).
    """
    dt = np.maximum(t_years - np.asarray(t_init, dtype=float), 0.0)
    d_rem = np.maximum(d0_mm - 0.0232 * np.asarray(i_corr, dtype=float) * dt, 0.0)
    return n_bars * 0.25 * np.pi * (d_rem**2)
