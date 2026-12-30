"""Chapter 1 Full Worked Examples & Benchmarks (SI Units, Council-Audited).

Anchor Sources:
- Exact Normal & Lognormal R-S closed-form formulas & convolution integral:
  Nowak & Collins (2013), Reliability of Structures (2nd Ed., CRC Press), Ch. 5.
- Material & load COV ranges:
  JCSS Probabilistic Model Code (Parts 2.1, 3.2), Nowak & Szerszen (2003),
  and Phoon & Kulhawy (1999).
- 50-year Target Reliability Indices (RC1 = 3.3, RC2 = 3.8, RC3 = 4.3):
  EN 1990 (Eurocode — Basis of Structural Design).
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import integrate, optimize, stats

from mc_civil import RandomVar, run_crude_mcs, wilson_ci
from mc_civil.plotting import (
    AMBER,
    FILL_NAVY,
    GRID_GRAY,
    NAVY,
    SLATE,
    apply_kdp_style,
)

SEED_CH01_RS = 20260101
SEED_CH01_CAL = 20260105
SEED_CH01_PI = 20260102
SEED_CH01_BENCH = 20260110
SEED_CH01_EX = 20260103


def analytical_normal_rs(
    mu_r: float, cov_r: float, mu_s: float, cov_s: float
) -> dict[str, float]:
    """Exact closed-form reliability for independent Normal R and Normal S."""
    sig_r = mu_r * cov_r
    sig_s = mu_s * cov_s
    beta = (mu_r - mu_s) / np.sqrt(sig_r**2 + sig_s**2)
    pf = float(stats.norm.cdf(-beta))
    return {"FS": mu_r / mu_s, "beta": float(beta), "pf": pf}


def analytical_lognormal_rs(
    mu_r: float, cov_r: float, mu_s: float, cov_s: float
) -> dict[str, float]:
    """Exact closed-form reliability for independent Lognormal R and S."""
    zeta_r = np.sqrt(np.log1p(cov_r**2))
    zeta_s = np.sqrt(np.log1p(cov_s**2))
    lam_r = np.log(mu_r) - 0.5 * zeta_r**2
    lam_s = np.log(mu_s) - 0.5 * zeta_s**2
    beta = (lam_r - lam_s) / np.sqrt(zeta_r**2 + zeta_s**2)
    pf = float(stats.norm.cdf(-beta))
    return {
        "FS": mu_r / mu_s,
        "beta": float(beta),
        "pf": pf,
        "zeta_r": float(zeta_r),
        "lam_r": float(lam_r),
        "zeta_s": float(zeta_s),
        "lam_s": float(lam_s),
    }


def rs_limit_state(x: np.ndarray) -> np.ndarray:
    """Linear safety margin g(R, S) = R - S."""
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    g = arr[:, 0] - arr[:, 1]
    return g if np.asarray(x).ndim == 2 else float(g[0])


def convolution_pf_lognormal_normal(
    mu_r: float, cov_r: float, mu_s: float, cov_s: float
) -> float:
    """Exact 1D numerical convolution Pf = int F_R(s) f_S(s) ds."""
    zeta_r = np.sqrt(np.log1p(cov_r**2))
    lam_r = np.log(mu_r) - 0.5 * zeta_r**2
    dist_r = stats.lognorm(s=zeta_r, scale=np.exp(lam_r))
    sig_s = mu_s * cov_s
    dist_s = stats.norm(loc=mu_s, scale=sig_s)
    lo = max(1e-9, mu_s - 8.0 * sig_s)
    hi = mu_s + 10.0 * sig_s
    pf_val, _ = integrate.quad(
        lambda s: float(dist_r.cdf(s) * dist_s.pdf(s)), lo, hi, epsabs=1e-12, epsrel=1e-10
    )
    return float(pf_val)


def calibrate_fs_for_target_beta(
    mu_s: float = 200.0,
    cov_s: float = 0.15,
    cov_r: float = 0.10,
    beta_target: float = 3.80,
) -> dict[str, object]:
    """Worked Example 1.2: Calibrate required FS = mu_R/mu_S for beta_T = 3.80."""
    pf_target = float(stats.norm.cdf(-beta_target))

    def obj(fs: float) -> float:
        pf = convolution_pf_lognormal_normal(fs * mu_s, cov_r, mu_s, cov_s)
        return float(-stats.norm.ppf(pf) - beta_target)

    fs_req = float(optimize.brentq(obj, 1.2, 3.5, xtol=1e-6))
    mu_r_req = fs_req * mu_s
    pf_exact = convolution_pf_lognormal_normal(mu_r_req, cov_r, mu_s, cov_s)
    beta_exact = float(-stats.norm.ppf(pf_exact))

    vars_cal = [
        RandomVar("R", "lognormal", mean=mu_r_req, cov=cov_r, source="Calibrated Lognormal"),
        RandomVar("S", "normal", mean=mu_s, cov=cov_s, source="Normal Load"),
    ]
    mcs_cal = run_crude_mcs(rs_limit_state, vars_cal, n_samples=10_000_000, seed=SEED_CH01_CAL)

    fs_grid = np.linspace(1.20, 2.40, 40)
    beta_curve = []
    pf_curve = []
    for fs_v in fs_grid:
        pf_v = convolution_pf_lognormal_normal(fs_v * mu_s, cov_r, mu_s, cov_s)
        pf_curve.append(pf_v)
        beta_curve.append(float(-stats.norm.ppf(pf_v)))

    return {
        "mu_s": mu_s,
        "cov_s": cov_s,
        "cov_r": cov_r,
        "beta_target": beta_target,
        "pf_target": pf_target,
        "fs_req": fs_req,
        "mu_r_req": mu_r_req,
        "pf_exact": pf_exact,
        "beta_exact": beta_exact,
        "mcs_10M": mcs_cal,
        "fs_grid": fs_grid.tolist(),
        "beta_curve": beta_curve,
        "pf_curve": pf_curve,
    }


def run_pi_convergence_study(
    n_grid: np.ndarray,
    n_reps: int = 50,
    base_seed: int = SEED_CH01_PI,
) -> dict[str, object]:
    """Worked Example 1.3: Empirical O(1/sqrt(N)) convergence for pi."""
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(n_reps)
    n_max = int(n_grid[-1])
    estimates = np.empty((n_reps, len(n_grid)), dtype=float)

    for r in range(n_reps):
        rng = np.random.default_rng(children[r])
        xy = rng.random((n_max, 2))
        inside = (xy[:, 0] ** 2 + xy[:, 1] ** 2) <= 1.0
        cum_in = np.cumsum(inside)
        estimates[r, :] = 4.0 * cum_in[n_grid - 1] / n_grid

    rmse = np.sqrt(np.mean((estimates - np.pi) ** 2, axis=0))
    theo_se = np.sqrt(np.pi * (4.0 - np.pi) / n_grid)
    slope, _ = np.polyfit(np.log10(n_grid), np.log10(rmse), 1)
    return {
        "n_grid": n_grid.tolist(),
        "rmse": rmse.tolist(),
        "theo_se": theo_se.tolist(),
        "mean_at_max": float(np.mean(estimates[:, -1])),
        "rmse_at_max": float(rmse[-1]),
        "theo_se_at_max": float(theo_se[-1]),
        "empirical_slope": float(slope),
    }


def benchmark_loop_vs_vectorized(n_repeats: int = 5) -> list[dict[str, float]]:
    """Measure median-of-5 runtime after 1 warmup: Python loop vs. NumPy."""
    results = []
    # Warmup
    _ = np.random.default_rng(SEED_CH01_BENCH).normal(300.0, 15.0, size=10_000)

    for n in [10_000, 100_000, 500_000, 1_000_000]:
        loop_times = []
        vec_times = []
        for rep in range(n_repeats):
            py_rng = random.Random(SEED_CH01_BENCH + rep)
            t0 = time.perf_counter()
            fails = 0
            for _ in range(n):
                if py_rng.gauss(300.0, 15.0) <= py_rng.gauss(200.0, 20.0):
                    fails += 1
            loop_times.append(time.perf_counter() - t0)

            np_rng = np.random.default_rng(SEED_CH01_BENCH + rep)
            t0 = time.perf_counter()
            r_arr = np_rng.normal(300.0, 15.0, size=n)
            s_arr = np_rng.normal(200.0, 20.0, size=n)
            _ = int(np.sum(r_arr <= s_arr))
            vec_times.append(time.perf_counter() - t0)

        t_loop = statistics.median(loop_times)
        t_vec = statistics.median(vec_times)
        results.append(
            {
                "n": n,
                "loop_ms": 1000.0 * t_loop,
                "vec_ms": 1000.0 * t_vec,
                "speedup": t_loop / max(t_vec, 1e-9),
            }
        )
    return results


def solve_ch01_exercises() -> dict[str, dict[str, float]]:
    """Compute and verify exact + MCS answers for all 3 Chapter 1 exercises."""
    sig_s_max = np.sqrt((100.0 / 3.80) ** 2 - 15.0**2)
    cov_s_max = float(sig_s_max / 200.0)
    ex1_check = analytical_normal_rs(300.0, 0.05, 200.0, cov_s_max)

    n_req_pi = int(np.ceil(np.pi * (4.0 - np.pi) / (0.001**2)))

    ex3_ana = analytical_lognormal_rs(400.0, 0.12, 220.0, 0.22)
    vars_ex3 = [
        RandomVar("R", "lognormal", mean=400.0, cov=0.12),
        RandomVar("S", "lognormal", mean=220.0, cov=0.22),
    ]
    ex3_mcs = run_crude_mcs(rs_limit_state, vars_ex3, n_samples=2_000_000, seed=SEED_CH01_EX)
    return {
        "ex1": {"cov_s_max": cov_s_max, "sig_s_max": float(sig_s_max), "beta_check": ex1_check["beta"]},
        "ex2": {"n_req_pi": n_req_pi, "theo_se_check": float(np.sqrt(np.pi * (4.0 - np.pi) / n_req_pi))},
        "ex3": {
            **ex3_ana,
            "beta_exact": ex3_ana["beta"],
            "pf_exact": ex3_ana["pf"],
            "beta_mcs": ex3_mcs["beta"],
            "pf_mcs": ex3_mcs["pf"],
        },
    }


def _save_dual(fig: plt.Figure, out_pdf: Path, out_png: Path) -> None:
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    tmp_png = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    with Image.open(tmp_png) as im:
        im.convert("RGB").save(out_png, format="PNG", optimize=True, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)
    plt.close(fig)


def plot_fs_illusion(out_pdf: Path, out_png: Path) -> None:
    """Figure 1.1: Zero legend-data overlap (legends placed above subplots)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.70), dpi=300)
    fig.subplots_adjust(wspace=0.38, top=0.76)

    x = np.linspace(50, 460, 500)
    ax1.plot(x, stats.norm.pdf(x, 300, 15), color=NAVY, lw=1.4, label="R (A: 5%)")
    ax1.plot(x, stats.norm.pdf(x, 200, 20), color=NAVY, ls="--", lw=1.3, label="S (A: 10%)")
    ax1.plot(x, stats.norm.pdf(x, 300, 60), color=AMBER, lw=1.4, marker="o", ms=3.5, mfc="white", markevery=42, label="R (B: 20%)")
    ax1.plot(x, stats.norm.pdf(x, 200, 50), color=AMBER, ls=":", lw=1.5, label="S (B: 25%)")
    ax1.set_title("(a) Same FS = 1.50", pad=42)
    ax1.set_xlabel("Force R or S (kN)")
    ax1.set_ylabel("Density")
    ax1.set_xlim(50, 460)
    ax1.set_ylim(0, 0.030)
    ax1.grid(True, color=GRID_GRAY, lw=0.85)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.8, handlelength=1.6, fontsize=7.5,
    )

    covs = np.linspace(0.05, 0.30, 200)
    for fs_val, col, ls in [(1.3, AMBER, ":"), (1.5, NAVY, "-"), (2.0, SLATE, "--")]:
        betas = (fs_val - 1.0) / np.sqrt((fs_val * covs) ** 2 + covs**2)
        ax2.plot(covs * 100, betas, color=col, ls=ls, lw=1.4, label=f"FS = {fs_val:.1f}")
    ax2.axhline(3.8, color=AMBER, ls="-.", lw=1.1, label="EN 1990 RC2")
    ax2.set_title("(b) Reliability vs. COV", pad=42)
    ax2.set_xlabel(r"Common COV $V_R = V_S$ (%)", fontsize=10.2)
    ax2.set_ylabel(r"Reliability Index $\beta$")
    ax2.set_ylim(0, 7.5)
    ax2.grid(True, color=GRID_GRAY, lw=0.85)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.8, handlelength=1.6, fontsize=7.5,
    )

    _save_dual(fig, out_pdf, out_png)


def plot_calibration_curve(cal: dict, out_pdf: Path, out_png: Path) -> None:
    """Figure 1.2: Zero legend-data overlap (legends placed above subplots)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.70), dpi=300)
    fig.subplots_adjust(wspace=0.40, top=0.76)

    fs_g = np.array(cal["fs_grid"])
    b_g = np.array(cal["beta_curve"])
    pf_g = np.array(cal["pf_curve"])

    ax1.plot(fs_g, b_g, color=NAVY, lw=1.5, label="Convolution")
    ax1.axhline(3.80, color=AMBER, ls="--", lw=1.2, label=r"Target $\beta = 3.80$")
    ax1.axvline(cal["fs_req"], color=SLATE, ls=":", lw=1.2)
    ax1.plot([cal["fs_req"]], [3.80], "o", color=AMBER, ms=5.5, label=f"FS = {cal['fs_req']:.2f}")
    ax1.set_title(r"(a) Calibrated FS for Target $\beta$", pad=42)
    ax1.set_xlabel("Central Factor of Safety FS")
    ax1.set_ylabel(r"Reliability Index $\beta$")
    ax1.grid(True, color=GRID_GRAY, lw=0.85)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.8, handlelength=1.5, fontsize=7.5,
    )

    ax2.semilogy(fs_g, pf_g, color=NAVY, lw=1.5, label="Exact convolution")
    ax2.axhline(cal["pf_target"], color=AMBER, ls="--", lw=1.2, label="RC2 Target")
    ax2.plot([cal["fs_req"]], [cal["mcs_10M"]["pf"]], "s", color=AMBER, ms=5.0, label="MCS (10M)")
    ax2.set_title(r"(b) $P_f$ Decay Curve", fontsize=10.2, pad=42)
    ax2.set_xlabel("Central Factor of Safety FS")
    ax2.set_ylabel(r"Failure Probability $P_f$", fontsize=10.2)
    ax2.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax2.set_yticklabels(["1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1"])
    ax2.minorticks_off()
    ax2.grid(True, color=GRID_GRAY, lw=0.85)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.8, handlelength=1.5, fontsize=7.5,
    )

    _save_dual(fig, out_pdf, out_png)


def plot_pi_convergence(pi_res: dict, out_pdf: Path, out_png: Path) -> None:
    """Figure 1.3: Zero legend-data overlap (legends placed above subplots)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.70), dpi=300)
    fig.subplots_adjust(wspace=0.40, top=0.76)

    rng = np.random.default_rng(20260109)
    pts = rng.random((800, 2))
    inside = (pts[:, 0] ** 2 + pts[:, 1] ** 2) <= 1.0
    ax1.scatter(pts[inside, 0], pts[inside, 1], s=7, color=NAVY, linewidths=0.0, label="Inside")
    ax1.scatter(pts[~inside, 0], pts[~inside, 1], s=9, color=AMBER, marker="x", linewidths=0.95, label="Outside")
    th = np.linspace(0, np.pi / 2, 120)
    ax1.plot(np.cos(th), np.sin(th), color=SLATE, lw=1.3)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_title("(a) Quarter-Circle Sampling", pad=24)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.8, handlelength=1.2, fontsize=7.5,
    )

    n_grid = np.array(pi_res["n_grid"])
    rmse = np.array(pi_res["rmse"])
    theo = np.array(pi_res["theo_se"])
    ax2.loglog(n_grid, rmse, "o-", color=NAVY, lw=1.4, ms=3.5, label="Empirical RMSE")
    ax2.loglog(n_grid, theo, "--", color=AMBER, lw=1.4, label="Theory (slope -0.50)")
    ax2.set_title("(b) Convergence (R=50)", pad=24)
    ax2.set_xlabel("Samples N")
    ax2.set_ylabel(r"Error in $\pi$")
    ax2.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    ax2.set_xticklabels(["100", "1k", "10k", "100k", "1M"])
    ax2.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax2.set_yticklabels(["0.001", "0.01", "0.1", "1.0"])
    ax2.minorticks_off()
    ax2.grid(True, color=GRID_GRAY, lw=0.85)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.7, handlelength=1.4, fontsize=7.5,
    )

    _save_dual(fig, out_pdf, out_png)


def plot_vectorization_benchmark(bench: list[dict], out_pdf: Path, out_png: Path) -> None:
    """Figure 1.4: Zero legend-data overlap (legend placed above subplot)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.65), dpi=300)
    fig.subplots_adjust(wspace=0.40, top=0.78)

    ns = [b["n"] for b in bench]
    labels = ["10k", "100k", "500k", "1M"]
    t_loop = [b["loop_ms"] for b in bench]
    t_vec = [b["vec_ms"] for b in bench]
    sp = [b["speedup"] for b in bench]

    x = np.arange(len(ns))
    ax1.semilogy(x, t_loop, "o-", color=AMBER, lw=1.5, ms=4.5, label="Python loop")
    ax1.semilogy(x, t_vec, "s--", color=NAVY, lw=1.5, ms=4.5, label="NumPy vector")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0])
    ax1.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax1.minorticks_off()
    ax1.set_title("(a) Runtime Comparison", pad=24)
    ax1.set_xlabel("Sample Size N")
    ax1.set_ylabel("Median Time (ms)")
    ax1.grid(True, color=GRID_GRAY, lw=0.85)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor=GRID_GRAY,
        columnspacing=0.7, handlelength=1.4, fontsize=7.5,
    )

    bars = ax2.bar(x, sp, width=0.52, color=FILL_NAVY, edgecolor=NAVY, lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("(b) Vectorization Speedup", pad=24)
    ax2.set_xlabel("Sample Size N")
    ax2.set_ylabel("Speedup (x faster)")
    ax2.set_ylim(0, max(sp) * 1.25)
    ax2.grid(True, axis="y", color=GRID_GRAY, lw=0.85)
    for bar, v in zip(bars, sp):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(sp) * 0.03,
            f"{v:.0f}x",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=NAVY,
        )

    _save_dual(fig, out_pdf, out_png)


def export_ch01_tables(cases: dict, bench: list[dict], root: Path) -> None:
    """Auto-export all 5 KDP-safe LaTeX tables (zero resizebox, accurate citations)."""
    t_cov = r"""% Auto-generated by code/ch01_worked_example.py — DO NOT EDIT MANUALLY
\begin{table}[!htbp]
\centering
\caption{Typical Engineering Uncertainty Ranges (COV) from Anchor Reliability Sources.}
\label{tab:ch01_cov_ranges}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\linewidth}{@{}llccX@{}}
\toprule
\textbf{Parameter} & \textbf{Type} & \textbf{Model Dist.$^\dagger$} & \textbf{Typical COV} & \textbf{Anchor Source} \\
\midrule
Steel yield $f_y$ (rebar) & Aleatory & Lognormal & $0.05$ & Nowak \& Szerszen (2003) \\
Steel area $A_s$ & Aleatory & Normal & $0.02$ & JCSS (2001), Part 3.2 \\
Concrete $f'_c$ (ready-mix) & Aleatory & Lognormal & $0.10\text{--}0.15$ & Nowak \& Szerszen (2003) \\
Dead load $M_D$ (CIP) & Aleatory & Normal & $0.04\text{--}0.10$ & JCSS (2001) / Nowak \& Collins (2013) \\
50-yr Max Live load $M_L$ & Aleatory & Gumbel & $0.18$ & Nowak \& Collins (2013) \\
Soil friction angle $\phi$ & Aleatory & Normal/LN & $0.05\text{--}0.15$ & Phoon \& Kulhawy (1999) \\
Undrained shear $s_u$ & Aleatory & Lognormal & $0.10\text{--}0.55$ & Phoon \& Kulhawy (1999)$^\ddagger$ \\
RC flexural model $\theta_R$ & Epistemic & Lognormal & $0.06\text{--}0.15$ & Nowak \& Szerszen (2003) / JCSS (2001) \\
\bottomrule
\end{tabularx}
\vspace{3pt}
\begin{flushleft}
\footnotesize $^\dagger$Lognormal models are adopted for strengths to guarantee physical positivity (Nowak \& Szerszen 2003 originally fitted Normal models for $f'_c$ and $f_y$). $^\ddagger$Inherent $s_u$ COV depends on test method: UU $0.10\text{--}0.30$, CIUC $0.20\text{--}0.40$, UC $0.20\text{--}0.55$.
\end{flushleft}
\end{table}
"""
    (root / "tables" / "ch01_cov_ranges.tex").write_text(t_cov, encoding="utf-8")

    rows = []
    for label, d in [
        ("Case A: Steel / Dead (Normal)", cases["case_a"]),
        ("Case B: Geotech / Wind (Normal)", cases["case_b"]),
        ("Case C: Mixed (Lognormal)", cases["case_c"]),
    ]:
        ana = d["analytical"]
        mcs = d["mcs"]
        rows.append(
            f"{label} & {ana['FS']:.2f} & {ana['beta']:.3f} & {ana['pf']:.3e} "
            f"& {mcs['beta']:.3f} & {mcs['pf']:.3e} \\\\"
        )
    tab2 = (
        "% Auto-generated by code/ch01_worked_example.py — DO NOT EDIT MANUALLY\n"
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Dual-Method Verification at Constant $FS = 1.50$: Exact Analytical vs. Crude MCS ($N = 10^7$).}\n"
        "\\label{tab:ch01_fs_illusion}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lccccc@{}}\n"
        "\\toprule\n"
        "\\textbf{Case ($\\mu_R=300, \\mu_S=200$ kN)} & \\textbf{$FS$} & \\textbf{$\\beta_{\\mathrm{exact}}$} "
        "& \\textbf{$P_{f,\\mathrm{exact}}$} & \\textbf{$\\hat{\\beta}_{\\mathrm{MCS}}$} "
        "& \\textbf{$\\hat{P}_{f,\\mathrm{MCS}}$} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (root / "tables" / "ch01_verification_results.tex").write_text(tab2, encoding="utf-8")

    beta_rows = []
    notes = {
        1.0: "Unacceptable for structural members",
        2.0: "Serviceability / temporary works",
        3.0: "Low consequence (temporary)",
        3.3: "EN 1990 RC1 (50-yr agricultural/storage)",
        3.8: "EN 1990 RC2 (50-yr normal buildings)",
        4.3: "EN 1990 RC3 (50-yr bridges/grandstands)",
        5.0: "Ultra-critical / nuclear containment",
    }
    for b in [1.0, 2.0, 3.0, 3.3, 3.8, 4.3, 5.0]:
        pf = float(stats.norm.cdf(-b))
        odds = int(round(1.0 / pf))
        beta_rows.append(f"{b:.1f} & {pf:.3e} & 1 in {odds:,} & {notes[b]} \\\\")
    tab3 = (
        "% Auto-generated by code/ch01_worked_example.py — DO NOT EDIT MANUALLY\n"
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Mapping Between Reliability Index $\\beta$ and Failure Probability $P_f = \\Phi(-\\beta)$ (50-Year Reference).}\n"
        "\\label{tab:ch01_beta_ladder}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabularx}{\\linewidth}{@{}cccX@{}}\n"
        "\\toprule\n"
        "\\textbf{$\\beta$} & \\textbf{$P_f = \\Phi(-\\beta)$} & \\textbf{Odds} & \\textbf{Engineering Benchmark (EN 1990)} \\\\\n"
        "\\midrule\n"
        + "\n".join(beta_rows)
        + "\n\\bottomrule\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    (root / "tables" / "ch01_beta_pf_table.tex").write_text(tab3, encoding="utf-8")

    w_rows = []
    for n_val in [1_000, 10_000, 100_000, 1_000_000]:
        lo, hi = wilson_ci(0, n_val, alpha=0.05)
        b_min = float(-stats.norm.ppf(hi))
        w_rows.append(
            f"$10^{{{int(round(np.log10(n_val)))}}}$ & 0 & [0.000, 0.000] & [0.000, {hi:.3e}] & ${b_min:.2f}$ \\\\"
        )
    tab4 = (
        "% Auto-generated by code/ch01_worked_example.py — DO NOT EDIT MANUALLY\n"
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Zero failures ($k=0$). Lower endpoints for $\\beta$ from nominal two-sided 95\\% Wilson intervals for $P_f$.}\n"
        "\\label{tab:ch01_wilson_zero}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}ccccc@{}}\n"
        "\\toprule\n"
        "\\textbf{Samples $N$} & \\textbf{Fails $k$} & \\textbf{Wald 95\\% CI} & \\textbf{Wilson 95\\% CI} & \\textbf{Lower $\\beta$ limit} \\\\\n"
        "\\midrule\n"
        + "\n".join(w_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (root / "tables" / "ch01_wilson_zero.tex").write_text(tab4, encoding="utf-8")

    b_rows = [
        f"{b['n']:,} & {b['loop_ms']:.2f} & {b['vec_ms']:.2f} & {b['speedup']:.1f}$\\times$ \\\\"
        for b in bench
    ]
    tab5 = (
        "% Auto-generated by code/ch01_worked_example.py — DO NOT EDIT MANUALLY\n"
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Measured Median Wall-Clock Runtime (5 Trials After Warmup): Pure Python Loop vs. Vectorized NumPy.}\n"
        "\\label{tab:ch01_benchmark}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{6pt}\n"
        "\\begin{tabular}{@{}rccc@{}}\n"
        "\\toprule\n"
        "\\textbf{Samples $N$} & \\textbf{Python Loop (ms)} & \\textbf{NumPy Vector (ms)} & \\textbf{Speedup} \\\\\n"
        "\\midrule\n"
        + "\n".join(b_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (root / "tables" / "ch01_benchmark.tex").write_text(tab5, encoding="utf-8")


def main() -> dict:
    root = Path(__file__).resolve().parents[1]
    for subdir in ("figures", "tables"):
        (root / subdir).mkdir(exist_ok=True)
    t0 = time.perf_counter()

    vars_a = [RandomVar("R", "normal", mean=300.0, cov=0.05), RandomVar("S", "normal", mean=200.0, cov=0.10)]
    ana_a = analytical_normal_rs(300.0, 0.05, 200.0, 0.10)
    mcs_a = run_crude_mcs(rs_limit_state, vars_a, n_samples=10_000_000, seed=SEED_CH01_RS)

    vars_b = [RandomVar("R", "normal", mean=300.0, cov=0.20), RandomVar("S", "normal", mean=200.0, cov=0.25)]
    ana_b = analytical_normal_rs(300.0, 0.20, 200.0, 0.25)
    mcs_b = run_crude_mcs(rs_limit_state, vars_b, n_samples=10_000_000, seed=SEED_CH01_RS + 1)

    vars_c = [RandomVar("R", "lognormal", mean=300.0, cov=0.10), RandomVar("S", "lognormal", mean=200.0, cov=0.20)]
    ana_c = analytical_lognormal_rs(300.0, 0.10, 200.0, 0.20)
    mcs_c = run_crude_mcs(rs_limit_state, vars_c, n_samples=10_000_000, seed=SEED_CH01_RS + 2)

    cases = {
        "case_a": {"analytical": ana_a, "mcs": mcs_a},
        "case_b": {"analytical": ana_b, "mcs": mcs_b},
        "case_c": {"analytical": ana_c, "mcs": mcs_c},
    }

    cal = calibrate_fs_for_target_beta(mu_s=200.0, cov_s=0.15, cov_r=0.10, beta_target=3.80)
    n_grid = np.array([100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000])
    pi_res = run_pi_convergence_study(n_grid, n_reps=50, base_seed=SEED_CH01_PI)
    bench = benchmark_loop_vs_vectorized(n_repeats=5)
    ex_res = solve_ch01_exercises()

    export_ch01_tables(cases, bench, root)
    plot_fs_illusion(
        root / "figures" / "fig_ch01_fs_illusion_color.pdf",
        root / "figures" / "fig_ch01_fs_illusion_color.png",
    )
    plot_calibration_curve(
        cal,
        root / "figures" / "fig_ch01_calibration_color.pdf",
        root / "figures" / "fig_ch01_calibration_color.png",
    )
    plot_pi_convergence(
        pi_res,
        root / "figures" / "fig_ch01_pi_convergence_color.pdf",
        root / "figures" / "fig_ch01_pi_convergence_color.png",
    )
    plot_vectorization_benchmark(
        bench,
        root / "figures" / "fig_ch01_vectorization_benchmark_color.pdf",
        root / "figures" / "fig_ch01_vectorization_benchmark_color.png",
    )

    summary = {
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
        },
        "cases": cases,
        "pf_ratio_b_over_a": ana_b["pf"] / ana_a["pf"],
        "calibration": {k: v for k, v in cal.items() if k not in {"fs_grid", "beta_curve", "pf_curve"}},
        "pi_convergence": pi_res,
        "benchmark": bench,
        "exercises": ex_res,
        "elapsed_s": time.perf_counter() - t0,
    }
    (root / "data" / "ch01_verified_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"ENV: Python {summary['env']['python']}, NumPy {summary['env']['numpy']}")
    print(f"Bench @1M (median-of-5): loop={bench[-1]['loop_ms']:.1f} ms vs NumPy={bench[-1]['vec_ms']:.1f} ms ({bench[-1]['speedup']:.1f}x)")
    return summary


if __name__ == "__main__":
    main()
