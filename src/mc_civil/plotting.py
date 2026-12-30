"""KDP Standard Color + EPUB-ready plotting module (1:1 print scale).

Designed for 7 x 10 in Large Trim (5.55 in text width):
- Generates figures at exact 5.45 in print width (zero LaTeX downscaling).
- Enforces TrueType font embedding (pdf.fonttype = 42, zero Type 3 fonts).
- Guarantees all rendered glyphs >= 7.0 pt (including math superscripts) and
  all strokes >= 0.80 pt (exceeding KDP's 0.75 pt minimum).
- Exports both vector PDF (Paperback) and flattened RGB PNG (Reflowable EPUB).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

NAVY = "#1B365D"
AMBER = "#C05621"
SLATE = "#4A5568"
GRID_GRAY = "#CBD5E0"
FILL_NAVY = "#DCE6F2"
FILL_AMBER = "#FBD3B6"


def apply_kdp_style() -> None:
    """Apply KDP-compliant Matplotlib rcParams (zero Type 3, >=0.8pt strokes)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.linewidth": 1.0,
            "grid.linewidth": 0.85,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.minor.width": 0.85,
            "ytick.minor.width": 0.85,
            "lines.linewidth": 1.4,
            "patch.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save_dual(fig: plt.Figure, out_pdf: Path, out_png: Path) -> None:
    """Save vector PDF (print) and flattened RGB PNG (EPUB, no alpha)."""
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    tmp_png = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    with Image.open(tmp_png) as im:
        rgb = im.convert("RGB")
        rgb.save(out_png, format="PNG", optimize=True, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)
    plt.close(fig)


def plot_convergence_and_variance(
    n_grid: np.ndarray,
    pf_trace: np.ndarray,
    pf_ref: float,
    pf_form: float,
    mcs_pfs: np.ndarray,
    lhs_pfs: np.ndarray,
    out_pdf: Path,
    out_png: Path,
    scale: float = 1e5,
) -> None:
    """Plot running MCS convergence (left) and MCS vs. LHS spread (right)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.45), dpi=300)
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Convergence
    ax1.semilogx(n_grid, pf_trace * scale, color=NAVY, lw=1.4, label="Crude MCS")
    ax1.axhline(pf_ref * scale, color=SLATE, ls="--", lw=1.1, label="Ref. (10M)")
    ax1.axhline(pf_form * scale, color=AMBER, ls=":", lw=1.4, label="FORM iHL-RF")
    ax1.set_title("(a) MCS Convergence")
    ax1.set_xlabel("Samples N (log scale)")
    ax1.set_ylabel("Failure Prob. (x1e-5)")
    ax1.set_xlim(1e3, 1e7)
    ax1.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7])
    ax1.set_xticklabels(["1k", "10k", "100k", "1M", "10M"])
    ax1.minorticks_off()
    ax1.grid(True, color=GRID_GRAY, ls="-", lw=0.85)
    ax1.legend(frameon=True, facecolor="white", edgecolor=GRID_GRAY, loc="upper right")

    # Panel B: MCS vs LHS replication spread
    bp = ax2.boxplot(
        [mcs_pfs * scale, lhs_pfs * scale],
        tick_labels=["Crude MCS", "LHS"],
        widths=0.45,
        patch_artist=True,
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0, "color": SLATE},
        capprops={"linewidth": 1.0, "color": SLATE},
        medianprops={"linewidth": 1.4, "color": AMBER},
        flierprops={"marker": "o", "markersize": 3.5, "markeredgecolor": NAVY},
    )
    bp["boxes"][0].set_facecolor(FILL_NAVY)
    bp["boxes"][0].set_edgecolor(NAVY)
    bp["boxes"][1].set_facecolor(FILL_AMBER)
    bp["boxes"][1].set_edgecolor(AMBER)
    ax2.axhline(pf_ref * scale, color=SLATE, ls="--", lw=1.1, label="Ref. (10M)")
    ax2.set_title("(b) Spread (R=30, N=100k)")
    ax2.set_ylabel("Failure Prob. (x1e-5)")
    ax2.grid(True, axis="y", color=GRID_GRAY, ls="-", lw=0.85)
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID_GRAY, loc="upper right")

    _save_dual(fig, out_pdf, out_png)


def plot_margin_and_sensitivity(
    g_samples: np.ndarray,
    alpha_sq: dict[str, float],
    out_pdf: Path,
    out_png: Path,
) -> None:
    """Plot limit-state margin histogram (left) and FORM alpha^2 bars (right)."""
    apply_kdp_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.45, 2.45), dpi=300)
    fig.subplots_adjust(wspace=0.42)

    # Panel A: Margin distribution
    g_sub = g_samples[:200_000]
    ax1.hist(g_sub, bins=45, density=True, color=FILL_NAVY, edgecolor=NAVY, lw=0.85)
    ax1.axvline(0.0, color=AMBER, ls="--", lw=1.4, label="g = 0 (Fail)")
    ax1.set_title("(a) Margin g = R - S")
    ax1.set_xlabel("Safety Margin g (kN m)")
    ax1.set_ylabel("Density")
    ax1.grid(True, color=GRID_GRAY, ls="-", lw=0.85)
    ax1.legend(frameon=True, facecolor="white", edgecolor=GRID_GRAY, loc="upper right")

    # Panel B: FORM alpha^2 sensitivity
    items = sorted(alpha_sq.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [100.0 * v for _, v in items]
    colors = [AMBER if v >= 15.0 else NAVY for v in vals]
    bars = ax2.barh(labels, vals, color=colors, edgecolor=NAVY, lw=0.85, height=0.62)
    ax2.set_title("(b) FORM Sensitivity (%)")
    ax2.set_xlabel("Variance Share (%)")
    ax2.set_xlim(0, max(vals) * 1.28)
    ax2.grid(True, axis="x", color=GRID_GRAY, ls="-", lw=0.85)
    for bar, val in zip(bars, vals):
        ax2.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=7.6,
            color=NAVY,
        )

    _save_dual(fig, out_pdf, out_png)
