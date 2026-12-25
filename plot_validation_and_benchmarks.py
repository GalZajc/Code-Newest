from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Base plot styling constants
LINE_THICKNESS = 1.05  #LINETHICKNESS
DOT_SIZE = 3.8  #DOT SIZE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.5,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "mathtext.fontset": "cm",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6 * LINE_THICKNESS,
})


def read_csv(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, float] = {}
            for k, v in raw.items():
                try:
                    row[k] = float(v)
                except (ValueError, TypeError):
                    row[k] = float("nan")
            rows.append(row)
    return rows


def plot_loglog_fit(
    ax: plt.Axes,
    x: list[float],
    y: list[float],
    *,
    name: str,
    var_tex: str,
    color: str,
    is_gpu: bool = False,
    tail: int | None = None,
    marker: str | None = None,
    fit_full_span: bool = False,
) -> float:
    """Plot unconnected data points + fitted straight power-law line in log-log space."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya) & (xa > 0) & (ya > 0)
    xa, ya = xa[m], ya[m]
    if xa.size == 0:
        return float("nan")

    if marker is None:
        marker = "s" if is_gpu else "o"
    ls = "--" if is_gpu else "-"

    # Fit straight line in log-log on tail (or all points)
    if xa.size >= 2:
        xf = xa[-tail:] if (tail is not None and xa.size > tail) else xa
        yf = ya[-tail:] if (tail is not None and xa.size > tail) else ya
        slope, intercept = np.polyfit(np.log(xf), np.log(yf), 1)
        x_line = np.array([xa[0] if fit_full_span else xf[0], xa[-1]], dtype=np.float64)
        y_line = np.exp(intercept + slope * np.log(x_line))
        label = rf"{name} ($\propto {var_tex}^{{{slope:.2f}}}$)"
    else:
        slope = float("nan")
        x_line = None
        y_line = None
        label = name

    # 1. Plot ONLY markers (no connecting segments between consecutive points)
    ax.loglog(
        xa,
        ya,
        linestyle="none",
        marker=marker,
        color=color,
        markersize=DOT_SIZE,
        markerfacecolor="white" if is_gpu else color,
        markeredgewidth=0.95 * LINE_THICKNESS,
        zorder=3,
    )

    # 2. Plot fitted straight power-law line in log-log
    if x_line is not None and y_line is not None:
        ax.loglog(
            x_line,
            y_line,
            linestyle=ls,
            color=color,
            linewidth=LINE_THICKNESS,
            alpha=0.92,
            zorder=2,
        )

    # 3. Single combined legend handle (marker + fitted line style)
    ax.plot(
        [],
        [],
        linestyle=ls,
        marker=marker,
        color=color,
        linewidth=LINE_THICKNESS,
        markersize=DOT_SIZE,
        markerfacecolor="white" if is_gpu else color,
        markeredgewidth=0.95 * LINE_THICKNESS,
        label=label,
    )
    return float(slope)


def save_fig(fig: plt.Figure, dirs: list[Path], filename: str) -> None:
    fig.tight_layout()
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_all_plots(data_dir: Path, img_dirs: list[Path]) -> None:
    C_LU = "#0072B2"       # Blue: Code-Newest LU / Gaunt / Multipoles
    C_GM = "#E69F00"       # Orange: Code-Newest GMRES
    C_KEFF = "#009E73"     # Green: Code-Newest K_eff / Yukawa cutoff
    C_CN = "#D55E00"       # Vermilion: Code-New (old quadrature / 2M)
    C_KSITE = "#CC79A7"    # Magenta: Fixed-site K_site

    # ------------------------------------------------------------------
    # Fig 1: Step 1 — Multipoles Q_{lm} vs Nq and p
    # ------------------------------------------------------------------
    r1a = read_csv(data_dir / "exp1a_multipoles_vs_Nq.csv")
    r1b = read_csv(data_dir / "exp1b_multipoles_vs_p.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    nqs = [r["Nq"] for r in r1a]
    plot_loglog_fit(ax, nqs, [r["code_new_cpu_s"] * 1e3 for r in r1a], name="Code-New kvadratura CPU", var_tex="N_q", color=C_CN, is_gpu=False, tail=6)
    plot_loglog_fit(ax, nqs, [r["newest_cpu_s"] * 1e3 for r in r1a], name="Code-Newest CPU", var_tex="N_q", color=C_LU, is_gpu=False, tail=6)
    plot_loglog_fit(ax, nqs, [r["newest_gpu_s"] * 1e3 for r in r1a], name="Code-Newest GPU", var_tex="N_q", color=C_LU, is_gpu=True, tail=6)
    ax.set_xlabel(r"Število točkastih nabojev $N_q$")
    ax.set_ylabel(r"Amortiziran čas na izračun $[\mathrm{ms}]$")
    ax.set_title(r"Korak 1: Multipoli $Q_{\ell m}$ od $N_q$ ($p=6, \mathcal{N}=8$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    ps = [r["p"] + 1 for r in r1b]
    plot_loglog_fit(ax, ps, [r["code_new_cpu_s"] * 1e3 for r in r1b], name="Code-New kvadratura CPU", var_tex="(p+1)", color=C_CN, is_gpu=False, tail=5)
    plot_loglog_fit(ax, ps, [r["newest_cpu_s"] * 1e3 for r in r1b], name="Code-Newest CPU", var_tex="(p+1)", color=C_LU, is_gpu=False, tail=6)
    plot_loglog_fit(ax, ps, [r["newest_gpu_s"] * 1e3 for r in r1b], name="Code-Newest GPU", var_tex="(p+1)", color=C_LU, is_gpu=True, tail=5)
    ax.set_xlabel(r"Red razvoja $p+1$")
    ax.set_ylabel(r"Amortiziran čas na izračun $[\mathrm{ms}]$")
    ax.set_title(r"Korak 1: Multipoli $Q_{\ell m}$ od $p$ ($N_q=1024, \mathcal{N}=8$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    save_fig(fig, img_dirs, "fig1_multipoles_loglog.png")

    # ------------------------------------------------------------------
    # Fig 2: Step 2 — Translation matrix assembly vs N and p
    # ------------------------------------------------------------------
    r2a = read_csv(data_dir / "exp2a_assembly_vs_N.csv")
    r2b = read_csv(data_dir / "exp2b_assembly_vs_p.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    Ns = [r["N"] for r in r2a]
    plot_loglog_fit(ax, Ns, [r["code_new_cpu_s"] * 1e3 for r in r2a], name="Code-New kvadratura CPU", var_tex=r"\mathcal{N}", color=C_CN, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns, [r["newest_cpu_s"] * 1e3 for r in r2a], name="Code-Newest Gaunt CPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns, [r["newest_gpu_s"] * 1e3 for r in r2a], name="Code-Newest Gaunt GPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=True, tail=5)
    ax.set_xlabel(r"Število krogel $\mathcal{N}$")
    ax.set_ylabel(r"Amortiziran čas sestave $T$ $[\mathrm{ms}]$")
    ax.set_title(r"Korak 2: Sestava matrike $T$ od $\mathcal{N}$ ($p=5$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    ps = [r["p"] + 1 for r in r2b]
    plot_loglog_fit(ax, ps, [r["code_new_cpu_s"] * 1e3 for r in r2b], name="Code-New kvadratura CPU", var_tex="(p+1)", color=C_CN, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["newest_cpu_s"] * 1e3 for r in r2b], name="Code-Newest Gaunt CPU", var_tex="(p+1)", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["newest_gpu_s"] * 1e3 for r in r2b], name="Code-Newest Gaunt GPU", var_tex="(p+1)", color=C_LU, is_gpu=True, tail=4)
    ax.set_xlabel(r"Red razvoja $p+1$")
    ax.set_ylabel(r"Amortiziran čas sestave $T$ $[\mathrm{ms}]$")
    ax.set_title(r"Korak 2: Sestava matrike $T$ od $p$ ($\mathcal{N}=8$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    save_fig(fig, img_dirs, "fig2_assembly_loglog.png")

    # ------------------------------------------------------------------
    # Fig 3: Case (a) FULL End-to-End (Code-Newest vs Code-New)
    # ------------------------------------------------------------------
    r3a = read_csv(data_dir / "exp3a_case_a_vs_N.csv")
    r3b = read_csv(data_dir / "exp3b_case_a_vs_p.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    Ns = [r["N"] for r in r3a]
    plot_loglog_fit(ax, Ns, [r["code_new_full_cpu_s"] * 1e3 for r in r3a], name="Code-New celoten CPU", var_tex=r"\mathcal{N}", color=C_CN, is_gpu=False, tail=4)
    plot_loglog_fit(ax, Ns, [r["code_new_full_gpu_s"] * 1e3 for r in r3a], name="Code-New celoten GPU", var_tex=r"\mathcal{N}", color=C_CN, is_gpu=True, tail=4)
    plot_loglog_fit(ax, Ns, [r["e2e_lu_cpu_s"] * 1e3 for r in r3a], name="Code-Newest LU CPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, Ns, [r["e2e_lu_gpu_s"] * 1e3 for r in r3a], name="Code-Newest LU GPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, Ns, [r["e2e_gmres_cpu_s"] * 1e3 for r in r3a], name="Code-Newest GMRES CPU", var_tex=r"\mathcal{N}", color=C_GM, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns, [r["e2e_gmres_gpu_s"] * 1e3 for r in r3a], name="Code-Newest GMRES GPU", var_tex=r"\mathcal{N}", color=C_GM, is_gpu=True, tail=5)
    ax.set_xlabel(r"Število krogel $\mathcal{N}$")
    ax.set_ylabel(r"Celoten čas na novo geometrijo $[\mathrm{ms}]$")
    ax.set_title(r"Primer (a) celoten potek: Code-Newest proti Code-New ($p=4$)")
    ax.set_ylim(0.08, 1.5e4)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.94)

    ax = axes[1]
    ps = [r["p"] + 1 for r in r3b]
    plot_loglog_fit(ax, ps, [r["code_new_full_cpu_s"] * 1e3 for r in r3b], name="Code-New celoten CPU", var_tex="(p+1)", color=C_CN, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["code_new_full_gpu_s"] * 1e3 for r in r3b], name="Code-New celoten GPU", var_tex="(p+1)", color=C_CN, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps, [r["e2e_lu_cpu_s"] * 1e3 for r in r3b], name="Code-Newest LU CPU", var_tex="(p+1)", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["e2e_lu_gpu_s"] * 1e3 for r in r3b], name="Code-Newest LU GPU", var_tex="(p+1)", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps, [r["e2e_gmres_cpu_s"] * 1e3 for r in r3b], name="Code-Newest GMRES CPU", var_tex="(p+1)", color=C_GM, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["e2e_gmres_gpu_s"] * 1e3 for r in r3b], name="Code-Newest GMRES GPU", var_tex="(p+1)", color=C_GM, is_gpu=True, tail=4)
    ax.set_xlabel(r"Red razvoja $p+1$")
    ax.set_ylabel(r"Celoten čas na novo geometrijo $[\mathrm{ms}]$")
    ax.set_title(r"Primer (a) celoten potek od $p$ ($\mathcal{N}=8$)")
    ax.set_ylim(0.06, 8e3)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.94)
    save_fig(fig, img_dirs, "fig3_case_a_end_to_end_loglog.png")

    # ------------------------------------------------------------------
    # Fig 4: Case (a) Pure linear solver scaling (LU vs GMRES)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    plot_loglog_fit(ax, Ns, [r["solver_lu_cpu_s"] * 1e3 for r in r3a], name="LU ($M$) CPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, Ns, [r["solver_lu_gpu_s"] * 1e3 for r in r3a], name="LU ($M$) GPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, Ns, [r["solver_gmres_cpu_s"] * 1e3 for r in r3a], name="GMRES ($M$) CPU", var_tex=r"\mathcal{N}", color=C_GM, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns, [r["solver_gmres_gpu_s"] * 1e3 for r in r3a], name="GMRES ($M$) GPU", var_tex=r"\mathcal{N}", color=C_GM, is_gpu=True, tail=5)
    ax.set_xlabel(r"Število krogel $\mathcal{N}$")
    ax.set_ylabel(r"Čas samega reševalnika $[\mathrm{ms}]$")
    ax.set_title(r"Reševalnik sistema: LU ($\mathcal{N}^3$) proti GMRES ($\mathcal{N}^2$), $p=4$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    plot_loglog_fit(ax, ps, [r["solver_lu_cpu_s"] * 1e3 for r in r3b], name="LU ($M$) CPU", var_tex="(p+1)", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["solver_lu_gpu_s"] * 1e3 for r in r3b], name="LU ($M$) GPU", var_tex="(p+1)", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps, [r["solver_gmres_cpu_s"] * 1e3 for r in r3b], name="GMRES ($M$) CPU", var_tex="(p+1)", color=C_GM, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps, [r["solver_gmres_gpu_s"] * 1e3 for r in r3b], name="GMRES ($M$) GPU", var_tex="(p+1)", color=C_GM, is_gpu=True, tail=4)
    ax.set_xlabel(r"Red razvoja $p+1$")
    ax.set_ylabel(r"Čas samega reševalnika $[\mathrm{ms}]$")
    ax.set_title(r"Reševalnik sistema: LU ($p^6$) proti GMRES ($p^4$), $\mathcal{N}=8$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    save_fig(fig, img_dirs, "fig4_case_a_solvers_loglog.png")

    # ------------------------------------------------------------------
    # Fig 5: Case (b) Fixed geometry — LU_M, K_eff, K_site vs Code-New LU_2M
    # ------------------------------------------------------------------
    r4a = read_csv(data_dir / "exp4a_case_b_vs_N.csv")
    r4b = read_csv(data_dir / "exp4b_case_b_vs_p.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    Ns4 = [r["N"] for r in r4a]
    plot_loglog_fit(ax, Ns4, [r["code_new_lu_2M_cpu_s"] * 1e6 for r in r4a], name="Code-New LU ($2M$) CPU", var_tex=r"\mathcal{N}", color=C_CN, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns4, [r["code_new_lu_2M_gpu_s"] * 1e6 for r in r4a], name="Code-New LU ($2M$) GPU", var_tex=r"\mathcal{N}", color=C_CN, is_gpu=True, tail=5)
    plot_loglog_fit(ax, Ns4, [r["lu_M_cpu_s"] * 1e6 for r in r4a], name="Code-Newest LU ($M$) CPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns4, [r["lu_M_gpu_s"] * 1e6 for r in r4a], name="Code-Newest LU ($M$) GPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=True, tail=5)
    plot_loglog_fit(ax, Ns4, [r["keff_cpu_s"] * 1e6 for r in r4a], name=r"$K_{\mathrm{eff}}$ CPU", var_tex=r"\mathcal{N}", color=C_KEFF, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns4, [r["keff_gpu_s"] * 1e6 for r in r4a], name=r"$K_{\mathrm{eff}}$ GPU", var_tex=r"\mathcal{N}", color=C_KEFF, is_gpu=True, tail=5)
    plot_loglog_fit(ax, Ns4, [r["ksite_cpu_s"] * 1e6 for r in r4a], name=r"$K_{\mathrm{site}}$ CPU", var_tex=r"\mathcal{N}", color=C_KSITE, is_gpu=False, tail=5)
    plot_loglog_fit(ax, Ns4, [r["ksite_gpu_s"] * 1e6 for r in r4a], name=r"$K_{\mathrm{site}}$ GPU", var_tex=r"\mathcal{N}", color=C_KSITE, is_gpu=True, tail=5)
    ax.set_xlabel(r"Število krogel $\mathcal{N}$ ($N_q = 8\mathcal{N}$)")
    ax.set_ylabel(r"Amortiziran čas na evalvacijo $[\mu\mathrm{s}]$")
    ax.set_title(r"Primer (b): Fiksna geometrija od $\mathcal{N}$ ($p=4$)")
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    ax = axes[1]
    ps4 = [r["p"] + 1 for r in r4b]
    plot_loglog_fit(ax, ps4, [r["code_new_lu_2M_cpu_s"] * 1e6 for r in r4b], name="Code-New LU ($2M$) CPU", var_tex="(p+1)", color=C_CN, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps4, [r["code_new_lu_2M_gpu_s"] * 1e6 for r in r4b], name="Code-New LU ($2M$) GPU", var_tex="(p+1)", color=C_CN, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps4, [r["lu_M_cpu_s"] * 1e6 for r in r4b], name="Code-Newest LU ($M$) CPU", var_tex="(p+1)", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps4, [r["lu_M_gpu_s"] * 1e6 for r in r4b], name="Code-Newest LU ($M$) GPU", var_tex="(p+1)", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps4, [r["keff_cpu_s"] * 1e6 for r in r4b], name=r"$K_{\mathrm{eff}}$ CPU", var_tex="(p+1)", color=C_KEFF, is_gpu=False, tail=4)
    plot_loglog_fit(ax, ps4, [r["keff_gpu_s"] * 1e6 for r in r4b], name=r"$K_{\mathrm{eff}}$ GPU", var_tex="(p+1)", color=C_KEFF, is_gpu=True, tail=4)
    plot_loglog_fit(ax, ps4, [r["ksite_cpu_s"] * 1e6 for r in r4b], name=r"$K_{\mathrm{site}}$ CPU", var_tex="(p+1)", color=C_KSITE, is_gpu=False, tail=6, fit_full_span=True)
    plot_loglog_fit(ax, ps4, [r["ksite_gpu_s"] * 1e6 for r in r4b], name=r"$K_{\mathrm{site}}$ GPU", var_tex="(p+1)", color=C_KSITE, is_gpu=True, tail=6, fit_full_span=True)
    ax.set_xlabel(r"Red razvoja $p+1$")
    ax.set_ylabel(r"Amortiziran čas na evalvacijo $[\mu\mathrm{s}]$")
    ax.set_title(r"Primer (b): Fiksna geometrija od $p$ ($\mathcal{N}=8, N_q=64$)")
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)
    save_fig(fig, img_dirs, "fig5_case_b_fixed_geom_loglog.png")

    # ------------------------------------------------------------------
    # Fig 6: Yukawa cutoff (log-log fitted) & Two-cluster binding stability
    # ------------------------------------------------------------------
    r5 = read_csv(data_dir / "exp5_yukawa_cutoff.csv")
    rtc = read_csv(data_dir / "two_cluster_vs_code_new.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax = axes[0]
    Ns5 = [r["N"] for r in r5]
    plot_loglog_fit(ax, Ns5, [r["dense_cpu_s"] * 1e6 for r in r5], name="Gosti $Tv$ CPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=False, tail=4)
    plot_loglog_fit(ax, Ns5, [r["dense_gpu_s"] * 1e6 for r in r5], name="Gosti $Tv$ GPU", var_tex=r"\mathcal{N}", color=C_LU, is_gpu=True, tail=4)
    plot_loglog_fit(ax, Ns5, [r["cutoff_cpu_s"] * 1e6 for r in r5], name="Yukawa cutoff CPU", var_tex=r"\mathcal{N}", color=C_KEFF, is_gpu=False, tail=4)
    plot_loglog_fit(ax, Ns5, [r["cutoff_gpu_s"] * 1e6 for r in r5], name="Yukawa cutoff GPU", var_tex=r"\mathcal{N}", color=C_KEFF, is_gpu=True, tail=4)
    ax.set_xlabel(r"Število krogel $\mathcal{N}$ ($p=2, \kappa=0.2\,\mathrm{\AA}^{-1}, r_{\mathrm{cut}}=32\,\mathrm{\AA}$)")
    ax.set_ylabel(r"Amortiziran čas produkta $Tv$ $[\mu\mathrm{s}]$")
    ax.set_title(r"Yukawa cutoff v Code-Newest: $\mathcal{O}(\mathcal{N}^2) \to \mathcal{O}(\mathcal{N})$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    ax = axes[1]
    gaps = [r["surface_gap_A"] for r in rtc]
    rel_err = [max(r["rel_diff_code_new_vs_newest"], 1e-16) for r in rtc]
    it_p = [r["gmres_iters_precond"] for r in rtc]
    it_np = [r["gmres_iters_noprecond"] for r in rtc]
    ax.semilogy(gaps, rel_err, linestyle="none", marker="o", color=C_CN, markersize=DOT_SIZE, label=r"Rel. napaka Code-New proti Code-Newest ($\Delta b$)")
    # Exponential trend fit on log(rel_err) vs gap for gaps >= 4
    g_arr = np.asarray(gaps)
    e_arr = np.asarray(rel_err)
    m_fit = g_arr >= 4.0
    if np.sum(m_fit) >= 2:
        sl, ic = np.polyfit(g_arr[m_fit], np.log(e_arr[m_fit]), 1)
        g_line = np.linspace(g_arr[m_fit][0], g_arr[-1], 50)
        ax.semilogy(g_line, np.exp(ic + sl * g_line), "-", color=C_CN, linewidth=LINE_THICKNESS, alpha=0.85)
    ax.set_xlabel(r"Površinska reža med skupkoma $d_{\mathrm{surf}}\;[\mathrm{\AA}]$")
    ax.set_ylabel(r"Relativna napaka naivnega Code-New", color=C_CN)
    ax.tick_params(axis="y", labelcolor=C_CN)
    ax.set_title(r"Dva skupka ($4+4, p=4$): stabilnost in predpogojevalnik")

    ax2 = ax.twinx()
    ax2.plot(gaps, it_np, linestyle="none", marker="s", color=C_GM, markersize=DOT_SIZE, markerfacecolor="white", markeredgewidth=0.95 * LINE_THICKNESS, label=r"GMRES iteracije (brez predpogojevalnika)")
    ax2.plot(gaps, it_p, linestyle="none", marker="^", color=C_LU, markersize=DOT_SIZE, label=r"GMRES iteracije (blokovno-diag. predpog.)")
    ax2.set_ylabel(r"Število iteracij GMRES ($10^{-12}$)", color=C_LU)
    ax2.tick_params(axis="y", labelcolor=C_LU)
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.6, frameon=True, framealpha=0.95)
    save_fig(fig, img_dirs, "fig6_cutoff_and_two_cluster.png")
    print("Saved 6 fitted log-log figures.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--extra-img-dir", default=None)
    args = parser.parse_args()
    dirs = [Path(args.img_dir)]
    if args.extra_img_dir:
        dirs.append(Path(args.extra_img_dir))
    make_all_plots(Path(args.data_dir), dirs)


if __name__ == "__main__":
    main()
