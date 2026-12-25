"""Plot exact BEM vs naive point-charge Yukawa (no dielectric) on BSA-BSA across distances & salt."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# Centralized plot style constants
# =============================================================================
BASE_LW = 1.0          #LINETHICKNESS
BASE_MS = 3.2          #DOT SIZE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "mathtext.fontset": "cm",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_bem-yuk_2026-12-21_02-54-53_51e91c34"
    / "bem_vs_naive_yukawa_bsa_2026-12-21_02-55-33"
)
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with (DATA_DIR / "bem_vs_yukawa.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    orients = [
        ("orient1_repulsive",  "(a) Odbojna lega (os $y$, rot. $90^\\circ$)"),
        ("orient2_attractive", "(b) Privlačna lega (os $z$, rot. $160^\\circ$)"),
        ("orient3_mixed",      "(c) Mešana lega (os $x$, $0^\\circ$)"),
    ]
    kappas = [
        (0.125, r"Fiziološka sol: $\kappa = 0{,}125\,\mathrm{\AA}^{-1}$ ($\sim 150\,\mathrm{mM}$, $\lambda_D = 8\,\mathrm{\AA}$)"),
        (0.050, r"Nizka sol: $\kappa = 0{,}050\,\mathrm{\AA}^{-1}$ ($\sim 25\,\mathrm{mM}$, $\lambda_D = 20\,\mathrm{\AA}$)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.9), sharex=True)

    for row_i, (kap, row_title) in enumerate(kappas):
        for col_i, (okey, col_title) in enumerate(orients):
            ax = axes[row_i, col_i]
            sub = [r for r in rows if abs(float(r["kappa_A_inv"]) - kap) < 1e-6 and r["orient"] == okey]
            sub.sort(key=lambda r: float(r["gap_A"]))
            g = np.array([float(r["gap_A"]) for r in sub])
            eb = np.array([float(r["E_bem_kJ_mol"]) for r in sub])
            ey = np.array([float(r["E_yukawa_kJ_mol"]) for r in sub])
            ed = eb - ey

            ax.axhline(0.0, color="#444444", lw=BASE_LW * 0.7, ls="-", zorder=1)
            ax.fill_between(g, ey, eb, color="#1f77b4", alpha=0.11, zorder=2)
            ax.plot(g, eb, "-o", color="#0b4f8c", lw=BASE_LW * 1.45, ms=BASE_MS, label=r"Točni BEM ($\varepsilon_{\mathrm{in}}=4$, $\kappa_{\mathrm{in}}=0$)", zorder=5)
            ax.plot(g, ey, "--s", color="#d62728", lw=BASE_LW * 1.20, ms=BASE_MS * 0.9, label=r"Naivni Yukawa (brez dielektrika)", zorder=4)
            ax.plot(g, ed, ":^", color="#2ca02c", lw=BASE_LW * 1.0, ms=BASE_MS * 0.85, label=r"Čisti vpliv dielektrika ($\Delta E_{\mathrm{BEM}} - \Delta E_{\mathrm{Yuk}}$)", zorder=3)

            # Highlight key physical phenomena cleanly
            if row_i == 0 and col_i == 0:
                ax.annotate(r"$\mathbf{1{,}5\times}$ večje" + "\ntudi pri $30\\,\\mathrm{\\AA}$!",
                            xy=(12.0, eb[5]), xytext=(16.5, 2.05),
                            fontsize=7.2, color="#0b4f8c", ha="center",
                            arrowprops=dict(arrowstyle="->", lw=0.7, color="#0b4f8c"),
                            bbox=dict(boxstyle="round,pad=0.2", fc="#eef6fc", ec="#0b4f8c", lw=0.55))
            elif row_i == 0 and col_i == 1:
                ax.axvspan(4.0, 12.5, color="#d62728", alpha=0.07, zorder=1)
                ax.annotate("Napačen predznak\nnaivne Yukawa!",
                            xy=(8.8, -0.04), xytext=(21.5, -0.30),
                            fontsize=6.9, color="#a01010", ha="center", fontweight="bold",
                            arrowprops=dict(arrowstyle="->", lw=0.7, color="#a01010"),
                            bbox=dict(boxstyle="round,pad=0.2", fc="#fff4f4", ec="#d62728", lw=0.55))
            elif row_i == 0 and col_i == 2:
                ax.annotate("Obrat predznaka\n(desolvacija)",
                            xy=(4.5, eb[2]), xytext=(15.0, -0.34),
                            fontsize=7.0, color="#1a6e1a", ha="center",
                            arrowprops=dict(arrowstyle="->", lw=0.7, color="#1a6e1a"))
            elif row_i == 1 and col_i == 1:
                ax.annotate(r"Naivni Yukawa $\mathbf{2{,}2\times}$" + "\npreceni odboj",
                            xy=(6.5, ey[3]), xytext=(16.5, 0.98),
                            fontsize=7.0, color="#a01010", ha="center",
                            arrowprops=dict(arrowstyle="->", lw=0.7, color="#a01010"))

            if row_i == 0:
                ax.set_title(col_title)
            if row_i == 1:
                ax.set_xlabel(r"Površinski razmik $g$ [$\mathrm{\AA}$]")
            if col_i == 0:
                ax.set_ylabel(r"$\Delta E$ [$\mathrm{kJ/mol}$]" + "\n" + (r"($\kappa=0{,}125\,\mathrm{\AA}^{-1}$)" if row_i == 0 else r"($\kappa=0{,}050\,\mathrm{\AA}^{-1}$)"))
            ax.set_xlim(1.2, 31.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, framealpha=0.95)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    p_img = IMG_DIR / "fig_bem_vs_yukawa_bsa.png"
    fig.savefig(p_img, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_img, DATA_DIR / "fig_bem_vs_yukawa_bsa.png")
    plt.close(fig)
    print(f"Saved: {p_img}")


if __name__ == "__main__":
    main()
