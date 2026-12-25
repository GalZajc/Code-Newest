from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# Plot style parameters (codex.md: thin lines, small dots, LaTeX math labels)
# =============================================================================
BASE_LINE = 1.0  #LINETHICKNESS
BASE_DOT = 3.2   #DOT SIZE

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_pconv2_2026-12-18_14-02-32_689878e1"
    / "p_convergence_two_clusters_2026-12-18_14-02-38"
)
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "mathtext.fontset": "stixsans",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5 * BASE_LINE,
        "axes.linewidth": 0.75 * BASE_LINE,
    })

    raw = load_csv(DATA_DIR / "p_convergence_raw.csv")
    summary = load_csv(DATA_DIR / "p_convergence_summary.csv")

    gaps_meta = [
        ("short", r"Kratka razdalja ($g = 1.0\,\mathrm{\AA} = 0.125\,\lambda_D$)", "#c0392b", "o"),
        ("medium", r"Srednja razdalja ($g = 8.0\,\mathrm{\AA} = 1.0\,\lambda_D$)", "#2471a3", "s"),
        ("long", r"Velika razdalja ($g = 24.0\,\mathrm{\AA} = 3.0\,\lambda_D$)", "#1e8449", "^"),
    ]

    # -------------------------------------------------------------------------
    # Figure 1: Relative error of two-cluster binding energy dE(p) for all 3 gaps
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=240)

    cluster_ids = sorted({int(r["cluster_idx"]) for r in raw})
    for gap_key, label, color, marker in gaps_meta:
        # Individual ensemble members (thin translucent curves)
        for cid in cluster_ids:
            sub_c = sorted(
                [r for r in raw if r["gap_label"] == gap_key and int(r["cluster_idx"]) == cid],
                key=lambda x: int(x["p"]),
            )
            ps = np.array([int(r["p"]) for r in sub_c])
            errs = np.array([max(float(r["rel_err_dE_fp64"]), 1e-13) for r in sub_c])
            ax.semilogy(
                ps, errs,
                color=color,
                linewidth=0.45 * BASE_LINE,
                alpha=0.22,
                zorder=1,
            )

        # Ensemble median in float64
        sub_s = sorted([r for r in summary if r["gap_label"] == gap_key], key=lambda x: int(x["p"]))
        ps = np.array([int(r["p"]) for r in sub_s])
        med64 = np.array([max(float(r["med_rel_err_dE_fp64"]), 1e-13) for r in sub_s])
        med32 = np.array([max(float(r["med_rel_err_dE_fp32"]), 1e-13) for r in sub_s])

        ax.semilogy(
            ps, med64,
            color=color,
            linewidth=1.35 * BASE_LINE,
            marker=marker,
            markersize=1.05 * BASE_DOT,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.4 * BASE_LINE,
            label=label,
            zorder=4,
        )
        # Overlay float32 median as dashed thin curve
        ax.semilogy(
            ps, med32,
            color=color,
            linewidth=0.85 * BASE_LINE,
            linestyle="--",
            alpha=0.85,
            zorder=3,
        )

    # Dummy legend entries for float32 dashed line & ensemble thin lines
    ax.semilogy([], [], color="#444444", linewidth=0.45 * BASE_LINE, alpha=0.45,
                label=r"Posamezni naključni skupki ($N_{\mathrm{ens}} = 8$, fp64)")
    ax.semilogy([], [], color="#444444", linewidth=0.85 * BASE_LINE, linestyle="--",
                label=r"Mediana v float32 (šum $\sim 10^{-6}$)")

    ax.set_xlabel(r"Maksimalni multipolni red $p$")
    ax.set_ylabel(r"Relativna napaka $\left|\Delta E(p) - \Delta E(p_{\mathrm{ref}})\right| / \left|\Delta E(p_{\mathrm{ref}})\right|$")
    ax.set_title(r"Konvergenca vezavne energije dveh tesno zloženih skupkov $\Delta E(p)$ ($p_{\mathrm{ref}} = 16$)")
    ax.set_xticks(range(0, 15))
    ax.set_xlim(-0.3, 14.3)
    ax.set_ylim(1e-7, 2.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()

    for dst in (IMG_DIR / "fig_p_convergence_binding.png", DATA_DIR / "fig_p_convergence_binding.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Comparison of E_int(p) and E_reac(p) relative errors across 3 gaps
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), dpi=240, sharey=True)

    panels = [
        (axes[0], "med_rel_err_Eint_fp64", "rel_err_Eint_fp64",
         r"Celotna interakcijska energija $E_{\mathrm{int}}(p)$"),
        (axes[1], "med_rel_err_Ereac_fp64", "rel_err_Ereac_fp64",
         r"Celotna reakcijska energija $E_{\mathrm{reac}}(p)$"),
    ]

    for ax, med_key, raw_key, title in panels:
        for gap_key, label, color, marker in gaps_meta:
            for cid in cluster_ids:
                sub_c = sorted(
                    [r for r in raw if r["gap_label"] == gap_key and int(r["cluster_idx"]) == cid],
                    key=lambda x: int(x["p"]),
                )
                ps = np.array([int(r["p"]) for r in sub_c])
                errs = np.array([max(float(r[raw_key]), 1e-13) for r in sub_c])
                ax.semilogy(ps, errs, color=color, linewidth=0.4 * BASE_LINE, alpha=0.18, zorder=1)

            sub_s = sorted([r for r in summary if r["gap_label"] == gap_key], key=lambda x: int(x["p"]))
            ps = np.array([int(r["p"]) for r in sub_s])
            med = np.array([max(float(r[med_key]), 1e-13) for r in sub_s])
            ax.semilogy(
                ps, med,
                color=color,
                linewidth=1.25 * BASE_LINE,
                marker=marker,
                markersize=0.95 * BASE_DOT,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.35 * BASE_LINE,
                label=label,
                zorder=4,
            )
        ax.set_xlabel(r"Maksimalni multipolni red $p$")
        ax.set_title(title)
        ax.set_xticks(range(0, 15, 2))
        ax.set_xlim(-0.3, 14.3)
        ax.set_ylim(1e-7, 2.0)

    axes[0].set_ylabel(r"Relativna napaka $|E(p) - E(p_{\mathrm{ref}})| / |E(p_{\mathrm{ref}})|$")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=8.0)
    fig.tight_layout()

    for dst in (IMG_DIR / "fig_p_convergence_energies.png", DATA_DIR / "fig_p_convergence_energies.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)
    print("Saved 2D plots to", IMG_DIR)


if __name__ == "__main__":
    main()
