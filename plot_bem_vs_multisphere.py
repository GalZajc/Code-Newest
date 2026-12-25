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
    / "GAREY_bemvsms3_2026-12-18_14-56-17_9bd16a8e"
    / "bem_vs_multisphere_two_3sphere_clusters_2026-12-18_14-56-29"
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
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.8,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "mathtext.fontset": "stixsans",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5 * BASE_LINE,
        "axes.linewidth": 0.75 * BASE_LINE,
    })

    conv = load_csv(DATA_DIR / "bem_convergence.csv")
    bench = load_csv(DATA_DIR / "bem_speed_benchmark.csv")

    # -------------------------------------------------------------------------
    # Figure 1: BEM vs MultiSphere (p=16) convergence in N_tri
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=240)

    series = [
        ("none", "float64", r"Včrtana ikosfera (\texttt{none}, fp64)".replace(r"\texttt{none}", "none"), "#c0392b", "o", "-"),
        ("area", "float64", r"Ohranjanje površine (area, fp64)", "#2471a3", "s", "-"),
        ("volume", "float64", r"Ohranjanje volumna (volume, fp64)", "#1e8449", "^", "-"),
        ("volume", "float32", r"Ohranjanje volumna (volume, fp32)", "#111111", "x", "--"),
    ]

    for ax, col_key, title, ylabel in [
        (axes[0], "rel_err_E_reac", r"Celotna reakcijska energija $E_{\mathrm{reac}}$",
         r"Relativna napaka $|E_{\mathrm{reac}}^{\mathrm{BEM}} - E_{\mathrm{reac}}^{\mathrm{ref}}| / |E_{\mathrm{reac}}^{\mathrm{ref}}|$"),
        (axes[1], "rel_err_dE", r"Vezavna energija med skupkoma $\Delta E$",
         r"Relativna napaka $|\Delta E^{\mathrm{BEM}} - \Delta E^{\mathrm{ref}}| / |\Delta E^{\mathrm{ref}}|$"),
    ]:
        for corr, dt, lbl, col, mk, ls in series:
            sub = sorted(
                [r for r in conv if r["radius_correction"] == corr and r["dtype"] == dt],
                key=lambda x: int(x["n_tri_total"]),
            )
            xs = np.array([int(r["n_tri_total"]) for r in sub], dtype=np.float64)
            ys = np.array([float(r[col_key]) for r in sub], dtype=np.float64)
            is_fp32 = dt == "float32"
            ax.loglog(
                xs, ys,
                color=col,
                linestyle=ls,
                linewidth=(0.9 if is_fp32 else 1.25) * BASE_LINE,
                marker=mk,
                markersize=(1.15 if is_fp32 else 1.0) * BASE_DOT,
                markerfacecolor=col if not is_fp32 else "none",
                markeredgecolor=col if is_fp32 else "white",
                markeredgewidth=(0.8 if is_fp32 else 0.35) * BASE_LINE,
                label=lbl,
                zorder=5 if is_fp32 else 4,
            )

        # Reference O(N_tri^-1) = O(h^2) guide line
        x_ref = np.array([150.0, 7500.0])
        if col_key == "rel_err_E_reac":
            y_ref = 35.0 / x_ref
        else:
            y_ref = 350.0 / x_ref
        ax.loglog(x_ref, y_ref, color="#777777", linestyle=":", linewidth=0.9 * BASE_LINE,
                  label=r"Teoretični naklon $\propto N_{\mathrm{tri}}^{-1} = \mathcal{O}(h^2)$")

        ax.set_xlabel(r"Skupno število trikotnikov $N_{\mathrm{tri}}$ (6 krogel)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    axes[0].legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    axes[1].legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()

    for dst in (IMG_DIR / "fig_bem_convergence.png", DATA_DIR / "fig_bem_convergence.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: BEM Speed Benchmark (CPU64 vs GPU64 vs GPU32, LU & GMRES)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=240)
    ntri = np.array([int(r["n_tri_total"]) for r in bench], dtype=np.float64)

    def get_col(key: str):
        xs, ys = [], []
        for r in bench:
            val = r.get(key, "")
            if val not in ("", None):
                xs.append(int(r["n_tri_total"]))
                ys.append(float(val))
        return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)

    speed_series = [
        ("cpu64_gmres_total_s", r"CPU fp64 (GMRES)", "#7f8c8d", "o", "--"),
        ("gpu64_lu_total_s", r"GPU fp64 (LU)", "#c0392b", "s", "-"),
        ("gpu64_gmres_total_s", r"GPU fp64 (GMRES)", "#2471a3", "^", "-"),
        ("gpu32_lu_total_s", r"GPU fp32 (LU)", "#d35400", "D", "--"),
        ("gpu32_gmres_total_s", r"GPU fp32 (GMRES)", "#1e8449", "v", "-"),
    ]
    for key, lbl, col, mk, ls in speed_series:
        xs, ys = get_col(key)
        ax.loglog(
            xs, ys,
            color=col, linestyle=ls, linewidth=1.25 * BASE_LINE,
            marker=mk, markersize=1.05 * BASE_DOT,
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35 * BASE_LINE,
            label=lbl,
        )

    ax.set_xlabel(r"Skupno število trikotnikov $N_{\mathrm{tri}}$ ($2N_{\mathrm{tri}}$ neznank)")
    ax.set_ylabel(r"Skupni čas (sestavljanje + reševanje $\Delta E$) [s]")
    ax.set_title(r"Hitrost BEM na GAREY (CPU vs RTX 3060, fp64 vs fp32)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()

    for dst in (IMG_DIR / "fig_bem_speed_fp32.png", DATA_DIR / "fig_bem_speed_fp32.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)
    print("Saved 2D BEM plots to", IMG_DIR)


if __name__ == "__main__":
    main()
