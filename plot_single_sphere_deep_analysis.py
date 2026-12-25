"""Generate all 5 publication-quality 2D figures for the Deep Single-Sphere Optimization Report."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LINE_THICKNESS = 1.15  # LINETHICKNESS
DOT_SIZE = 3.8  # DOT SIZE

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PROJECT_ROOT / "OUTPUT"
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def find_latest_run() -> Path:
    cands = sorted(OUT_ROOT.glob("GAREY_one-sph-deep_*/single_sphere_deep_analysis_*"))
    if not cands:
        cands = sorted(OUT_ROOT.glob("single_sphere_deep_analysis_*"))
    if not cands:
        raise FileNotFoundError("No single_sphere_deep_analysis output found")
    return cands[-1]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_both(fig: plt.Figure, run_dir: Path, name: str) -> None:
    p1 = IMG_DIR / name
    fig.savefig(p1, dpi=220, bbox_inches="tight", pad_inches=0.06)
    shutil.copy2(p1, run_dir / name)
    plt.close(fig)
    print(f"Saved: {p1}")


def main() -> None:
    run_dir = find_latest_run()
    print(f"Using run_dir: {run_dir}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.3,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
        "legend.fontsize": 7.9,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linewidth": 0.6,
    })

    # =========================================================================
    # FIG 1: Hessian Eigenvalue Spectrum & Coordinate Rescaling
    # =========================================================================
    h_rows = load_csv(run_dir / "rescaling_hessian.csv")
    h_eigs = summary["hessian_eigs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=220)

    eigs_to_plot = [
        ("physical_unscaled_A_e", r"Neskalirano $(x\,[\mathrm{\AA}], q\,[e])$", "#DC2626", "--", "s"),
        ("tanh_alpha_q=1.00", r"Brezdim. $\tanh(r/R),\ \alpha_q = 1$", "#D97706", "-.", "^"),
        (f"tanh_alpha_q={summary['opt_q_scale']:.2f}", rf"Optimalno $\alpha_q = {summary['opt_q_scale']:.2f}$", "#0E7490", "-", "o"),
        ("tanh_diag_hessian_equil", r"Diagonalno uravnotežen Hessian", "#111827", "-", "D"),
    ]
    seen = set()
    idx_eig = np.arange(1, 24)
    for k, lbl, col, ls, mk in eigs_to_plot:
        if k in seen or k not in h_eigs:
            continue
        seen.add(k)
        ev = sorted(h_eigs[k], reverse=True)
        ev_norm = [v / max(ev[0], 1e-30) for v in ev]
        ax1.plot(idx_eig, ev_norm, linestyle=ls, color=col, lw=LINE_THICKNESS * 1.1, marker=mk, ms=DOT_SIZE * 0.85, label=lbl)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 5, 10, 15, 20, 23])
    ax1.set_xlabel(r"Indeks lastne vrednosti Hessiana $i$ ($D = 23$)")
    ax1.set_ylabel(r"Normalizirana lastna vrednost $\lambda_i / \lambda_{\max}$")
    ax1.set_title(r"(a) Spekter Hessiana $\nabla^2\mathcal{L}$ v točnem minimumu ($n=6$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    tanh_rows = [r for r in h_rows if r["scaling_name"].startswith("tanh_alpha_q=")]
    alphas = [float(r["charge_scale"]) for r in tanh_rows]
    adam_med = [float(r["adam160_med_rel_rmse"]) for r in tanh_rows]
    lbfgs_med = [float(r["lbfgs_med_rel_rmse"]) for r in tanh_rows]
    conds = [float(r["condition_number"]) for r in tanh_rows]

    ax2.plot(alphas, adam_med, "-", color="#DC2626", lw=LINE_THICKNESS * 1.15, marker="o", ms=DOT_SIZE, label=r"Adam ($160$ kor.) — $\tanh(r/R)$")
    ax2.plot(alphas, lbfgs_med, "-", color="#0E7490", lw=LINE_THICKNESS * 1.15, marker="s", ms=DOT_SIZE, label=r"L-BFGS-B ($140$ kor.) — $\tanh(r/R)$")
    # Also show unscaled & diag-equilibrated horizontal lines for both optimizers
    r_unsc = next(r for r in h_rows if r["scaling_name"] == "physical_unscaled_A_e")
    r_eq = next(r for r in h_rows if r["scaling_name"] == "tanh_diag_hessian_equil")
    ax2.axhline(float(r_unsc["adam160_med_rel_rmse"]), color="#DC2626", ls=":", lw=LINE_THICKNESS, alpha=0.8, label=r"Adam — neskalirano $(x\,[\mathrm{\AA}], q)$")
    ax2.axhline(float(r_eq["adam160_med_rel_rmse"]), color="#111827", ls="--", lw=LINE_THICKNESS, alpha=0.7, label=r"Adam — diag. Hessian")
    ax2.axhline(float(r_unsc["lbfgs_med_rel_rmse"]), color="#0E7490", ls=":", lw=LINE_THICKNESS, alpha=0.85, label=r"L-BFGS-B — neskalirano $(x\,[\mathrm{\AA}], q)$")
    ax2.axhline(float(r_eq["lbfgs_med_rel_rmse"]), color="#111827", ls="-.", lw=LINE_THICKNESS * 1.1, alpha=0.9, label=r"L-BFGS-B — diag. Hessian ($1.1\times 10^{-5}$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylim(6.5e-6, 1.3e-2)
    ax2.set_xlabel(r"Relativno reskaliranje naboja $\alpha_q$ ($q = \alpha_q \tilde{q}$)")
    ax2.set_ylabel(r"Mediana končne relativne $\mathrm{RMSE}$")
    ax2.set_title(r"(b) Vpliv reskaliranja koordinat na Adam in L-BFGS-B")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.015, 0.855), frameon=True, framealpha=0.94, fontsize=7.0, ncol=2, columnspacing=0.9)

    fig.tight_layout()
    save_both(fig, run_dir, "fig_1sph_rescaling_hessian.png")

    # =========================================================================
    # FIG 2: 2D Landscape Slices (Random Wide, Hessian Canyon, Double-Well)
    # =========================================================================
    sl = np.load(run_dir / "landscape_slices.npz")
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15), dpi=220)

    def plot_log_slice(ax, x_vals, y_vals, grid, title, xlabel, ylabel, markers=None):
        z = np.log10(np.maximum(grid, 1.0e-5))
        im = ax.imshow(
            z.T, origin="lower", extent=[x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]],
            aspect="auto", cmap="viridis",
        )
        cs = ax.contour(x_vals, y_vals, z.T, levels=8, colors="white", linewidths=0.45, alpha=0.55)
        if markers:
            for mx, my, mcol, mk, mlbl in markers:
                ax.scatter([mx], [my], s=42, color=mcol, marker=mk, edgecolors="black", linewidths=0.6, zorder=5, label=mlbl)
        ax.set_title(title, fontsize=9.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(r"$\log_{10}(\mathrm{rel.\ RMSE})$", fontsize=8.5)

    plot_log_slice(
        axes[0], sl["a_glob"], sl["a_glob"], sl["slice_random_wide"],
        r"(a) Naključni 2D prerez skozi $\theta^\star$",
        r"Smer $\alpha$ (brezdim.)", r"Smer $\beta$ (brezdim.)",
        [(0.0, 0.0, "white", "*", r"Točni min. $\theta^\star$")],
    )
    axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.88)

    plot_log_slice(
        axes[1], sl["a_canyon"], sl["a_canyon"], sl["slice_canyon"],
        r"(b) Kanjon: najmehkejša proti najtrši smeri",
        r"Najmehkejši lastni vektor $v_{\min}$", r"Najtrši lastni vektor $v_{\max}$",
        [(0.0, 0.0, "white", "*", r"$\theta^\star$")],
    )

    dw_d = float(sl["dw_dist"])
    plot_log_slice(
        axes[2], sl["a_dw"], sl["b_dw"], sl["slice_double_well"],
        r"(c) Pregrada med $\theta^\star$ in lažnim minimumom",
        r"Os $\theta^\star \to \theta_{\mathrm{loc}}$", r"Pravokotna smer",
        [(0.0, 0.0, "white", "*", r"Globalni $\theta^\star$"), (dw_d, 0.0, "#F59E0B", "o", r"Lokalni $\theta_{\mathrm{loc}}$")],
    )
    axes[2].legend(loc="upper right", fontsize=7.4, framealpha=0.88)

    fig.tight_layout()
    save_both(fig, run_dir, "fig_1sph_landscape_slices.png")

    # =========================================================================
    # FIG 3: Local Basin Radius (S=30 vs S=120) & Multi-Start Minima Census
    # =========================================================================
    bsum = summary["basin_summary"]
    c_rows = load_csv(run_dir / "minima_census.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=220)

    b30 = bsum["S=30"]
    b120 = bsum["S=120"]
    ax1.plot(b30["sigmas"], [100.0 * x for x in b30["recovery_rates"]], "--", color="#D97706", lw=LINE_THICKNESS * 1.1, marker="s", ms=DOT_SIZE, label=rf"$S = 30$ orientacij ($\sigma_{{50}} = {b30['sigma_50']:.3f}$)")
    ax1.plot(b120["sigmas"], [100.0 * x for x in b120["recovery_rates"]], "-", color="#0E7490", lw=LINE_THICKNESS * 1.25, marker="o", ms=DOT_SIZE, label=rf"$S = 120$ orientacij ($\sigma_{{50}} = {b120['sigma_50']:.3f}$)")
    ax1.axhline(50.0, color="#6B7280", ls=":", lw=0.85)
    ax1.axvline(b30["sigma_50"], color="#D97706", ls=":", lw=0.85, alpha=0.8)
    ax1.axvline(b120["sigma_50"], color="#0E7490", ls=":", lw=0.85, alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_ylim(-5, 108)
    ax1.set_xlabel(r"Začetni izmik $\sigma = \sigma_r/R = \sigma_q\,[e]$")
    ax1.set_ylabel(r"Uspešnost vrnitve v točni minimum $\theta^\star$ $[\%]$")
    ax1.set_title(r"(a) Polmer lokalne kotline privlačnosti ($n=6$, $16$ ponovitev/točko)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): sorted final energies of all random multi-start L-BFGS runs for n=3, 4, 6
    colors_c = {3: "#7C3AED", 4: "#D97706", 6: "#0E7490"}
    markers_c = {3: "^", 4: "s", 6: "o"}
    for nc in (3, 4, 6):
        vals = sorted([max(float(r["rel_rmse"]), 1e-7) for r in c_rows if int(r["n_charges"]) == nc])
        frac_x = np.linspace(0.0, 100.0, len(vals))
        cs_info = summary["census_summary"][f"n={nc}"]
        ax2.plot(
            frac_x, vals, "-", color=colors_c[nc], lw=LINE_THICKNESS * 1.15,
            marker=markers_c[nc], ms=DOT_SIZE * 0.75, markevery=max(1, len(vals) // 12),
            label=rf"$n = {nc}$ ($M={cs_info['M_starts']}$, različnih min.: ${cs_info['K_distinct_observed']}$)",
        )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Urejeni naključni zagoni L-BFGS-B (percentil) $[\%]$")
    ax2.set_ylabel(r"Končna relativna $\mathrm{RMSE}$ lokalnega minimuma")
    ax2.set_title(r"(b) Popis lokalnih minimumov iz naključnih zagonov")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, run_dir, "fig_1sph_basin_and_census.png")

    # =========================================================================
    # FIG 4: Single Trajectory Trace & Global Optimizers Head-to-Head
    # =========================================================================
    tr_rows = load_csv(run_dir / "single_trajectory_trace.csv")
    gc_rows = load_csv(run_dir / "global_optimizers_curves.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=220)

    ev_a = [int(r["eval"]) for r in tr_rows if r["stage"] == "Adam"]
    err_a = [max(float(r["rel_rmse"]), 1e-8) for r in tr_rows if r["stage"] == "Adam"]
    gn_a = [max(float(r["grad_norm"]), 1e-10) for r in tr_rows if r["stage"] == "Adam"]
    ev_l = [int(r["eval"]) for r in tr_rows if r["stage"] == "L-BFGS-B"]
    err_l = [max(float(r["rel_rmse"]), 1e-8) for r in tr_rows if r["stage"] == "L-BFGS-B"]
    gn_l = [max(float(r["grad_norm"]), 1e-10) for r in tr_rows if r["stage"] == "L-BFGS-B"]

    ax1.plot(ev_a, err_a, "-", color="#D97706", lw=LINE_THICKNESS * 1.2, label=r"Rel. RMSE (faza Adam)")
    ax1.plot(ev_l, err_l, "-", color="#0E7490", lw=LINE_THICKNESS * 1.3, label=r"Rel. RMSE (faza L-BFGS-B)")
    ax1.plot(ev_a + ev_l, gn_a + gn_l, ":", color="#6B7280", lw=LINE_THICKNESS * 0.9, label=r"Norma gradienta $\|\nabla \mathcal{L}\|$")
    if ev_a:
        ax1.axvline(ev_a[-1], color="#111827", ls="--", lw=0.8, alpha=0.7)
        ax1.text(ev_a[-1] + 5, max(err_a) * 0.7, "Preklop na\nL-BFGS-B", fontsize=7.8, color="#111827")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Število ovrednotenj ciljne funkcije")
    ax1.set_ylabel(r"Relativna $\mathrm{RMSE}$ / norma gradienta")
    ax1.set_title(r"(a) Tipičen potek minimizacije: Adam $\to$ L-BFGS-B")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    g_styles = [
        ("Multistart L-BFGS-B", "#0E7490", "-", "o"),
        ("Multistart Adam+L-BFGS", "#059669", "--", "s"),
        ("Basin-Hopping (grad)", "#7C3AED", "-.", "D"),
        ("Diff. Evolution + L-BFGS", "#D97706", "-", "^"),
        ("Dual Annealing + L-BFGS", "#DC2626", ":", "v"),
    ]
    for mname, col, ls, mk in g_styles:
        sub = [r for r in gc_rows if r["method"] == mname]
        if not sub:
            continue
        ts = [float(r["time_s"]) for r in sub]
        ys = [max(float(r["best_train_rel_rmse"]), 1e-8) for r in sub]
        ax2.plot(ts, ys, linestyle=ls, color=col, lw=LINE_THICKNESS * 1.15, marker=mk, ms=DOT_SIZE * 0.85, markevery=max(1, len(ts) // 8), label=mname)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Čas računanja $[\mathrm{s}]$ (enaka strojna oprema)")
    ax2.set_ylabel(r"Najboljša najdena relativna $\mathrm{RMSE}$")
    ax2.set_title(r"(b) Primerjava globalnih optimizatorjev ($n=6$, iz nule)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.7)

    fig.tight_layout()
    save_both(fig, run_dir, "fig_1sph_global_optimizers.png")

    # =========================================================================
    # FIG 5: Charge Compression n = 6 -> 1 & Orientational PMF Curves W(d)
    # =========================================================================
    comp_rows = load_csv(run_dir / "compression_summary.csv")
    pmf_rows = load_csv(run_dir / "pmf_curves.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=220)

    ns = [1, 2, 3, 4, 5, 6]
    be_tr = [max(float(next(r["train_rel_rmse"] for r in comp_rows if int(r["n_charges"]) == n and r["method"] == "backward_elimination")), 1e-7) for n in ns]
    be_va = [max(float(next(r["val_rel_rmse"] for r in comp_rows if int(r["n_charges"]) == n and r["method"] == "backward_elimination")), 1e-7) for n in ns]
    rn_tr = [max(float(next(r["train_rel_rmse"] for r in comp_rows if int(r["n_charges"]) == n and r["method"] == "random_best_of_10")), 1e-7) for n in ns]
    rn_va = [max(float(next(r["val_rel_rmse"] for r in comp_rows if int(r["n_charges"]) == n and r["method"] == "random_best_of_10")), 1e-7) for n in ns]

    ax1.plot(ns, rn_tr, "--", color="#D97706", lw=LINE_THICKNESS, marker="s", ms=DOT_SIZE, markerfacecolor="white", label=r"Naključni ($10\times$, učna)")
    ax1.plot(ns, rn_va, "-", color="#D97706", lw=LINE_THICKNESS * 1.1, marker="s", ms=DOT_SIZE, label=r"Naključni ($10\times$, validacija)")
    ax1.plot(ns, be_tr, "--", color="#0E7490", lw=LINE_THICKNESS, marker="o", ms=DOT_SIZE, markerfacecolor="white", label=r"Vzvratna elim. (učna)")
    ax1.plot(ns, be_va, "-", color="#0E7490", lw=LINE_THICKNESS * 1.25, marker="o", ms=DOT_SIZE, label=r"Vzvratna elim. (validacija)")
    ax1.set_yscale("log")
    ax1.set_xticks(ns)
    ax1.set_xlabel(r"Število efektivnih nabojev $n$")
    ax1.set_ylabel(r"Relativna utežena $\mathrm{RMSE}$")
    ax1.set_title(r"(a) Kompresija nabojev ($S_{\mathrm{train}}=120,\ S_{\mathrm{val}}=192$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    d_grid = [float(r["distance_A"]) for r in pmf_rows]
    ax2.plot(d_grid, [float(r["pmf_ref_kJ_mol"]) for r in pmf_rows], color="#111827", lw=LINE_THICKNESS * 1.5, label=r"Točna referenca ($n=6$)")
    pal = {1: "#DC2626", 2: "#D97706", 3: "#059669", 4: "#0E7490", 5: "#7C3AED"}
    for n in (1, 2, 3, 4, 5):
        ax2.plot(d_grid, [float(r[f"pmf_n{n}_kJ_mol"]) for r in pmf_rows], "--", color=pal[n], lw=LINE_THICKNESS, label=rf"$n = {n}$")
    ax2.axhline(0.0, color="#6B7280", lw=0.6)
    ax2.set_xlabel(r"Razdalja med središčema $d$ $[\mathrm{\AA}]$")
    ax2.set_ylabel(r"Orientacijski PMF $W(d)$ $[\mathrm{kJ/mol}]$")
    ax2.set_title(r"(b) Potencial srednje sile ($256$ orientacij / razdaljo)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_both(fig, run_dir, "fig_1sph_compression_and_pmf.png")


if __name__ == "__main__":
    main()
