from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# Base plot styling constants (strictly centralized)
# =============================================================================
BASE_LW = 1.0          #LINETHICKNESS
BASE_MS = 3.2          #DOT SIZE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "mathtext.fontset": "cm",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_job_2026-12-21_00-04-16_cf108283"
    / "bem_quad_and_cache_study_2026-12-21_00-04-44"
)
LIMIT_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_bem-limit_2026-12-21_01-09-58_2bb8bc8e"
    / "bem_memory_and_convergence_limit_2026-12-21_01-10-25"
)
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_both(fig: plt.Figure, filename: str) -> None:
    p_img = IMG_DIR / filename
    p_out = DATA_DIR / filename
    fig.savefig(p_img, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_img, p_out)
    plt.close(fig)
    print(f"Saved: {p_img}")


def plot_quad_convergence() -> None:
    rows = load_csv(DATA_DIR / "quadrature_convergence.csv")
    dist_bins = [
        ("r~0.7h (sosed)", r"$r \approx 0{,}7\,h$ (sosed)", "#d62728"),
        ("r~1.5h", r"$r \approx 1{,}5\,h$", "#ff7f0e"),
        ("r~3h", r"$r \approx 3\,h$", "#bcbd22"),
        ("r~6h", r"$r \approx 6\,h$", "#2ca02c"),
        ("r~12h", r"$r \approx 12\,h$", "#1f77b4"),
        ("r~24h", r"$r \approx 24\,h$", "#6a3d9a"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    for ax, (kern, title) in zip(
        axes,
        [
            ("poisson", r"(a) Poisson ($\kappa = 0$)"),
            ("dh", r"(b) Debye–Hückel ($\kappa = 0{,}25\,\mathrm{\AA}^{-1}$)"),
        ],
    ):
        for bin_key, bin_lbl, col in dist_bins:
            sub = [r for r in rows if r["kernel"] == kern and r["dist_bin"] == bin_key and int(r["order_p"]) > 0]
            sub.sort(key=lambda r: int(r["order_p"]))
            ps = np.array([int(r["order_p"]) for r in sub], dtype=float)
            e2 = np.maximum(np.array([float(r["err_2tri_max"]) for r in sub]), 1.0e-15)
            e1 = np.maximum(np.array([float(r["err_1tri_max"]) for r in sub]), 1.0e-15)

            ax.semilogy(
                ps, e2, "-", color=col, linewidth=BASE_LW * 1.15,
                marker="o", markersize=BASE_MS, label=bin_lbl,
            )
            ax.semilogy(
                ps, e1, "--", color=col, linewidth=BASE_LW * 0.95, alpha=0.80,
                marker="s", markersize=BASE_MS * 0.85,
            )

            # Show exact Wilton + 7-pt outer marker for neighbor bins
            if bin_key in ("r~0.7h (sosed)", "r~1.5h"):
                w5 = [r for r in rows if r["kernel"] == kern and r["dist_bin"] == bin_key and int(r["order_p"]) == -5]
                if w5:
                    ew = max(float(w5[0]["err_2tri_max"]), 1.0e-15)
                    ax.semilogy([5.0], [ew], marker="*", markersize=BASE_MS * 2.4, color=col,
                                markeredgecolor="black", markeredgewidth=0.5, zorder=6)

        ax.set_title(title)
        ax.set_xlabel(r"Red kvadrature $p$ (polinomska stopnja)")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
        ax.set_ylim(1.0e-16, 1.0)
        ax.axhline(1.0e-4, color="#555555", linestyle=":", linewidth=BASE_LW * 0.75)

    axes[0].set_ylabel(r"Povprečna relativna napaka $\max(\varepsilon_S, \varepsilon_K)$")

    # Legend 1 (distances) on left, Legend 2 (line styles) on right
    axes[0].legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, title="Razdalja med trikotnikoma")
    style_handles = [
        plt.Line2D([], [], color="#333333", linestyle="-", marker="o", markersize=BASE_MS, linewidth=BASE_LW * 1.15,
                   label=r"2-trikotna (Galerkin, $Q_{1\mathrm{tri}}^2$ točk)"),
        plt.Line2D([], [], color="#333333", linestyle="--", marker="s", markersize=BASE_MS * 0.85, linewidth=BASE_LW * 0.95,
                   label=r"1-trikotna (kolokacija, $Q_{1\mathrm{tri}}$ točk)"),
        plt.Line2D([], [], color="#d62728", linestyle="none", marker="*", markersize=BASE_MS * 2.4,
                   markeredgecolor="black", markeredgewidth=0.5,
                   label=r"Wilton + 7-t. Dunavant (rdeča: $0{,}7h$; oranžna: $1{,}5h$)"),
        plt.Line2D([], [], color="#555555", linestyle=":", linewidth=BASE_LW * 0.75, label=r"Referenčna meja $10^{-4}$"),
    ]
    axes[1].legend(handles=style_handles, loc="lower left", frameon=True, framealpha=0.92, title="Vrsta integracije")

    fig.tight_layout()
    save_both(fig, "fig_bem_quad_convergence.png")


def plot_wilton_vs_quad_timing() -> None:
    t_rows = load_csv(DATA_DIR / "pair_timings.csv")
    q_rows = load_csv(DATA_DIR / "quadrature_convergence.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # Panel (a): Grouped bar chart of us/pair on GAREY (DH kappa=0.125)
    methods = [
        ("1pt", "1-točk.\n(težišče)"),
        ("dun_p2", r"Dun. $3\times 3$" + "\n(9 t.)"),
        ("dun_p4", r"Dun. $6\times 6$" + "\n(36 t.)"),
        ("dun_p5", r"Dun. $7\times 7$" + "\n(49 t.)"),
        ("wilton_p2", "Wilton\n+ 3 t."),
        ("wilton_p5", "Wilton\n+ 7 t."),
        ("wilton_p6", "Wilton\n+ 12 t."),
    ]
    x = np.arange(len(methods))
    width = 0.25
    series = [
        ("cpu", "float64", "GAREY CPU (fp64)", "#1f77b4"),
        ("cuda", "float64", "GAREY RTX 3060 (fp64)", "#ff7f0e"),
        ("cuda", "float32", "GAREY RTX 3060 (fp32)", "#2ca02c"),
    ]
    for s_idx, (dev, dt, lbl, col) in enumerate(series):
        vals = []
        for mkey, _ in methods:
            match = [r for r in t_rows if r["kernel"] == "dh" and r["device"] == dev and r["dtype"] == dt and r["method"] == mkey]
            vals.append(float(match[0]["us_per_pair"]) if match else np.nan)
        ax1.bar(x + (s_idx - 1) * width, vals, width=width * 0.92, color=col, label=lbl, edgecolor="black", linewidth=0.4)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in methods], fontsize=7.8)
    ax1.set_ylabel(r"Čas na par trikotnikov [$\mu\mathrm{s}/\mathrm{par}$]")
    ax1.set_title(r"(a) Izmerjena hitrost na GAREY (DH, $\kappa = 0{,}125\,\mathrm{\AA}^{-1}$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.set_ylim(1.0e-2, 5.0e1)

    # Panel (b): Error vs distance r/h for 1pt, 3x3, 6x6, 7x7, and Wilton+7pt -> visual crossover!
    r_map = {
        "r~0.7h (sosed)": 0.7,
        "r~1.5h": 1.5,
        "r~3h": 3.0,
        "r~6h": 6.0,
        "r~12h": 12.0,
        "r~24h": 24.0,
    }
    rs = np.array(list(r_map.values()))
    curve_specs = [
        (1, r"1-točkovna ($1\times 1$)", "#1f77b4", "-", "o"),
        (2, r"Dunavant $3\times 3$ ($p=2$)", "#2ca02c", "-", "s"),
        (4, r"Dunavant $6\times 6$ ($p=4$)", "#ff7f0e", "-", "^"),
        (5, r"Dunavant $7\times 7$ ($p=5$)", "#9467bd", "-", "D"),
        (-5, r"Wilton + 7-t. Dunavant", "#d62728", "--", "*"),
    ]
    for pcode, lbl, col, ls, mk in curve_specs:
        errs = []
        for bkey in r_map:
            m = [r for r in q_rows if r["kernel"] == "dh" and r["dist_bin"] == bkey and int(r["order_p"]) == pcode]
            errs.append(max(float(m[0]["err_2tri_max"]), 1.0e-13) if m else np.nan)
        ms = BASE_MS * 1.9 if mk == "*" else BASE_MS
        ax2.loglog(rs, errs, linestyle=ls, color=col, linewidth=BASE_LW * 1.15, marker=mk, markersize=ms, label=lbl)

    # Highlight 3-tier regions for target tol ~ 1e-4
    ax2.axvspan(0.6, 3.0, color="#d62728", alpha=0.07)
    ax2.axvspan(3.0, 20.0, color="#2ca02c", alpha=0.07)
    ax2.axvspan(20.0, 28.0, color="#1f77b4", alpha=0.07)
    ax2.text(1.25, 2.0e-12, "Wilton\n(blizu)", fontsize=7.6, color="#a01818", ha="center")
    ax2.text(7.5, 2.0e-12, r"$3\times 3$ ali $6\times 6$" + "\n(srednje)", fontsize=7.6, color="#1a6e1a", ha="center")
    ax2.text(23.5, 2.0e-12, "1 točka\n(daleč)", fontsize=7.6, color="#124a78", ha="center")
    ax2.axhline(1.0e-4, color="#444444", linestyle=":", linewidth=BASE_LW * 0.8)
    ax2.set_xlabel(r"Razmerje razdalje in velikosti panela $r / h$")
    ax2.set_ylabel(r"Povprečna relativna napaka integrala")
    ax2.set_title(r"(b) Napaka proti $r/h$ in območja 3-nivojske izbire (DH)")
    ax2.set_xlim(0.6, 28.0)
    ax2.set_ylim(5.0e-13, 1.0)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig_bem_wilton_vs_quad_timing.png")


def plot_bottleneck_and_guidance() -> None:
    rows = load_csv(DATA_DIR / "bottleneck_and_guidance.csv")
    none_r = [r for r in rows if r["mode"] == "none"]
    vol_r = [r for r in rows if r["mode"] == "volume"]

    ntri = np.array([int(r["N_tri"]) for r in none_r], dtype=float)
    mesh_none_reac = np.array([float(r["mesh_err_reac"]) for r in none_r])
    mesh_none_bind = np.array([float(r["mesh_err_bind"]) for r in none_r])
    mesh_vol_reac = np.array([float(r["mesh_err_reac"]) for r in vol_r])
    mesh_vol_bind = np.array([float(r["mesh_err_bind"]) for r in vol_r])

    q_std_reac = np.array([float(r["qerr_std_reac"]) for r in none_r])
    q_fast_reac = np.array([float(r["qerr_fast_reac"]) for r in none_r])
    q_auto_reac = np.array([float(r["qerr_auto_reac"]) for r in none_r])
    q_std_bind = np.array([float(r["qerr_std_bind"]) for r in vol_r])

    t_ultra = np.array([float(r["t_asm_ultra_s"]) for r in none_r])
    t_std = np.array([float(r["t_asm_std_s"]) for r in none_r])
    t_fast = np.array([float(r["t_asm_fast_s"]) for r in none_r])
    t_auto = np.array([float(r["t_asm_auto_s"]) for r in none_r])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a): Mesh error vs quadrature error + 10% budget line
    ax1.loglog(ntri, mesh_none_reac, "-o", color="#1f77b4", lw=BASE_LW * 1.25, ms=BASE_MS,
               label=r"Napaka mreže $E_{\mathrm{reac}}$ (none)")
    ax1.loglog(ntri, 0.10 * mesh_none_reac, ":", color="#1f77b4", lw=BASE_LW * 1.0,
               label=r"$10\,\%$ proračun napake mreže (none)")
    ax1.loglog(ntri, mesh_vol_bind, "-s", color="#ff7f0e", lw=BASE_LW * 1.15, ms=BASE_MS,
               label=r"Napaka mreže $\Delta E$ (volume)")
    ax1.loglog(ntri, mesh_vol_reac, "-^", color="#9467bd", lw=BASE_LW * 1.05, ms=BASE_MS,
               label=r"Napaka mreže $E_{\mathrm{reac}}$ (volume)")

    ax1.loglog(ntri, q_fast_reac, "--D", color="#d62728", lw=BASE_LW * 0.95, ms=BASE_MS * 0.9,
               label=r"Kvadratura fast (3-t. Wilton, $r<2h$)")
    ax1.loglog(ntri, q_std_reac, "--o", color="#2ca02c", lw=BASE_LW * 1.15, ms=BASE_MS,
               label=r"Kvadratura std (7-t. Wilton, $r<3h$)")
    ax1.loglog(ntri, q_auto_reac, "-.*", color="#111111", lw=BASE_LW * 1.1, ms=BASE_MS * 1.5,
               label=r"Avto-tuner (auto, $\leq 10\,\%$ proračuna)")
    ax1.loglog(ntri, q_std_bind, ":s", color="#2ca02c", lw=BASE_LW * 0.85, ms=BASE_MS * 0.8,
               label=r"Kvadratura std za $\Delta E$")

    ax1.set_xlabel(r"Število trikotnikov $N_{\mathrm{tri}}$ (6-krogelni sistem)")
    ax1.set_ylabel(r"Relativna napaka")
    ax1.set_title(r"(a) Audit: napaka mreže proti napaki kvadrature")
    ax1.set_ylim(1.5e-6, 1.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.0, frameon=True, framealpha=0.95, ncol=2)

    # Panel (b): Assembly time on GAREY GPU fp64 + recommended regime annotations
    ax2.loglog(ntri, t_ultra, "-s", color="#7f7f7f", lw=BASE_LW * 1.0, ms=BASE_MS,
               label=r"ultra (12-t. W, $6\times 6$, $r<4h, 25h$)")
    ax2.loglog(ntri, t_auto, "-.*", color="#111111", lw=BASE_LW * 1.15, ms=BASE_MS * 1.5,
               label=r"auto (strojni avto-tuner)")
    ax2.loglog(ntri, t_std, "-o", color="#2ca02c", lw=BASE_LW * 1.25, ms=BASE_MS,
               label=r"std (7-t. W, $3\times 3$, $r<3h, 20h$)")
    ax2.loglog(ntri, t_fast, "-D", color="#d62728", lw=BASE_LW * 1.0, ms=BASE_MS * 0.9,
               label=r"fast (3-t. W, $3\times 3$, $r<2h, 10h$)")

    ax2.annotate(
        "Groba mreža:\navto-tuner izbere\n3-t. Wilton",
        xy=(480, t_auto[1]), xytext=(260, 0.085),
        fontsize=7.3, ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#aaaaaa", lw=0.6),
    )
    ax2.annotate(
        "Fina mreža:\npreklopi na\n7-t. Wilton",
        xy=(1080, t_auto[2]), xytext=(2350, 0.055),
        fontsize=7.3, ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#aaaaaa", lw=0.6),
    )

    ax2.set_xlabel(r"Število trikotnikov $N_{\mathrm{tri}}$")
    ax2.set_ylabel(r"Čas sestavljanja matrike na RTX 3060 [$\mathrm{s}$]")
    ax2.set_title(r"(b) Cena sestavljanja kvadrature proti $N_{\mathrm{tri}}$ (GPU fp64)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.2, frameon=True, framealpha=0.95, ncol=2)

    fig.tight_layout()
    save_both(fig, "fig_bem_bottleneck_and_guidance.png")


def plot_cache_speedups() -> None:
    rows = load_csv(DATA_DIR / "cache_modes_benchmark.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a): Per-evaluation time (ms) across all 5 methods for 3 representative configs
    modes = [
        ("direct_full", "Polni BEM\n(brez predp.)"),
        ("mode1_rigid_pose", "Način 1\n(toge lege)"),
        ("mode2_pose_and_charges", "Način 2\n(lege+naboji)"),
        ("mode3_fixed_geom_charges", "Način 3\n(novi naboji)"),
        ("mode4_fixed_pos_batch1000", "Način 4\n(samo $q_a$)"),
    ]
    configs = [
        (1440, "cpu", "float64", r"$N=1440$, CPU fp64", "#1f77b4"),
        (2560, "cuda", "float64", r"$N=2560$, GPU fp64", "#ff7f0e"),
        (2560, "cuda", "float32", r"$N=2560$, GPU fp32", "#2ca02c"),
    ]
    x = np.arange(len(modes))
    width = 0.25
    for c_idx, (n_val, dev, dt, lbl, col) in enumerate(configs):
        vals = []
        for mkey, _ in modes:
            m = [r for r in rows if int(r["N_tri"]) == n_val and r["device"] == dev and r["dtype"] == dt and r["mode"] == mkey]
            vals.append(float(m[0]["per_eval_ms"]) if m else np.nan)
        ax1.bar(x + (c_idx - 1) * width, vals, width=width * 0.92, color=col, label=lbl, edgecolor="black", linewidth=0.4)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in modes], fontsize=7.8)
    ax1.set_ylabel(r"Čas na eno evalvacijo [$\mathrm{ms}$]")
    ax1.set_title(r"(a) Izmerjen čas ene evalvacije na GAREY")
    ax1.set_ylim(2.0e-4, 2.0e4)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (b): Total wall-clock time vs number of evaluations K (break-even curves, N=2560 GPU fp64)
    K = np.logspace(0, 4, 200)
    ref_rows = {r["mode"]: r for r in rows if int(r["N_tri"]) == 2560 and r["device"] == "cuda" and r["dtype"] == "float64"}
    curve_defs = [
        ("direct_full", "Polni BEM (brez predpriprave)", "#7f7f7f", "--"),
        ("mode1_rigid_pose", "Način 1: togi premiki/rotacije (Schur)", "#1f77b4", "-"),
        ("mode2_pose_and_charges", "Način 2: premiki + spreminjanje nabojev", "#ff7f0e", "-"),
        ("mode3_fixed_geom_charges", "Način 3: fiksna geom., novi naboji", "#2ca02c", "-"),
        ("mode4_fixed_pos_batch1000", "Način 4: fiksne lege, samo velikosti $q_a$", "#d62728", "-"),
    ]
    for mkey, lbl, col, ls in curve_defs:
        r = ref_rows[mkey]
        t_pre = float(r["precompute_s"])
        t_ev = float(r["per_eval_ms"]) * 1.0e-3
        ax2.loglog(K, t_pre + K * t_ev, linestyle=ls, color=col, linewidth=BASE_LW * 1.25, label=lbl)

    ax2.set_xlabel(r"Število zaporednih evalvacij $K$")
    ax2.set_ylabel(r"Skupni čas (predpriprava + $K$ evalvacij) [$\mathrm{s}$]")
    ax2.set_title(r"(b) Skupni čas in točka preloma ($N=2560$, RTX 3060 fp64)")
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax2.set_xlim(1, 1e4)

    fig.tight_layout()
    save_both(fig, "fig_bem_cache_speedups.png")


def plot_scaling_limit() -> None:
    rows = load_csv(LIMIT_DIR / "scaling_limit.csv")

    def filt(dt: str, mode: str, ok_only: bool = True) -> list[dict[str, str]]:
        out = [r for r in rows if r["dtype"] == dt and r["mode"] == mode]
        if ok_only:
            out = [r for r in out if r["status"] == "ok"]
        out.sort(key=lambda r: int(r["N_tri"]))
        return out

    f32_none = filt("float32", "none")
    f32_vol = filt("float32", "volume")
    f64_none = filt("float64", "none")
    f64_vol = filt("float64", "volume")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.15))

    # --- Panel (a): Extended convergence up to N_tri = 20,280 ---
    n32_n = np.array([int(r["N_tri"]) for r in f32_none], dtype=float)
    n32_v = np.array([int(r["N_tri"]) for r in f32_vol], dtype=float)
    n64_v = np.array([int(r["N_tri"]) for r in f64_vol], dtype=float)

    ax1.loglog(n32_n, [float(r["err_bind"]) for r in f32_none], "-s", color="#d62728",
               lw=BASE_LW * 1.15, ms=BASE_MS, label=r"$\Delta E$ (none, fp32)")
    ax1.loglog(n32_n, [float(r["err_reac"]) for r in f32_none], "-o", color="#1f77b4",
               lw=BASE_LW * 1.15, ms=BASE_MS, label=r"$E_{\mathrm{reac}}$ (none, fp32)")
    ax1.loglog(n32_v, [float(r["err_bind"]) for r in f32_vol], "-D", color="#ff7f0e",
               lw=BASE_LW * 1.15, ms=BASE_MS, label=r"$\Delta E$ (volume, fp32)")
    ax1.loglog(n64_v, [float(r["err_bind"]) for r in f64_vol], "--^", color="#8c564b",
               lw=BASE_LW * 0.95, ms=BASE_MS * 0.95, mfc="white", label=r"$\Delta E$ (volume, fp64)")
    ax1.loglog(n32_v, [float(r["err_reac"]) for r in f32_vol], "-o", color="#9467bd",
               lw=BASE_LW * 1.1, ms=BASE_MS, label=r"$E_{\mathrm{reac}}$ (volume, fp32)")
    ax1.loglog(n64_v, [float(r["err_reac"]) for r in f64_vol], ":^", color="#4b2c71",
               lw=BASE_LW * 0.95, ms=BASE_MS * 0.9, mfc="white", label=r"$E_{\mathrm{reac}}$ (volume, fp64)")

    # Reference O(N^-1) guide line
    n_ref = np.array([250.0, 20000.0])
    ax1.loglog(n_ref, 32.0 / n_ref, ":", color="#666666", lw=BASE_LW * 0.85, label=r"Naklon $\propto N_{\mathrm{tri}}^{-1}$")

    ax1.axvline(4320, color="#888888", linestyle=":", lw=BASE_LW * 0.8)
    ax1.text(4320 * 0.90, 4.5e-5, "Prejšnja meja\n(slika 4)", fontsize=7.0, color="#555555", ha="right", va="bottom")
    ax1.axvline(20280, color="#2ca02c", linestyle="--", lw=BASE_LW * 0.85, alpha=0.8)
    ax1.text(20280 * 0.92, 1.3, r"$N=20\,280$", fontsize=7.2, color="#1a6e1a", ha="right", va="top")

    ax1.set_xlabel(r"Število trikotnikov $N_{\mathrm{tri}}$ (6-krogelni sistem)")
    ax1.set_ylabel(r"Relativna napaka proti MultiSphere ($p=16$)")
    ax1.set_title(r"(a) Konvergenca do pomnilniške meje RTX 3060")
    ax1.set_xlim(100, 28000)
    ax1.set_ylim(2.0e-7, 4.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.0, frameon=True, framealpha=0.95, ncol=2)

    # --- Panel (b): Peak VRAM & runtime vs N_tri on RTX 3060 (12 GB) ---
    n_grid = np.linspace(0.0, 25000.0, 300)
    mat_32_th = (16.0 * n_grid * n_grid) / (1024 ** 3)
    mat_64_th = (32.0 * n_grid * n_grid) / (1024 ** 3)

    ax2.plot(n_grid / 1000.0, mat_64_th, ":", color="#ff7f0e", lw=BASE_LW * 0.95,
             label=r"Teoretična matrika fp64 ($32\,N^2\text{ B}$)")
    ax2.plot(n_grid / 1000.0, mat_32_th, ":", color="#2ca02c", lw=BASE_LW * 0.95,
             label=r"Teoretična matrika fp32 ($16\,N^2\text{ B}$)")

    ax2.plot(n64_v / 1000.0, [float(r["peak_vram_gb"]) for r in f64_vol], "-s", color="#ff7f0e",
             lw=BASE_LW * 1.25, ms=BASE_MS, label=r"Izmerjen vrh VRAM: fp64 GMRES")
    ax2.plot(n32_v / 1000.0, [float(r["peak_vram_gb"]) for r in f32_vol], "-o", color="#2ca02c",
             lw=BASE_LW * 1.25, ms=BASE_MS, label=r"Izmerjen vrh VRAM: fp32 GMRES")

    # Mark first OOM points on theoretical matrix size
    ax2.plot([17.28], [(32.0 * 17280**2) / (1024**3)], "x", color="#d62728", ms=BASE_MS * 2.1, mew=1.4,
             label="Prvi OOM na RTX 3060 (12 GB)")
    ax2.plot([23.52], [(16.0 * 23520**2) / (1024**3)], "x", color="#d62728", ms=BASE_MS * 2.1, mew=1.4)

    # Horizontal limits
    ax2.axhline(5.0, color="#1f77b4", linestyle="--", lw=BASE_LW * 0.9)
    ax2.text(0.5, 5.2, "Ciljna meja 5 GB", fontsize=7.3, color="#1f77b4", va="bottom")
    ax2.axhline(12.0, color="#d62728", linestyle="-", lw=BASE_LW * 0.95)
    ax2.axhspan(9.0, 12.0, color="#d62728", alpha=0.07)
    ax2.text(0.5, 11.65, "12 GB fizični VRAM (pod Windows WDDM uporabnih ~9 GB)", fontsize=7.1, color="#a01818", va="top")

    # Annotate max achieved runs with VRAM and total runtime
    ax2.annotate(
        r"Max fp64: $N=14\,520$" + "\n" + r"$7{,}25\,\mathrm{GB}$ ($14{,}2\,\mathrm{s}$)",
        xy=(14.52, 7.25), xytext=(8.6, 8.2),
        fontsize=7.2, ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#aa5500"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f0", ec="#ff7f0e", lw=0.65),
    )
    ax2.annotate(
        r"Max fp32: $N=20\,280$" + "\n" + r"$7{,}60\,\mathrm{GB}$ ($9{,}4\,\mathrm{s}$)",
        xy=(20.28, 7.60), xytext=(17.9, 3.0),
        fontsize=7.2, ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#1a6e1a"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f2fbf2", ec="#2ca02c", lw=0.65),
    )

    ax2.set_xlabel(r"Število trikotnikov $N_{\mathrm{tri}}$ [$\times 10^3$]")
    ax2.set_ylabel(r"Vrhunec porabe GPU VRAM [$\mathrm{GB}$]")
    ax2.set_title(r"(b) Poraba VRAM in meja števila trikotnikov (RTX 3060)")
    ax2.set_xlim(0.0, 25.0)
    ax2.set_ylim(0.0, 12.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.0, frameon=True, framealpha=0.95, ncol=2)

    fig.tight_layout()
    p_img = IMG_DIR / "fig_bem_scaling_limit.png"
    p_out = LIMIT_DIR / "fig_bem_scaling_limit.png"
    fig.savefig(p_img, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_img, p_out)
    plt.close(fig)
    print(f"Saved: {p_img}")


if __name__ == "__main__":
    plot_quad_convergence()
    plot_wilton_vs_quad_timing()
    plot_bottleneck_and_guidance()
    plot_cache_speedups()
    plot_scaling_limit()
    print("All 5 figures generated cleanly!")
