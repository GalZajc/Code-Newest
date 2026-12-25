"""Generate publication-quality 2D plots for the BSA Dielectric Spheres vs 14k BEM benchmark."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Central style parameters (codex.md)
LINE_THICKNESS = 1.15  # LINETHICKNESS
DOT_SIZE = 3.8  # DOT SIZE

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PROJECT_ROOT / "OUTPUT"
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Exact naive Yukawa baseline across the 6 BSA-BSA poses (computed in fp64)
NAIVE_YUKAWA_POSE_DE = {
    "pose1_close_x": -0.1456,
    "pose2_close_y": +1.6528,
    "pose3_close_z": -0.0181,
    "pose4_med_x": +0.4908,
    "pose5_med_diag": +0.8471,
    "pose6_far_y": +0.0503,
}
NAIVE_YUKAWA_RMS = 0.4097

METHOD_STYLE = {
    "greedy_inscribed": ("Požrešno včrtane", "#C0392B", "o"),
    "greedy_charge_weighted": ("Včrtane (utežene z nabojem)", "#D97706", "s"),
    "kmeans_inscribed_opt": ("K-Means včrtane (opt.)", "#7C3AED", "^"),
    "protruding_volume_fit": ("Volumensko prileganje (štrlijo)", "#0E7490", "D"),
}


def find_latest_run_dir() -> Path:
    candidates = sorted(OUT_ROOT.glob("GAREY_sph-bem-gpu_*/protein_spheres_vs_bem_benchmark_*"))
    if not candidates:
        candidates = sorted(OUT_ROOT.glob("GAREY_sph-bem_*/protein_spheres_vs_bem_benchmark_*"))
    if not candidates:
        raise FileNotFoundError("No GAREY sphere benchmark output directory found")
    return candidates[-1]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    run_dir = find_latest_run_dir()
    print(f"Using run dir: {run_dir}")
    summary = load_csv(run_dir / "spheres_vs_bem_summary.csv")
    poses = load_csv(run_dir / "spheres_vs_bem_poses.csv")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    })

    # =========================================================================
    # FIGURE 1: (a) RMS error vs K (ignore vs coprnija) + (b) GPU Runtime vs K
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=220)

    for mkey, (mlabel, col, mk) in METHOD_STYLE.items():
        s_ign = sorted([r for r in summary if r["method"] == mkey and r["charge_mode"] == "ignore_outside"], key=lambda r: int(r["K"]))
        s_ext = sorted([r for r in summary if r["method"] == mkey and r["charge_mode"] == "exterior_coprnija"], key=lambda r: int(r["K"]))
        Ks = [int(r["K"]) for r in s_ign]
        rms_ign = [float(r["rms_dE_kJ_mol"]) for r in s_ign]
        rms_ext = [float(r["rms_dE_kJ_mol"]) for r in s_ext]
        t_ign = [float(r["t_6poses_ms"]) / 6.0 for r in s_ign]
        t_ext = [float(r["t_6poses_ms"]) / 6.0 for r in s_ext]

        # Panel (a): RMS error
        ax1.plot(
            Ks, rms_ign, linestyle="--", color=col, linewidth=LINE_THICKNESS * 0.9,
            marker=mk, markersize=DOT_SIZE, markerfacecolor="white", markeredgewidth=0.9,
            alpha=0.75, label=f"{mlabel} (samo notr.)",
        )
        ax1.plot(
            Ks, rms_ext, linestyle="-", color=col, linewidth=LINE_THICKNESS * 1.15,
            marker=mk, markersize=DOT_SIZE * 1.05, markerfacecolor=col,
            label=f"{mlabel} (+ zunanji)",
        )

        # Panel (b): Per-pose runtime on RTX 3060 GPU (show greedy_inscribed and protruding_volume_fit cleanly)
        if mkey in ("greedy_inscribed", "protruding_volume_fit"):
            ax2.plot(
                Ks, t_ign, linestyle="--", color=col, linewidth=LINE_THICKNESS * 0.95,
                marker=mk, markersize=DOT_SIZE, markerfacecolor="white", markeredgewidth=0.9,
                label=f"{mlabel}: samo notr.",
            )
            ax2.plot(
                Ks, t_ext, linestyle="-", color=col, linewidth=LINE_THICKNESS * 1.15,
                marker=mk, markersize=DOT_SIZE * 1.05, markerfacecolor=col,
                label=f"{mlabel}: + zunanji (GPU)",
            )

    ax1.axhline(
        NAIVE_YUKAWA_RMS, color="#1F2937", linestyle="-.", linewidth=LINE_THICKNESS * 1.1,
        label=r"Naivni Yukawa brez dielektrika ($\mathrm{RMS}=0.410$)",
    )
    ax1.set_yscale("log")
    ax1.set_xticks([1, 6, 12, 20, 35, 50])
    ax1.set_xlim(-1, 52.5)
    ax1.set_ylim(0.16, 3.8)
    ax1.set_xlabel(r"Število krogel na protein $K$")
    ax1.set_ylabel(r"$\mathrm{RMS}$ napaka $\Delta E$ proti $14\mathrm{k}$ BEM $[\mathrm{kJ/mol}]$")
    ax1.set_title(r"(a) Natančnost: ignoriranje zunanjih nabojev proti $\mathrm{coprniji}$")
    ax1.annotate(
        "6/6 pravilnih predznakov\nže pri $K \\geq 6$ ($\\mathrm{RMS}=0.215$ pri $K=50$)",
        xy=(20, 0.242), xytext=(15, 0.175),
        fontsize=7.8, color="#0E7490", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0E7490", lw=0.8),
    )
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.7, columnspacing=0.8, handlelength=2.1)

    ax2.set_yscale("log")
    ax2.set_xticks([1, 6, 12, 20, 35, 50])
    ax2.set_xlim(-1, 52.5)
    ax2.set_xlabel(r"Število krogel na protein $K$")
    ax2.set_ylabel(r"Povprečni čas na pozo na GPU $[\mathrm{ms}]$")
    ax2.set_title(r"(b) Hitrost reševanja ene poze (RTX 3060 GPU, $p=5$, $\mathrm{fp64}$)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    out1 = IMG_DIR / "fig_prot_spheres_vs_bem.png"
    fig.savefig(out1, dpi=220)
    shutil.copy2(out1, run_dir / out1.name)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: (a) Per-pose dE bars at K=50 + (b) Geometry coverage (V & IoU)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=220)

    pose_order = [
        ("pose1_close_x", "Poza 1\nblizu $x$"),
        ("pose2_close_y", "Poza 2\nblizu $y$"),
        ("pose3_close_z", "Poza 3\nblizu $z$"),
        ("pose4_med_x", "Poza 4\nsred. $x$"),
        ("pose5_med_diag", "Poza 5\nsred. diag."),
        ("pose6_far_y", "Poza 6\ndaleč $y$"),
    ]
    pnames = [p[0] for p in pose_order]
    plabels = [p[1] for p in pose_order]

    def get_pose_vals(method: str, K: int, mode: str) -> list[float]:
        m = {r["pose"]: float(r["dE_sphere_kJ_mol"]) for r in poses if r["method"] == method and int(r["K"]) == K and r["charge_mode"] == mode}
        return [m[pn] for pn in pnames]

    ref_map = {r["pose"]: float(r["dE_bem_ref_kJ_mol"]) for r in poses if r["method"] == "protruding_volume_fit" and int(r["K"]) == 50 and r["charge_mode"] == "exterior_coprnija"}
    v_bem = [ref_map[pn] for pn in pnames]
    v_yuk = [NAIVE_YUKAWA_POSE_DE[pn] for pn in pnames]
    v_ign = get_pose_vals("protruding_volume_fit", 50, "ignore_outside")
    v_ins = get_pose_vals("greedy_charge_weighted", 50, "exterior_coprnija")
    v_vol = get_pose_vals("protruding_volume_fit", 50, "exterior_coprnija")

    x = np.arange(len(pnames))
    w = 0.155
    ax1.axhline(0.0, color="#374151", linewidth=0.7)
    ax1.bar(x - 2 * w, v_bem, width=w, color="#111827", label=r"Točni BEM ($14\mathrm{k}$ trik.)")
    ax1.bar(x - 1 * w, v_yuk, width=w, color="#9CA3AF", label=r"Naivni Yukawa (brez diel.)")
    ax1.bar(x + 0 * w, v_ign, width=w, color="#DC2626", alpha=0.85, label=r"Vol. krogle $K=50$ (samo notr.)")
    ax1.bar(x + 1 * w, v_ins, width=w, color="#D97706", alpha=0.90, label=r"Včrtane $K=50$ (+ zunanji)")
    ax1.bar(x + 2 * w, v_vol, width=w, color="#0E7490", label=r"Vol. krogle $K=50$ (+ zunanji)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plabels)
    ax1.set_ylabel(r"Interakcijska energija $\Delta E$ $[\mathrm{kJ/mol}]$")
    ax1.set_title(r"(a) Primerjava po posameznih pozah BSA–BSA ($K=50$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Volume ratio and charge capture vs K
    for mkey, (mlabel, col, mk) in METHOD_STYLE.items():
        s_ext = sorted([r for r in summary if r["method"] == mkey and r["charge_mode"] == "exterior_coprnija"], key=lambda r: int(r["K"]))
        Ks = [int(r["K"]) for r in s_ext]
        iou = [100.0 * float(r["iou"]) for r in s_ext]
        qin = [100.0 * float(r["abs_q_inside_frac"]) for r in s_ext]
        ax2.plot(Ks, iou, linestyle="-", color=col, linewidth=LINE_THICKNESS * 1.1, marker=mk, markersize=DOT_SIZE, label=f"{mlabel} (IoU)")
        if mkey in ("greedy_charge_weighted", "protruding_volume_fit"):
            ax2.plot(Ks, qin, linestyle=":", color=col, linewidth=LINE_THICKNESS, marker=mk, markersize=DOT_SIZE * 0.85, markerfacecolor="white", label=f"{mlabel} (delež $|q|$ znotraj)")

    ax2.set_xticks([1, 6, 12, 20, 35, 50])
    ax2.set_xlim(-1, 52.5)
    ax2.set_ylim(0, 68)
    ax2.set_xlabel(r"Število krogel na protein $K$")
    ax2.set_ylabel(r"Pokritost proteina $[\%]$")
    ax2.set_title(r"(b) Geometrijsko prekrivanje ($\mathrm{IoU}$) in zajeti naboji")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    out2 = IMG_DIR / "fig_prot_spheres_poses_detail.png"
    fig.savefig(out2, dpi=220)
    shutil.copy2(out2, run_dir / out2.name)
    plt.close(fig)
    print(f"Saved: {out1}\nSaved: {out2}")


if __name__ == "__main__":
    main()
