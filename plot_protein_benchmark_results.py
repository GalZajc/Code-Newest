"""Generate Figures 4 and 5 for the protein triangulation BEM benchmark report.

Strictly follows centralized #LINETHICKNESS and #DOT SIZE conventions with LaTeX labels.
"""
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
# Centralized plot style constants
# =============================================================================
BASE_LW = 1.0          #LINETHICKNESS
BASE_MS = 3.2          #DOT SIZE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.1,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "mathtext.fontset": "cm",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})

PROJECT_ROOT = Path(__file__).resolve().parent
MESH_DIR = PROJECT_ROOT / "INPUT" / "protein_meshes_4F5S"
PREV_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_prot-bem_2026-12-21_02-26-11_2f84bc42"
    / "protein_triangulation_bem_benchmark_2026-12-21_02-26-31"
)
UNB_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_prot-unb_2026-12-21_02-46-17_6527a2cd"
    / "protein_triangulation_unbiased_2026-12-21_02-46-33"
)
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def merge_benchmark_data() -> list[dict[str, float | int | str]]:
    ref_data = json.loads((UNB_DIR / "unbiased_reference.json").read_text(encoding="utf-8"))
    ref14 = ref_data["ref_14000"]
    E_ref = float(ref14["E_iso_kJ_mol"])
    dE_ref = {k: float(v) for k, v in ref14["pose_dE"].items()}
    poses = list(dE_ref.keys())

    E_map: dict[tuple[str, int], float] = {}
    N_map: dict[tuple[str, int], int] = {}
    for r in load_csv(PREV_DIR / "benchmark_summary.csv") + load_csv(UNB_DIR / "new_methods_summary.csv"):
        key = (r["method"], int(r["target_N"]))
        E_map[key] = float(r["E_iso_kJ_mol"])
        N_map[key] = int(r["n_tri"])

    pose_map: dict[tuple[str, int], dict[str, float]] = {}
    for r in load_csv(PREV_DIR / "benchmark_poses.csv") + load_csv(UNB_DIR / "new_methods_poses.csv"):
        pose_map.setdefault((r["method"], int(r["target_N"])), {})[r["pose"]] = float(r["dE_kJ_mol"])

    geom_map: dict[tuple[str, int], dict[str, str]] = {}
    for r in load_csv(MESH_DIR / "mesh_quality_summary.csv"):
        if r["tag"] == "benchmark":
            geom_map[(r["method"], int(r["target_N"]))] = r

    merged: list[dict[str, float | int | str]] = []
    for (m, nt), eiso in sorted(E_map.items()):
        aerrs = [abs(pose_map[(m, nt)][p] - dE_ref[p]) for p in poses]
        rerrs = [abs(pose_map[(m, nt)][p] - dE_ref[p]) / abs(dE_ref[p]) for p in poses]
        gm = geom_map[(m, nt)]
        merged.append({
            "method": m,
            "target_N": nt,
            "n_tri": N_map[(m, nt)],
            "E_iso_kJ_mol": eiso,
            "err_E_iso": abs(eiso - E_ref) / abs(E_ref),
            "rms_dE_kJ_mol": float(np.sqrt(np.mean(np.square(aerrs)))),
            "med_rel_dE": float(np.median(rerrs)),
            "signed_vol_err": float(gm["signed_volume_err"]),
            "rel_area_err": float(gm["rel_area_err"]),
            "ang_p05": float(gm["min_angle_deg_p05"]),
            "q_p05": float(gm["quality_p05"]),
            "out_q": int(gm["n_charges_outside"]),
        })

    # Save merged CSV cleanly for reproducibility
    out_csv = UNB_DIR / "merged_unbiased_benchmark.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        w.writerows(merged)
    print(f"Saved merged CSV: {out_csv}")
    return merged


def plot_ses_and_quality(merged: list[dict]) -> None:
    s_rows = load_csv(MESH_DIR / "sphere_ses_validation.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.05))

    # --- Panel (a): Analytic sphere SES validation (Continuous vs Legacy Binary EDT) ---
    for mkey, lbl, col, mk in [
        ("legacy_binary_edt", "Stari binarni EDT (Code-New)", "#d62728", "s"),
        ("continuous_ses", "Novi zvezni podvokselni SES", "#1f77b4", "o"),
    ]:
        sub = sorted([r for r in s_rows if r["method"] == mkey], key=lambda r: float(r["voxel_spacing_A"]))
        hs = np.array([float(r["voxel_spacing_A"]) for r in sub])
        dr = np.array([float(r["radius_err_A"]) for r in sub])
        dv = np.array([float(r["rel_volume_err"]) for r in sub])
        ax1.loglog(hs, dr, "-", color=col, lw=BASE_LW * 1.25, marker=mk, ms=BASE_MS, label=lbl + r": $|\Delta R|$ [$\mathrm{\AA}$]")
        ax1.loglog(hs, dv, "--", color=col, lw=BASE_LW * 0.95, marker=mk, ms=BASE_MS * 0.85, mfc="white",
                   label=lbl + r": $|\Delta V|/V$")

    # Reference O(h^2) slope
    hg = np.array([0.25, 0.70])
    ax1.loglog(hg, 0.005 * (hg / 0.70) ** 2, ":", color="#666666", lw=BASE_LW * 0.85, label=r"Naklon $\propto h^2$")
    ax1.annotate(r"$\mathbf{100\times}$ manjša" + "\nnapaka polmera!", xy=(0.35, 0.00066), xytext=(0.43, 0.00018),
                 fontsize=7.6, color="#0b4f8c", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#0b4f8c"),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec="#1f77b4", lw=0.6))
    ax1.set_xlabel(r"Korak mreže voksla $h$ [$\mathrm{\AA}$]")
    ax1.set_ylabel(r"Geometrijska napaka (krogla $R = 10\,\mathrm{\AA}$, $R_p = 1{,}4\,\mathrm{\AA}$)")
    ax1.set_title(r"(a) Validacija zveznega SES proti binarnemu EDT")
    ax1.set_ylim(1.0e-4, 0.4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.0, ncol=2, frameon=True, framealpha=0.95)

    # --- Panel (b): BSA Geometric Fidelity at N = 6000 across key methods ---
    bar_methods = [
        ("legacy_binary_qem", "Stari bin.\nEDT+QEM"),
        ("ses_isotropic", "Izotropna\n(surova)"),
        ("ses_isotropic_vol", "Izotropna\n+V"),
        ("ses_qem_smooth_vol", "QEM+glaj.\n+V"),
        ("ses_qem", "Zvezni\nQEM"),
        ("ses_qem_flip_vol", "ZMAGOVALEC\nQEM+flip+V"),
    ]
    x = np.arange(len(bar_methods))
    w = 0.36
    dv_vals = []
    da_vals = []
    out_vals = []
    for mk, _ in bar_methods:
        r = next(rr for rr in merged if rr["method"] == mk and rr["target_N"] == 6000)
        dv_vals.append(abs(float(r["signed_vol_err"])) * 100.0)
        da_vals.append(float(r["rel_area_err"]) * 100.0)
        out_vals.append(int(r["out_q"]))

    b1 = ax2.bar(x - w / 2, dv_vals, width=w * 0.92, color="#1f77b4", edgecolor="black", lw=0.4, label=r"Napaka volumna $|\Delta V|/V$ [$\%$]")
    b2 = ax2.bar(x + w / 2, da_vals, width=w * 0.92, color="#ff7f0e", edgecolor="black", lw=0.4, label=r"Napaka površine $|\Delta A|/A$ [$\%$]")

    # Annotate outside charges directly above bars where > 0, and checkmark on winner
    for xi, oq, top in zip(x, out_vals, np.maximum(dv_vals, da_vals)):
        if oq > 0:
            ax2.text(xi, top + 0.5, f"{oq} q zunaj!", ha="center", va="bottom", fontsize=7.0, color="#c01010", fontweight="bold")
        elif xi == len(x) - 1:
            ax2.text(xi, top + 0.5, "0 q zunaj\n0,1% dV", ha="center", va="bottom", fontsize=7.0, color="#1a6e1a", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in bar_methods], fontsize=7.5)
    ax2.set_ylabel(r"Relativna geometrijska napaka pri $N = 6000$ [$\%$]")
    ax2.set_title(r"(b) Ohranjanje volumna, površine in nabojev (BSA, $N=6000$)")
    ax2.set_ylim(0.0, 16.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.4, ncol=2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    p_img = IMG_DIR / "fig_prot_ses_and_quality.png"
    fig.savefig(p_img, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_img, UNB_DIR / "fig_prot_ses_and_quality.png")
    plt.close(fig)
    print(f"Saved: {p_img}")


def plot_bem_accuracy(merged: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Plot the 7 clearest, most informative methods (comparing every key design axis!)
    specs = [
        ("ses_isotropic",         "Izotropna (surova)",                   "#d62728", ":",  "x", 0.95),
        ("ses_isotropic_vol",     "Izotropna + V + varovalka",            "#ff7f0e", "--", "s", 1.00),
        ("ses_qem_smooth_vol",    "QEM + tang. glajenje + V",             "#9467bd", "--", "^", 1.00),
        ("legacy_binary_qem",     "Stari binarni EDT + QEM (Code-New)",   "#7f7f7f", "-.", "D", 1.05),
        ("ses_qem",               "Zvezni SES + QEM (surovi)",            "#1f77b4", "-",  "o", 1.10),
        ("ses_elec_qem_flip_vol", "Zvezni SES + QEM(E) + flip + V",       "#17becf", "--", "v", 1.05),
        ("ses_qem_flip_vol",      "ZMAGOVALEC: SES + QEM + flip + V",     "#1a8c2d", "-",  "o", 1.65),
    ]

    for mkey, lbl, col, ls, mk, lw_mult in specs:
        sub = sorted([r for r in merged if r["method"] == mkey], key=lambda r: int(r["n_tri"]))
        ns = np.array([int(r["n_tri"]) for r in sub], dtype=float)
        eiso = np.maximum(np.array([float(r["err_E_iso"]) for r in sub]) * 100.0, 0.008)
        rms = np.array([float(r["rms_dE_kJ_mol"]) for r in sub])
        ms = BASE_MS * (1.35 if mkey == "ses_qem_flip_vol" else 1.0)
        z = 8 if mkey == "ses_qem_flip_vol" else 4
        ax1.loglog(ns, eiso, linestyle=ls, color=col, lw=BASE_LW * lw_mult, marker=mk, ms=ms, label=lbl, zorder=z)
        ax2.loglog(ns, rms, linestyle=ls, color=col, lw=BASE_LW * lw_mult, marker=mk, ms=ms, label=lbl, zorder=z)

    # Panel (a) details: Monomer solvation energy
    ax1.axhline(1.0, color="#444444", ls=":", lw=BASE_LW * 0.75)
    ax1.text(3050, 1.12, r"$1\,\%$ napaka", fontsize=7.2, color="#444444")
    ax1.annotate(r"Stari binarni EDT: konvergira" + "\n" + r"k napačni energiji ($7\,\%$ odmik!)",
                 xy=(10000, 7.06), xytext=(7200, 54.0),
                 fontsize=7.0, color="#555555", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f6f6f6", ec="#999999", lw=0.6))
    ax1.annotate(r"$\mathbf{<1\,\%}$ že pri $N=3000$," + "\n" + r"$\mathbf{0{,}1\,\%}$ pri $N=10\,000$!",
                 xy=(6000, 0.55), xytext=(4600, 0.045),
                 fontsize=7.3, color="#146b22", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#146b22"),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf0", ec="#1a8c2d", lw=0.65))
    ax1.set_xlabel(r"Število trikotnikov na protein $N_{\mathrm{tri}}$")
    ax1.set_ylabel(r"Relativna napaka $E_{\mathrm{iso}}$ proti 14k ref. [$\%$]")
    ax1.set_title(r"(a) Natančnost solvatacijske energije monomera $E_{\mathrm{iso}}$")
    ax1.set_xlim(2700, 11200)
    ax1.set_ylim(0.006, 95.0)

    # Panel (b) details: Dimer binding energy RMS across all 6 poses
    ax2.annotate("Dosledna konvergenca\n" + r"($0{,}018$ pri $6\mathrm{k} \to 0{,}013$ pri $10\mathrm{k}$)",
                 xy=(6000, 0.0184), xytext=(4450, 0.0055),
                 fontsize=7.1, color="#146b22", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#146b22"),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf0", ec="#1a8c2d", lw=0.65))
    ax2.annotate(r"Pri $N\geq 8000$ utež $E$" + "\n" + r"še izboljša ($0{,}0046$)",
                 xy=(10000, 0.0046), xytext=(7800, 0.0048),
                 fontsize=6.9, color="#0d7785", ha="right",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#0d7785"))
    ax2.set_xlabel(r"Število trikotnikov na protein $N_{\mathrm{tri}}$")
    ax2.set_ylabel(r"RMS napaka vezavne energije $\Delta E$ (6 leg) [$\mathrm{kJ/mol}$]")
    ax2.set_title(r"(b) Natančnost vezavne energije $\Delta E$ čez vseh 6 leg dimera")
    ax2.set_xlim(2700, 11200)
    ax2.set_ylim(0.0032, 2.2)

    # Shared clean legend below both panels
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=3, fontsize=7.4, frameon=True, framealpha=0.96)
    fig.tight_layout()
    p_img = IMG_DIR / "fig_prot_bem_accuracy_comparison.png"
    fig.savefig(p_img, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(p_img, UNB_DIR / "fig_prot_bem_accuracy_comparison.png")
    plt.close(fig)
    print(f"Saved: {p_img}")


if __name__ == "__main__":
    merged = merge_benchmark_data()
    plot_ses_and_quality(merged)
    plot_bem_accuracy(merged)
    print("Done generating protein triangulation benchmark plots!")
