from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver


# =============================================================================
# Centralized parameters (codex.md)
# =============================================================================
BASE_LINE = 1.0  #LINETHICKNESS
BASE_DOT = 3.2   #DOT SIZE

PARAMS: dict[str, Any] = {
    "experiment_name": "limiting_tests_dielectric_and_radius",
    "random_seed": 20261218,
    "rep_json_relpath": "OUTPUT/GAREY_pconv2_2026-12-18_14-02-32_689878e1/p_convergence_two_clusters_2026-12-18_14-02-38/representative_clusters.json",
    "gap_label": "short",  # g = 1.0 A between the two tightly packed clusters
    "epsilon_in": 4.0,
    "epsilon_out_test2": 78.54,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "maximum_order": 6,
    "test1_eps_ratios": [0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 7.0, 12.0, 19.635, 25.0],
    "test1_kappas_A_inv": [0.0, 0.05, 0.125, 0.30],
    "kappa_zero_eps": 1.0e-7,  # numerically exact kappa -> 0 limit (kappa*d < 5e-6)
    "test2_radius_fractions": [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.00],
    "test2_kappas_A_inv": [0.05, 0.125, 0.30],
}


def exact_coulomb_two_cluster(
    posA: np.ndarray, qA: np.ndarray, posB: np.ndarray, qB: np.ndarray, eps: float, coul: float
) -> float:
    diff = posA[:, None, :] - posB[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return float((coul / eps) * np.sum((qA[:, None] * qB[None, :]) / dist))


def exact_yukawa_two_cluster(
    posA: np.ndarray, qA: np.ndarray, posB: np.ndarray, qB: np.ndarray, eps_out: float, kappa: float, coul: float
) -> float:
    diff = posA[:, None, :] - posB[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return float((coul / eps_out) * np.sum((qA[:, None] * qB[None, :]) * np.exp(-kappa * dist) / dist))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{PARAMS['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    img_dir = PROJECT_ROOT.parent / "Razumevanje" / "Images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads((PROJECT_ROOT / PARAMS["rep_json_relpath"]).read_text(encoding="utf-8"))
    dx = float(rep["shifts_x_by_gap"][PARAMS["gap_label"]]["dx_A"])
    cA = np.asarray(rep["cA"], dtype=np.float64)
    rA = np.asarray(rep["rA"], dtype=np.float64)
    posA = np.asarray(rep["posA"], dtype=np.float64)
    qA = np.asarray(rep["qA"], dtype=np.float64)
    cB = np.asarray(rep["cB"], dtype=np.float64) + np.array([dx, 0.0, 0.0])
    rB = np.asarray(rep["rB"], dtype=np.float64)
    posB = np.asarray(rep["posB"], dtype=np.float64) + np.array([dx, 0.0, 0.0])
    qB = np.asarray(rep["qB"], dtype=np.float64)

    nA, nB = cA.shape[0], cB.shape[0]
    N = nA + nB
    c_all = np.vstack([cA, cB])
    r_all = np.concatenate([rA, rB])
    pos_all = np.vstack([posA, posB])
    q_all = np.concatenate([qA, qB])
    maskA = np.array([True] * nA + [False] * nB, dtype=bool)

    # Reconstruct sphere labels for each charge by nearest sphere containing it
    lab_all = np.empty(pos_all.shape[0], dtype=np.int64)
    for a in range(pos_all.shape[0]):
        dists = np.linalg.norm(c_all - pos_all[a][None, :], axis=1)
        inside = np.where(dists < r_all)[0]
        lab_all[a] = int(inside[0])

    eps_in = float(PARAMS["epsilon_in"])
    coul = float(PARAMS["coulomb_prefactor_kJ_mol_A_e2"])
    p = int(PARAMS["maximum_order"])

    # -------------------------------------------------------------------------
    # TEST 1: Binding energy vs epsilon_out / epsilon_in for several kappas
    # -------------------------------------------------------------------------
    dE_coul_exact = exact_coulomb_two_cluster(posA, qA, posB, qB, eps_in, coul)
    spheres_t1 = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), eps_in) for j in range(N)]

    t1_rows: list[dict[str, Any]] = []
    for kap in PARAMS["test1_kappas_A_inv"]:
        kap_eff = float(PARAMS["kappa_zero_eps"]) if kap == 0.0 else float(kap)
        for ratio in PARAMS["test1_eps_ratios"]:
            eps_out = eps_in * float(ratio)
            solver = MultiSphereDHSolver(
                spheres_t1,
                epsilon_out=eps_out,
                kappa_A_inverse=kap_eff,
                coulomb_prefactor_kJ_mol_A_e2=coul,
                maximum_order=p,
                device="cpu",
                dtype="float64",
                solver="lu",
            )
            res = solver.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA)
            dE = float(res.binding_energy_kJ_mol)
            t1_rows.append({
                "kappa_A_inv": float(kap),
                "eps_ratio": float(ratio),
                "eps_out": eps_out,
                "dE_kJ_mol": dE,
                "dE_coul_exact_kJ_mol": dE_coul_exact,
            })
    write_csv(out_dir / "test1_dielectric_ratio.csv", t1_rows)

    # Verify exact intersection at kappa=0, eps_ratio=1.0
    row_match = [r for r in t1_rows if r["kappa_A_inv"] == 0.0 and abs(r["eps_ratio"] - 1.0) < 1e-12][0]
    t1_rel_diff = abs(row_match["dE_kJ_mol"] - dE_coul_exact) / abs(dE_coul_exact)
    print(f"[TEST 1] kappa=0, eps_out/eps_in=1: dE={row_match['dE_kJ_mol']:.6f} vs exact Coulomb={dE_coul_exact:.6f} (rel diff={t1_rel_diff:.2e})")

    # -------------------------------------------------------------------------
    # TEST 2: Binding energy vs radius fraction alpha in (0, 1], 1 centered charge/sphere
    # -------------------------------------------------------------------------
    # Use the net charge of each sphere from rep (non-zero varied +/- charges at sphere centers)
    q_center = np.zeros(N, dtype=np.float64)
    for j in range(N):
        q_center[j] = float(np.sum(q_all[lab_all == j]))
    q_center_A = q_center[:nA]
    q_center_B = q_center[nA:]
    lab_center = np.arange(N, dtype=np.int64)
    eps_out_t2 = float(PARAMS["epsilon_out_test2"])

    t2_rows: list[dict[str, Any]] = []
    yukawa_exact_by_kap: dict[float, float] = {}
    for kap in PARAMS["test2_kappas_A_inv"]:
        dE_yuk = exact_yukawa_two_cluster(cA, q_center_A, cB, q_center_B, eps_out_t2, float(kap), coul)
        yukawa_exact_by_kap[float(kap)] = dE_yuk
        for alpha in PARAMS["test2_radius_fractions"]:
            spheres_a = [DielectricSphere(tuple(c_all[j]), float(alpha) * float(r_all[j]), eps_in) for j in range(N)]
            solver = MultiSphereDHSolver(
                spheres_a,
                epsilon_out=eps_out_t2,
                kappa_A_inverse=float(kap),
                coulomb_prefactor_kJ_mol_A_e2=coul,
                maximum_order=p,
                device="cpu",
                dtype="float64",
                solver="lu",
            )
            res = solver.solve_two_cluster_binding(c_all, q_center, lab_center, maskA)
            dE = float(res.binding_energy_kJ_mol)
            t2_rows.append({
                "kappa_A_inv": float(kap),
                "radius_fraction": float(alpha),
                "dE_kJ_mol": dE,
                "dE_yukawa_exact_kJ_mol": dE_yuk,
                "rel_diff_from_yukawa": abs(dE - dE_yuk) / abs(dE_yuk),
            })
        r_min = [r for r in t2_rows if r["kappa_A_inv"] == float(kap) and r["radius_fraction"] == min(PARAMS["test2_radius_fractions"])][0]
        print(f"[TEST 2] kappa={kap:.3f}, alpha={r_min['radius_fraction']}: dE={r_min['dE_kJ_mol']:.6f} vs exact Yukawa={dE_yuk:.6f} (rel diff={r_min['rel_diff_from_yukawa']:.2e})")

    write_csv(out_dir / "test2_radius_fraction.csv", t2_rows)

    (out_dir / "parameters.json").write_text(json.dumps({
        "created_at": datetime.now().astimezone().isoformat(),
        "params": PARAMS,
        "test1_coulomb_exact_kJ_mol": dE_coul_exact,
        "test1_rel_diff_at_ratio1_kappa0": t1_rel_diff,
        "test2_yukawa_exact_by_kappa_kJ_mol": yukawa_exact_by_kap,
        "test2_centered_charges_e": q_center.tolist(),
    }, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Plotting (2D Python plots, codex.md style)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "mathtext.fontset": "stixsans",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5 * BASE_LINE,
        "axes.linewidth": 0.75 * BASE_LINE,
    })

    # Plot 1: Dielectric ratio
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=240)
    styles1 = [
        (0.0, r"$\kappa = 0\,\mathrm{\AA}^{-1}$ (brez soli)", "#c0392b", "o"),
        (0.05, r"$\kappa = 0.05\,\mathrm{\AA}^{-1}$ ($\lambda_D = 20\,\mathrm{\AA}$)", "#2471a3", "s"),
        (0.125, r"$\kappa = 0.125\,\mathrm{\AA}^{-1}$ ($\lambda_D = 8\,\mathrm{\AA}$)", "#1e8449", "^"),
        (0.30, r"$\kappa = 0.30\,\mathrm{\AA}^{-1}$ ($\lambda_D = 3.3\,\mathrm{\AA}$)", "#7d3c98", "D"),
    ]
    for kap, lbl, col, mk in styles1:
        sub = [r for r in t1_rows if r["kappa_A_inv"] == kap]
        xs = [r["eps_ratio"] for r in sub]
        ys = [r["dE_kJ_mol"] for r in sub]
        ax.plot(xs, ys, color=col, linewidth=1.25 * BASE_LINE, marker=mk, markersize=1.0 * BASE_DOT,
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35 * BASE_LINE, label=lbl)

    ax.axhline(dE_coul_exact, color="#222222", linestyle="--", linewidth=1.0 * BASE_LINE,
               label=rf"Točkasti naboji ($\kappa=0, \varepsilon=\varepsilon_{{\mathrm{{in}}}}$): ${dE_coul_exact:.2f}\,\mathrm{{kJ/mol}}$")
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=0.85 * BASE_LINE)
    ax.plot([1.0], [dE_coul_exact], marker="o", markersize=1.8 * BASE_DOT, markerfacecolor="none",
            markeredgecolor="#111111", markeredgewidth=1.1 * BASE_LINE, zorder=6)

    ax.set_xscale("log")
    ax.set_xlabel(r"Razmerje dielektričnosti $\varepsilon_{\mathrm{out}} / \varepsilon_{\mathrm{in}}$")
    ax.set_ylabel(r"Vezavna energija $\Delta E$ [$\mathrm{kJ/mol}$]")
    ax.set_title(r"Test 1: Odvisnost $\Delta E$ od $\varepsilon_{\mathrm{out}} / \varepsilon_{\mathrm{in}}$ ($\varepsilon_{\mathrm{in}} = 4$, $g = 1.0\,\mathrm{\AA}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()
    for dst in (img_dir / "fig_limit_dielectric_ratio.png", out_dir / "fig_limit_dielectric_ratio.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)

    # Plot 2: Radius fraction alpha
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=240)
    styles2 = [
        (0.05, r"$\kappa = 0.05\,\mathrm{\AA}^{-1}$", "#2471a3", "s"),
        (0.125, r"$\kappa = 0.125\,\mathrm{\AA}^{-1}$", "#1e8449", "^"),
        (0.30, r"$\kappa = 0.30\,\mathrm{\AA}^{-1}$", "#7d3c98", "D"),
    ]
    for kap, lbl, col, mk in styles2:
        sub = [r for r in t2_rows if r["kappa_A_inv"] == kap]
        xs = [r["radius_fraction"] for r in sub]
        ys = [r["dE_kJ_mol"] for r in sub]
        y_yuk = yukawa_exact_by_kap[kap]
        ax.plot(xs, ys, color=col, linewidth=1.25 * BASE_LINE, marker=mk, markersize=1.0 * BASE_DOT,
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35 * BASE_LINE, label=lbl)
        ax.axhline(y_yuk, color=col, linestyle="--", linewidth=0.9 * BASE_LINE, alpha=0.8)
        ax.plot([0.0], [y_yuk], marker=mk, markersize=1.2 * BASE_DOT, markerfacecolor="white",
                markeredgecolor=col, markeredgewidth=1.0 * BASE_LINE, zorder=6)

    ax.plot([], [], color="#444444", linestyle="--", linewidth=0.9 * BASE_LINE,
            label=r"Točkasti naboji v slani raztopini (Yukawa, $\alpha \to 0$)")
    ax.set_xlabel(r"Delež polmera $\alpha = R_j / R_{0,j}$")
    ax.set_ylabel(r"Vezavna energija $\Delta E$ [$\mathrm{kJ/mol}$]")
    ax.set_title(r"Test 2: Odvisnost $\Delta E$ od deleža polmera $\alpha$ (en naboj v središču, $\varepsilon_{\mathrm{out}}=78.54$)")
    ax.set_xlim(-0.02, 1.03)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout()
    for dst in (img_dir / "fig_limit_radius_fraction.png", out_dir / "fig_limit_radius_fraction.png"):
        fig.savefig(dst, dpi=240)
    plt.close(fig)
    print("Saved limiting test plots to", img_dir)


if __name__ == "__main__":
    main()
