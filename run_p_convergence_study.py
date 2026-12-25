from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch with CUDA is required on GAREY") from exc

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver


# =============================================================================
# Centralized experiment parameters (100% reproducible)
# =============================================================================
PARAMS: dict[str, Any] = {
    "experiment_name": "p_convergence_two_clusters",
    "random_seed": 20261218,
    "n_ensemble": 8,
    "spheres_per_cluster_range": [5, 6],      # each cluster has 5..6 spheres (total N = 10..12)
    "radius_range_A": [1.5, 5.2],             # strongly heterogeneous sphere radii (>3x ratio)
    "min_intra_gap_A": 0.05,                  # tightly touching (strictly disjoint) inside cluster
    "max_intra_gap_A": 0.25,                  # tight 3D contact packing
    "charges_per_sphere_range": [3, 6],       # 3..6 random charges per sphere
    "charge_magnitude_range_e": [0.25, 2.25], # varying positive & negative charge magnitudes
    "charge_radius_frac_min": 0.15,
    "charge_radius_frac_max": 0.72,           # realistic off-center charges inside spheres
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,                 # Debye length lambda_D = 8.0 A (~150 mM NaCl)
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "gaps_A": {
        "short": 1.0,    # 0.125 lambda_D (tight contact / binding)
        "medium": 8.0,   # 1.000 lambda_D (intermediate Debye scale)
        "long": 24.0,    # 3.000 lambda_D (far field / asymptotic)
    },
    "orders": list(range(0, 15)),             # p = 0, 1, ..., 14
    "p_ref": 16,                              # high-order float64 reference for tight contacts
    "gmres_rtol_fp64": 1.0e-12,
    "gmres_maxiter": 120,
    "representative_cluster_idx": 0,          # exported to JSON for Mathematica 3D visualization
}


def generate_compact_random_cluster(
    n_spheres: int,
    radius_range: tuple[float, float],
    min_gap: float,
    max_gap: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a compact 3D cluster of tightly touching non-overlapping spheres with strongly varied radii."""
    radii = rng.uniform(radius_range[0], radius_range[1], size=n_spheres)
    # Guarantee visible size diversity in every cluster (at least one large and one small sphere)
    if n_spheres >= 3:
        radii[0] = float(rng.uniform(radius_range[1] - 0.8, radius_range[1]))
        radii[1] = float(rng.uniform(radius_range[0], radius_range[0] + 0.6))
        rng.shuffle(radii)
    centers = np.zeros((n_spheres, 3), dtype=np.float64)

    for j in range(1, n_spheres):
        placed = False
        for _ in range(5000):
            anchor = int(rng.integers(0, j))
            direction = rng.normal(size=3)
            norm = float(np.linalg.norm(direction))
            if norm < 1e-12:
                continue
            direction /= norm
            gap = float(rng.uniform(min_gap, max_gap))
            cand = centers[anchor] + direction * (radii[anchor] + radii[j] + gap)
            dists = np.linalg.norm(centers[:j] - cand[None, :], axis=1)
            if np.all(dists >= radii[:j] + radii[j] + min_gap - 1e-9):
                centers[j] = cand
                placed = True
                break
        if not placed:
            raise RuntimeError("Failed to place non-overlapping sphere in cluster")

    # Recenter cluster around its geometric centroid
    centers -= np.mean(centers, axis=0, keepdims=True)
    return centers, radii


def generate_random_charges_for_cluster(
    centers: np.ndarray,
    radii: np.ndarray,
    charges_per_sphere_range: tuple[int, int],
    mag_range: tuple[float, float],
    frac_min: float,
    frac_max: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate random positive and negative charges of varying magnitudes inside each sphere."""
    pos_list: list[np.ndarray] = []
    q_list: list[float] = []
    lab_list: list[int] = []

    for j in range(centers.shape[0]):
        n_q = int(rng.integers(charges_per_sphere_range[0], charges_per_sphere_range[1] + 1))
        for _ in range(n_q):
            direction = rng.normal(size=3)
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            # Sample radius fraction skewed slightly toward outer half (realistic surface groups)
            u = float(rng.uniform(0.0, 1.0))
            frac = frac_min + (frac_max - frac_min) * (u ** 0.5)
            pos = centers[j] + direction * (frac * float(radii[j]))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            mag = float(rng.uniform(mag_range[0], mag_range[1]))
            pos_list.append(pos)
            q_list.append(sign * mag)
            lab_list.append(j)

    q_arr = np.asarray(q_list, dtype=np.float64)
    # Ensure both signs appear and net charge isn't accidentally ~0 for every cluster
    if np.all(q_arr > 0) or np.all(q_arr < 0):
        q_arr[0] = -q_arr[0]
    return np.vstack(pos_list), q_arr, np.asarray(lab_list, dtype=np.int64)


def shift_cluster_B_to_gap(
    cA: np.ndarray,
    rA: np.ndarray,
    cB: np.ndarray,
    rB: np.ndarray,
    target_gap_A: float,
) -> float:
    """Find x-shift > 0 for cluster B such that the EXACT minimum surface-to-surface gap equals target_gap_A."""
    # Exact analytic minimum shift along +x:
    # For each pair (i in A, j in B), we need:
    #   ((xB_j + dx) - xA_i)^2 + (yB_j - yA_i)^2 + (zB_j - zA_i)^2 >= (rA_i + rB_j + target_gap_A)^2
    # Taking the max over all pairs gives the exact dx where the closest pair has surface gap == target_gap_A.
    dx_req = -1.0e9
    for i in range(cA.shape[0]):
        for j in range(cB.shape[0]):
            d_perp2 = (cB[j, 1] - cA[i, 1]) ** 2 + (cB[j, 2] - cA[i, 2]) ** 2
            d_target = float(rA[i] + rB[j] + target_gap_A)
            if d_perp2 < d_target * d_target:
                dx_pair = (cA[i, 0] - cB[j, 0]) + math.sqrt(d_target * d_target - d_perp2)
                if dx_pair > dx_req:
                    dx_req = dx_pair

    # Verify exact minimum gap
    cB_shifted = cB + np.array([dx_req, 0.0, 0.0])
    min_gap = float("inf")
    for i in range(cA.shape[0]):
        for j in range(cB.shape[0]):
            g = float(np.linalg.norm(cB_shifted[j] - cA[i])) - float(rA[i] + rB[j])
            if g < min_gap:
                min_gap = g
    if abs(min_gap - target_gap_A) > 1e-6:
        raise RuntimeError(f"Gap verification failed: got {min_gap}, expected {target_gap_A}")
    return dx_req


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required on GAREY!")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{PARAMS['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(PARAMS["random_seed"])
    eps_in = float(PARAMS["epsilon_in"])
    eps_out = float(PARAMS["epsilon_out"])
    kappa = float(PARAMS["kappa_A_inverse"])
    coul = float(PARAMS["coulomb_prefactor_kJ_mol_A_e2"])
    orders = [int(p) for p in PARAMS["orders"]]
    p_ref = int(PARAMS["p_ref"])
    all_orders = orders + [p_ref]

    # 1. Generate ensemble of random two-cluster pairs
    ensemble = []
    for idx in range(int(PARAMS["n_ensemble"])):
        nA = int(rng.integers(PARAMS["spheres_per_cluster_range"][0], PARAMS["spheres_per_cluster_range"][1] + 1))
        nB = int(rng.integers(PARAMS["spheres_per_cluster_range"][0], PARAMS["spheres_per_cluster_range"][1] + 1))
        cA, rA = generate_compact_random_cluster(
            nA, tuple(PARAMS["radius_range_A"]), float(PARAMS["min_intra_gap_A"]), float(PARAMS["max_intra_gap_A"]), rng
        )
        cB, rB = generate_compact_random_cluster(
            nB, tuple(PARAMS["radius_range_A"]), float(PARAMS["min_intra_gap_A"]), float(PARAMS["max_intra_gap_A"]), rng
        )
        posA, qA, labA = generate_random_charges_for_cluster(
            cA, rA,
            tuple(PARAMS["charges_per_sphere_range"]),
            tuple(PARAMS["charge_magnitude_range_e"]),
            float(PARAMS["charge_radius_frac_min"]),
            float(PARAMS["charge_radius_frac_max"]),
            rng,
        )
        posB, qB, labB = generate_random_charges_for_cluster(
            cB, rB,
            tuple(PARAMS["charges_per_sphere_range"]),
            tuple(PARAMS["charge_magnitude_range_e"]),
            float(PARAMS["charge_radius_frac_min"]),
            float(PARAMS["charge_radius_frac_max"]),
            rng,
        )
        ensemble.append({
            "idx": idx,
            "nA": nA, "nB": nB,
            "cA": cA, "rA": rA, "posA": posA, "qA": qA, "labA": labA,
            "cB": cB, "rB": rB, "posB": posB, "qB": qB, "labB": labB,
            "net_qA": float(np.sum(qA)),
            "net_qB": float(np.sum(qB)),
        })

    # Export representative cluster pair for Mathematica 3D rendering
    rep = ensemble[int(PARAMS["representative_cluster_idx"])]
    rep_export: dict[str, Any] = {
        "cluster_idx": rep["idx"],
        "nA": rep["nA"],
        "nB": rep["nB"],
        "net_qA": rep["net_qA"],
        "net_qB": rep["net_qB"],
        "cA": rep["cA"].tolist(),
        "rA": rep["rA"].tolist(),
        "posA": rep["posA"].tolist(),
        "qA": rep["qA"].tolist(),
        "cB": rep["cB"].tolist(),
        "rB": rep["rB"].tolist(),
        "posB": rep["posB"].tolist(),
        "qB": rep["qB"].tolist(),
        "shifts_x_by_gap": {},
    }
    for gap_label, gap_A in PARAMS["gaps_A"].items():
        dx = shift_cluster_B_to_gap(rep["cA"], rep["rA"], rep["cB"], rep["rB"], float(gap_A))
        rep_export["shifts_x_by_gap"][gap_label] = {"gap_A": float(gap_A), "dx_A": float(dx)}
    (out_dir / "representative_clusters.json").write_text(json.dumps(rep_export, indent=2), encoding="utf-8")

    # 2. Run convergence sweep over all clusters, all 3 gaps, and p = 0..12 + p_ref = 14 (FP64 + FP32 check)
    raw_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for item in ensemble:
        idx = item["idx"]
        nA, nB = item["nA"], item["nB"]
        N = nA + nB
        cA, rA, posA, qA, labA = item["cA"], item["rA"], item["posA"], item["qA"], item["labA"]
        cB, rB, posB, qB, labB = item["cB"], item["rB"], item["posB"], item["qB"], item["labB"]
        maskA = np.array([True] * nA + [False] * nB, dtype=bool)
        r_all = np.concatenate([rA, rB])
        q_all = np.concatenate([qA, qB])
        lab_all = np.concatenate([labA, labB + nA])

        for gap_label, gap_A in PARAMS["gaps_A"].items():
            dx = shift_cluster_B_to_gap(cA, rA, cB, rB, float(gap_A))
            c_all = np.vstack([cA, cB + np.array([dx, 0.0, 0.0])])
            pos_all = np.vstack([posA, posB + np.array([dx, 0.0, 0.0])])
            spheres = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), eps_in) for j in range(N)]

            # Compute exact p_ref reference in float64
            solver_ref = MultiSphereDHSolver(
                spheres,
                epsilon_out=eps_out,
                kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul,
                maximum_order=p_ref,
                device="cuda",
                dtype="float64",
                solver="gmres",
                gmres_rtol=float(PARAMS["gmres_rtol_fp64"]),
                gmres_maxiter=int(PARAMS["gmres_maxiter"]),
            )
            res_ref = solver_ref.solve_charges(pos_all, q_all, lab_all)
            bind_ref = solver_ref.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA)
            dE_ref = float(bind_ref.binding_energy_kJ_mol)
            Eint_ref = float(res_ref.interaction_energy_kJ_mol)
            Ereac_ref = float(res_ref.reaction_energy_kJ_mol)
            del solver_ref
            torch.cuda.empty_cache()

            # Sweep p = 0..12 in float64 AND float32
            for p in orders:
                s64 = MultiSphereDHSolver(
                    spheres,
                    epsilon_out=eps_out,
                    kappa_A_inverse=kappa,
                    coulomb_prefactor_kJ_mol_A_e2=coul,
                    maximum_order=p,
                    device="cuda",
                    dtype="float64",
                    solver="gmres",
                    gmres_rtol=float(PARAMS["gmres_rtol_fp64"]),
                    gmres_maxiter=int(PARAMS["gmres_maxiter"]),
                )
                r64 = s64.solve_charges(pos_all, q_all, lab_all)
                b64 = s64.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA)
                dE_64 = float(b64.binding_energy_kJ_mol)
                Eint_64 = float(r64.interaction_energy_kJ_mol)
                Ereac_64 = float(r64.reaction_energy_kJ_mol)

                s32 = MultiSphereDHSolver(
                    spheres,
                    epsilon_out=eps_out,
                    kappa_A_inverse=kappa,
                    coulomb_prefactor_kJ_mol_A_e2=coul,
                    maximum_order=p,
                    device="cuda",
                    dtype="float32",
                    solver="gmres",
                    gmres_maxiter=int(PARAMS["gmres_maxiter"]),
                )
                b32 = s32.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA)
                dE_32 = float(b32.binding_energy_kJ_mol)

                raw_rows.append({
                    "cluster_idx": idx,
                    "N": N,
                    "nA": nA,
                    "nB": nB,
                    "n_charges": int(q_all.shape[0]),
                    "net_qA": item["net_qA"],
                    "net_qB": item["net_qB"],
                    "gap_label": gap_label,
                    "gap_A": float(gap_A),
                    "p": p,
                    "p_ref": p_ref,
                    "dE_fp64": dE_64,
                    "dE_fp32": dE_32,
                    "dE_ref": dE_ref,
                    "Eint_fp64": Eint_64,
                    "Eint_ref": Eint_ref,
                    "Ereac_fp64": Ereac_64,
                    "Ereac_ref": Ereac_ref,
                    "rel_err_dE_fp64": abs(dE_64 - dE_ref) / max(abs(dE_ref), 1e-30),
                    "rel_err_dE_fp32": abs(dE_32 - dE_ref) / max(abs(dE_ref), 1e-30),
                    "rel_err_Eint_fp64": abs(Eint_64 - Eint_ref) / max(abs(Eint_ref), 1e-30),
                    "rel_err_Ereac_fp64": abs(Ereac_64 - Ereac_ref) / max(abs(Ereac_ref), 1e-30),
                })

            print(
                f"[cluster {idx} (N={N:2d}, qA={item['net_qA']:+5.2f}, qB={item['net_qB']:+5.2f}) | "
                f"{gap_label:6s} gap={gap_A:4.1f} A] dE_ref={dE_ref:+.4e} kJ/mol | "
                f"relErr(p=4)={raw_rows[-11]['rel_err_dE_fp64']:.2e}, "
                f"relErr(p=8)={raw_rows[-7]['rel_err_dE_fp64']:.2e}, "
                f"relErr(p=14)={raw_rows[-1]['rel_err_dE_fp64']:.2e}",
                flush=True,
            )

    write_csv(out_dir / "p_convergence_raw.csv", raw_rows)

    # 3. Aggregate summary across ensemble (median, geometric mean, min, max)
    summary_rows: list[dict[str, Any]] = []
    for gap_label, gap_A in PARAMS["gaps_A"].items():
        for p in orders:
            sub = [r for r in raw_rows if r["gap_label"] == gap_label and r["p"] == p]
            e_dE64 = np.array([r["rel_err_dE_fp64"] for r in sub], dtype=np.float64)
            e_dE32 = np.array([r["rel_err_dE_fp32"] for r in sub], dtype=np.float64)
            e_Eint = np.array([r["rel_err_Eint_fp64"] for r in sub], dtype=np.float64)
            e_Ereac = np.array([r["rel_err_Ereac_fp64"] for r in sub], dtype=np.float64)
            summary_rows.append({
                "gap_label": gap_label,
                "gap_A": float(gap_A),
                "p": p,
                "med_rel_err_dE_fp64": float(np.median(e_dE64)),
                "min_rel_err_dE_fp64": float(np.min(e_dE64)),
                "max_rel_err_dE_fp64": float(np.max(e_dE64)),
                "med_rel_err_dE_fp32": float(np.median(e_dE32)),
                "med_rel_err_Eint_fp64": float(np.median(e_Eint)),
                "med_rel_err_Ereac_fp64": float(np.median(e_Ereac)),
            })
    write_csv(out_dir / "p_convergence_summary.csv", summary_rows)

    elapsed = time.perf_counter() - t_start
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "elapsed_s": elapsed,
        "params": PARAMS,
        "environment": {
            "hostname": platform.node(),
            "cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "peak_rss_GB": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3),
        },
        "ensemble_metadata": [
            {
                "idx": e["idx"], "nA": e["nA"], "nB": e["nB"],
                "n_charges": int(e["qA"].shape[0] + e["qB"].shape[0]),
                "net_qA": e["net_qA"], "net_qB": e["net_qB"],
            }
            for e in ensemble
        ],
    }
    (out_dir / "parameters.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== SUMMARY (median rel error of binding energy dE vs p_ref={p_ref}) [{elapsed:.1f}s] ===")
    for gap_label in ("short", "medium", "long"):
        sub = [r for r in summary_rows if r["gap_label"] == gap_label]
        vals = " | ".join(f"p={r['p']:2d}:{r['med_rel_err_dE_fp64']:.1e}" for r in sub if r["p"] in (0, 2, 4, 6, 8, 10, 12, 14))
        print(f"  {gap_label:6s} ({PARAMS['gaps_A'][gap_label]:4.1f} A): {vals}")


if __name__ == "__main__":
    main()
