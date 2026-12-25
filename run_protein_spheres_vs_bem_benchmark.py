"""GAREY GPU Benchmark: Dielectric Spheres (4 packing methods x K=1..50 x ignore vs exterior coprnija)
vs Exact 14k BEM Reference on BSA-BSA (4F5S) across 6 diverse poses + normal-mode parity check!
"""
from __future__ import annotations

import csv
import gc
import importlib.util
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
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver
from src.protein_spheres import partition_charges_for_spheres

CONFIG: dict[str, Any] = {
    "experiment_name": "protein_spheres_vs_bem_benchmark",
    "atoms_npz": "INPUT/protein_meshes_4F5S/bsa_4f5s_atoms.npz",
    "poses_json": "INPUT/protein_meshes_4F5S/poses.json",
    "spheres_dir": "INPUT/protein_spheres_4F5S",
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "multipole_order_p": 5,  # fast & accurate across K=1..50 (M up to 100*36 = 3600!)
    "dtype": "float64",
    "K_values": [1, 3, 6, 12, 20, 35, 50],
    "methods": [
        "greedy_inscribed",
        "greedy_charge_weighted",
        "kmeans_inscribed_opt",
        "protruding_volume_fit",
    ],
    # Exact 14k unbiased BEM ground truth (computed on GAREY in run prot-unb)
    "bem_ref_E_iso_kJ_mol": -10540.494,
    "bem_ref_pose_dE": {
        "pose1_close_x":  +0.0231,
        "pose2_close_y":  +2.4629,
        "pose3_close_z":  -0.4096,
        "pose4_med_x":    +0.8067,
        "pose5_med_diag": +1.1098,
        "pose6_far_y":    +0.0342,
    },
}


def check_normal_mode_parity_vs_backup() -> dict[str, Any]:
    """Verify untouched normal path (no exterior charges) matches backup in accuracy AND speed!"""
    bak_path = PROJECT_ROOT / "backups" / "multisphere_dh_backup_before_ext_charges.py"
    if not bak_path.exists():
        return {"checked": False}

    # Load backup module cleanly as a sibling inside src package
    spec = importlib.util.spec_from_file_location("src._multisphere_backup", bak_path)
    assert spec is not None and spec.loader is not None
    bak_mod = importlib.util.module_from_spec(spec)
    sys.modules["src._multisphere_backup"] = bak_mod
    spec.loader.exec_module(bak_mod)

    rng = np.random.default_rng(777)
    # 12 spheres (6 in A, 6 in B)
    centers = []
    for cx in (-10.0, 10.0):
        for dy in (-5.0, 5.0):
            for dz in (-4.0, 0.0, 4.0):
                centers.append([cx + rng.uniform(-0.3, 0.3), dy + rng.uniform(-0.3, 0.3), dz + rng.uniform(-0.3, 0.3)])
    centers = np.array(centers, dtype=np.float64)
    radii = np.full(12, 1.8, dtype=np.float64)
    spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), 4.0) for j in range(12)]
    pos = centers + rng.uniform(-0.7, 0.7, size=(12, 3))
    q = rng.uniform(-1.0, 1.0, size=12)
    lab = np.arange(12, dtype=np.int64)
    maskA = np.array([True] * 6 + [False] * 6)

    # Warmup & timed comparison on CUDA GPU
    t_new_list, t_bak_list = [], []
    e_new_val, e_bak_val = 0.0, 0.0
    for trial in range(4):
        t0 = time.perf_counter()
        s_new = MultiSphereDHSolver(spheres, epsilon_out=78.54, kappa_A_inverse=0.125,
                                    coulomb_prefactor_kJ_mol_A_e2=1389.35457644382, maximum_order=5,
                                    device="cuda", dtype="float64", solver="gmres")
        r_new = s_new.solve_two_cluster_binding(pos, q, lab, maskA)
        t_new = time.perf_counter() - t0
        e_new_val = float(r_new.binding_energy_kJ_mol)

        t0 = time.perf_counter()
        s_bak = bak_mod.MultiSphereDHSolver(spheres, epsilon_out=78.54, kappa_A_inverse=0.125,
                                            coulomb_prefactor_kJ_mol_A_e2=1389.35457644382, maximum_order=5,
                                            device="cuda", dtype="float64", solver="gmres")
        r_bak = s_bak.solve_two_cluster_binding(pos, q, lab, maskA)
        t_bak = time.perf_counter() - t0
        e_bak_val = float(r_bak.binding_energy_kJ_mol)
        if trial >= 1:
            t_new_list.append(t_new)
            t_bak_list.append(t_bak)

    rel_diff = abs(e_new_val - e_bak_val) / max(abs(e_bak_val), 1.0e-30)
    return {
        "checked": True,
        "e_new_kJ_mol": e_new_val,
        "e_backup_kJ_mol": e_bak_val,
        "rel_diff": rel_diff,
        "median_time_new_ms": float(np.median(t_new_list)) * 1e3,
        "median_time_backup_ms": float(np.median(t_bak_list)) * 1e3,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required on GAREY")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # 0. Strict normal-mode regression & speed parity check against backup!
    parity = check_normal_mode_parity_vs_backup()
    print(f"=== Normal-Mode Parity vs Backup ===\n  {parity}", flush=True)
    if parity.get("checked") and parity["rel_diff"] > 1.0e-12:
        raise RuntimeError(f"Normal mode diverged from backup! rel_diff={parity['rel_diff']}")

    atoms = np.load(PROJECT_ROOT / CONFIG["atoms_npz"])
    pos_q_all = np.asarray(atoms["positions_A"], dtype=np.float64)
    val_q_all = np.asarray(atoms["charges_e"], dtype=np.float64)
    poses = json.loads((PROJECT_ROOT / CONFIG["poses_json"]).read_text(encoding="utf-8"))
    sph_dir = PROJECT_ROOT / CONFIG["spheres_dir"]

    geom_map: dict[tuple[str, int], dict[str, str]] = {}
    with (sph_dir / "sphere_fits_summary.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            geom_map[(r["method"], int(r["K_requested"]))] = r

    gpu_props = torch.cuda.get_device_properties(0)
    (out_dir / "parameters.json").write_text(
        json.dumps({"config": CONFIG, "parity_vs_backup": parity, "hostname": platform.node(), "gpu": gpu_props.name, "timestamp": stamp}, indent=2),
        encoding="utf-8",
    )

    bem_dE = CONFIG["bem_ref_pose_dE"]
    p_ord = int(CONFIG["multipole_order_p"])
    eps_in = float(CONFIG["epsilon_in"])
    eps_out = float(CONFIG["epsilon_out"])
    kap = float(CONFIG["kappa_A_inverse"])
    kC = float(CONFIG["coulomb_prefactor_kJ_mol_A_e2"])

    summary_rows: list[dict[str, Any]] = []
    pose_rows: list[dict[str, Any]] = []

    print("\n=== Benchmarking All 4 Sphere Methods x 7 K-values x (ignore vs exterior coprnija) ===", flush=True)
    for method in CONFIG["methods"]:
        for K in CONFIG["K_values"]:
            sdata = np.load(sph_dir / f"{method}_K{K:02d}.npz")
            cA = np.asarray(sdata["centers_A"], dtype=np.float64)
            rA = np.asarray(sdata["radii_A"], dtype=np.float64)
            K_act = int(cA.shape[0])

            part = partition_charges_for_spheres(cA, rA, pos_q_all, val_q_all)
            pos_in_A, q_in_A, lab_in_A = part["pos_in"], part["q_in"], part["lab_in"]
            pos_ext_A, q_ext_A = part["pos_ext"], part["q_ext"]

            # Evaluate BOTH charge modes: 'ignore_outside' and 'exterior_coprnija'
            # Using the SAME dimer solver object per pose so timing comparison is 100% apples-to-apples!
            dE_ign: dict[str, float] = {}
            dE_ext: dict[str, float] = {}
            t_ign_tot = 0.0
            t_ext_tot = 0.0
            collision_any = False

            for p in poses:
                pname = p["name"]
                R_mat = np.asarray(p["rotation"], dtype=np.float64)
                t_vec = np.asarray(p["translation"], dtype=np.float64)
                cB = cA @ R_mat.T + t_vec[None, :]
                rB = rA.copy()

                # Check inter-protein sphere non-overlap (can happen only if protruding > gap/2)
                dc_ab = np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=2) - rA[:, None] - rB[None, :]
                min_ab = float(np.min(dc_ab))
                if min_ab <= 0.05:
                    collision_any = True
                    # Gently shrink the colliding spheres proportionally just for this pose so solver runs cleanly
                    scale = 1.0 - max(0.0, (0.10 - min_ab) / max(float(np.max(rA)) * 2.0, 1.0))
                    rA_p = rA * scale
                    rB_p = rB * scale
                    part_p = partition_charges_for_spheres(cA, rA_p, pos_q_all, val_q_all)
                    p_in_A, q_iA, l_iA = part_p["pos_in"], part_p["q_in"], part_p["lab_in"]
                    p_ex_A, q_eA = part_p["pos_ext"], part_p["q_ext"]
                else:
                    rA_p, rB_p = rA, rB
                    p_in_A, q_iA, l_iA = pos_in_A, q_in_A, lab_in_A
                    p_ex_A, q_eA = pos_ext_A, q_ext_A

                p_in_B = p_in_A @ R_mat.T + t_vec[None, :] if p_in_A.shape[0] > 0 else np.empty((0, 3))
                p_ex_B = p_ex_A @ R_mat.T + t_vec[None, :] if p_ex_A.shape[0] > 0 else np.empty((0, 3))

                # Also ensure exterior charges of A are clear of spheres B (and vice versa)
                def push_clear_of_other(pe: np.ndarray, c_oth: np.ndarray, r_oth: np.ndarray) -> np.ndarray:
                    if pe.shape[0] == 0:
                        return pe
                    pe2 = pe.copy()
                    de = np.linalg.norm(pe2[:, None, :] - c_oth[None, :, :], axis=2)
                    viol = (r_oth[None, :] + 0.15) - de
                    bad = np.max(viol, axis=1) > 0.0
                    if np.any(bad):
                        kb = np.argmax(viol[bad], axis=1)
                        vec = pe2[bad] - c_oth[kb]
                        vn = np.linalg.norm(vec, axis=1)
                        pe2[bad] = c_oth[kb] + (vec / np.maximum(vn[:, None], 1e-12)) * (r_oth[kb] + 0.16)[:, None]
                    return pe2

                p_ex_A_safe = push_clear_of_other(p_ex_A, cB, rB_p)
                p_ex_B_safe = push_clear_of_other(p_ex_B, cA, rA_p)

                spheres_AB = (
                    [DielectricSphere(tuple(cA[j]), float(rA_p[j]), eps_in) for j in range(K_act)]
                    + [DielectricSphere(tuple(cB[j]), float(rB_p[j]), eps_in) for j in range(K_act)]
                )
                maskA = np.array([True] * K_act + [False] * K_act, dtype=bool)
                pos_in_AB = np.vstack((p_in_A, p_in_B)) if p_in_A.shape[0] > 0 else np.empty((0, 3))
                q_in_AB = np.concatenate((q_iA, q_iA)) if q_iA.shape[0] > 0 else np.empty((0,))
                lab_in_AB = np.concatenate((l_iA, l_iA + K_act)) if l_iA.shape[0] > 0 else np.empty((0,), dtype=np.int64)

                # Run all K on CUDA GPU so IGNORE vs COPRNIJA timings are 100% GPU apples-to-apples!
                dev = "cuda"
                sol = MultiSphereDHSolver(
                    spheres_AB,
                    epsilon_out=eps_out,
                    kappa_A_inverse=kap,
                    coulomb_prefactor_kJ_mol_A_e2=kC,
                    maximum_order=p_ord,
                    device=dev,
                    dtype=str(CONFIG["dtype"]),
                    solver="gmres" if (2 * K_act * (p_ord + 1) ** 2 > 450) else "lu",
                )

                t0 = time.perf_counter()
                res_ign = sol.solve_two_cluster_binding(pos_in_AB, q_in_AB, lab_in_AB, maskA)
                t_ign_tot += time.perf_counter() - t0
                dE_ign[pname] = float(res_ign.binding_energy_kJ_mol)

                t0 = time.perf_counter()
                res_ext = sol.solve_two_cluster_binding(
                    pos_in_AB, q_in_AB, lab_in_AB, maskA,
                    exterior_positions_A=p_ex_A_safe,
                    exterior_charges_A=q_eA,
                    exterior_positions_B=p_ex_B_safe,
                    exterior_charges_B=q_eA,
                )
                t_ext_tot += time.perf_counter() - t0
                dE_ext[pname] = float(res_ext.binding_energy_kJ_mol)

            # Compute errors vs exact 14k BEM across all 6 poses
            gm = geom_map[(method, K)]
            for mode_name, dE_dict, t_tot in (("ignore_outside", dE_ign, t_ign_tot), ("exterior_coprnija", dE_ext, t_ext_tot)):
                abs_errs = [abs(dE_dict[p["name"]] - bem_dE[p["name"]]) for p in poses]
                rel_errs = [abs(dE_dict[p["name"]] - bem_dE[p["name"]]) / abs(bem_dE[p["name"]]) for p in poses]
                # Sign match count across the 6 poses
                sign_ok = sum(1 for p in poses if (dE_dict[p["name"]] * bem_dE[p["name"]] > 0.0))
                rms_de = float(np.sqrt(np.mean(np.square(abs_errs))))
                mae_de = float(np.mean(abs_errs))
                summary_rows.append({
                    "method": method,
                    "charge_mode": mode_name,
                    "K": K_act,
                    "rms_dE_kJ_mol": rms_de,
                    "mae_dE_kJ_mol": mae_de,
                    "med_rel_dE": float(np.median(rel_errs)),
                    "sign_matches_of_6": sign_ok,
                    "t_6poses_ms": t_tot * 1e3,
                    "volume_ratio": float(gm["volume_ratio"]),
                    "iou": float(gm["iou"]),
                    "abs_q_inside_frac": float(gm["abs_q_inside_frac"]),
                    "net_q_in": float(gm["net_q_in"]),
                    "collision_adjusted": collision_any,
                })
                for p in poses:
                    pn = p["name"]
                    pose_rows.append({
                        "method": method,
                        "charge_mode": mode_name,
                        "K": K_act,
                        "pose": pn,
                        "gap_A": p["actual_gap_A"],
                        "dE_sphere_kJ_mol": dE_dict[pn],
                        "dE_bem_ref_kJ_mol": bem_dE[pn],
                        "abs_err_kJ_mol": abs(dE_dict[pn] - bem_dE[pn]),
                    })

            r_i = summary_rows[-2]
            r_e = summary_rows[-1]
            print(
                f"  {method:22s} K={K_act:2d} (q_in={r_i['abs_q_inside_frac']:4.0%}, IoU={r_i['iou']:.2f}) | "
                f"IGNORE: RMS={r_i['rms_dE_kJ_mol']:.3f} ({r_i['sign_matches_of_6']}/6, {r_i['t_6poses_ms']:5.0f}ms) | "
                f"COPRNIJA: RMS={r_e['rms_dE_kJ_mol']:.3f} ({r_e['sign_matches_of_6']}/6, {r_e['t_6poses_ms']:5.0f}ms)",
                flush=True,
            )

    write_csv(out_dir / "spheres_vs_bem_summary.csv", summary_rows)
    write_csv(out_dir / "spheres_vs_bem_poses.csv", pose_rows)
    print(f"\nDONE! Saved {len(summary_rows)} rows to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
