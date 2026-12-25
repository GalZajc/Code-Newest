"""GAREY GPU BEM Electrostatic Accuracy Benchmark for BSA (4F5S) Protein Triangulations.

Evaluates all competing triangulation strategies across multiple triangle budgets
N_tri in {3000, 4500, 6000, 8000, 10000} per monomer on:
  1. Monomer reaction (solvation) energy E_reac
  2. Dimer binding energy Delta E = E_AB - E_A - E_B across 6 diverse poses
     (3 surface-to-surface gaps: close 3.5 A, medium 7.5 A, far 14.0 A x
      distinct relative orientations presenting completely different charged patches!)
  3. Direct inter-protein Coulomb/reaction contribution & GMRES Schur iteration counts

Reference ground truth: ultra-fine 16,000-triangle monomer (32,000-triangle dimer!)
homodimer BEM Schur calculation on GAREY RTX 3060 (cross-checked against 14,000!).
"""
from __future__ import annotations

import csv
import gc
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
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_cache import BEMRigidPoseSweep, rigid_transform_points

# =============================================================================
# Centralized Parameters (100% reproducible)
# =============================================================================
CONFIG: dict[str, Any] = {
    "experiment_name": "protein_triangulation_bem_benchmark",
    "mesh_cache_dir": "INPUT/protein_meshes_4F5S",
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,  # ~150 mM physiological NaCl (Debye length = 8.0 A)
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "dtype": "float32",
    "intra_near_factor": 3.0,
    "intra_med_factor": 20.0,
    "intra_med_order": 2,
    "intra_near_outer_order": 5,
    "cross_near_factor": 3.0,
    "cross_med_factor": 20.0,
    "cross_med_order": 2,
    "cross_near_outer_order": 5,
    "reference_files": [
        ("ref_14000", "ref_ses_smooth_vol_14000.npz"),
        ("ref_16000", "ref_ses_smooth_vol_16000.npz"),
    ],
    "methods": [
        "legacy_binary_qem",
        "ses_qem",
        "ses_isotropic",
        "ses_isotropic_vol",
        "ses_adaptive_iso_vol",
        "ses_qem_smooth_vol",
        "ses_elec_qem_vol",
    ],
    "target_budgets": [3000, 4500, 6000, 8000, 10000],
}


def rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float64)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def find_exact_gap_translation(
    verts_A: np.ndarray,
    verts_B_rot: np.ndarray,
    direction: np.ndarray,
    target_gap_A: float,
) -> tuple[np.ndarray, float]:
    """Find translation t = s * u_hat so min surface-to-surface vertex distance equals target_gap_A."""
    u = np.asarray(direction, dtype=np.float64)
    u = u / np.linalg.norm(u)
    tree_A = cKDTree(verts_A)

    # Bounding-box lower and upper bracket for s along u
    proj_A = verts_A @ u
    proj_B = verts_B_rot @ u
    s_hi = float(np.max(proj_A) - np.min(proj_B)) + target_gap_A + 5.0
    s_lo = max(10.0, float(np.max(proj_A) - np.min(proj_B)) - 35.0)

    def min_dist(s: float) -> float:
        d, _ = tree_A.query(verts_B_rot + s * u[None, :], workers=-1)
        return float(np.min(d))

    # Ensure s_lo is closer than target_gap (or colliding) and s_hi is farther
    while min_dist(s_lo) > target_gap_A and s_lo > 1.0:
        s_lo *= 0.7
    while min_dist(s_hi) < target_gap_A:
        s_hi += 10.0

    for _ in range(28):
        s_mid = 0.5 * (s_lo + s_hi)
        if min_dist(s_mid) < target_gap_A:
            s_lo = s_mid
        else:
            s_hi = s_mid
    s_opt = s_hi
    return s_opt * u, min_dist(s_opt)


def build_six_poses(ref_verts: np.ndarray) -> list[dict[str, Any]]:
    """Construct 6 diverse non-overlapping BSA-BSA dimer poses (3 gaps x diverse orientations)."""
    specs = [
        ("pose1_close_x",     [1.0, 0.0, 0.0], (0.0, 0.0, 0.0),     3.5, "Blizu (3,5 A), os x, 0 deg"),
        ("pose2_close_y",     [0.0, 1.0, 0.0], (35.0, 0.0, 90.0),   3.5, "Blizu (3,5 A), os y, rot 90 deg"),
        ("pose3_close_z",     [0.0, 0.0, 1.0], (0.0, 160.0, 45.0),  3.5, "Blizu (3,5 A), os z, rot 160 deg"),
        ("pose4_med_x",       [1.0, 0.0, 0.0], (90.0, 25.0, 0.0),   7.5, "Srednje (7,5 A), os x, rot 90 deg"),
        ("pose5_med_diag",    [1.0, 1.0, 1.0], (0.0, 60.0, 120.0),  7.5, "Srednje (7,5 A), diag., rot 120 deg"),
        ("pose6_far_y",       [0.0, 1.0, 0.0], (70.0, 45.0, 0.0),  14.0, "Dalec (14,0 A), os y, rot 70 deg"),
    ]
    poses: list[dict[str, Any]] = []
    for name, u, angles, gap, desc in specs:
        R = rot_xyz(*angles)
        vb_rot = ref_verts @ R.T
        t, actual_gap = find_exact_gap_translation(ref_verts, vb_rot, np.array(u), gap)
        poses.append({
            "name": name,
            "description": desc,
            "target_gap_A": gap,
            "actual_gap_A": actual_gap,
            "center_dist_A": float(np.linalg.norm(t)),
            "rotation": R.tolist(),
            "translation": t.tolist(),
        })
    return poses


def direct_inter_protein_yukawa_energy(
    pos_A: np.ndarray,
    q_A: np.ndarray,
    pos_B: np.ndarray,
    q_B: np.ndarray,
    eps_in: float,
    coulomb_prefac: float,
) -> float:
    """Note: BEM binding reaction energy Delta E_reac is the solvent-screening part of Delta E.

    The bare direct inter-protein Coulomb energy in vacuum/eps_out is strictly geometry-independent
    of the surface mesh (same exact value for all meshes!). For total binding energy
    Delta E_tot = Delta E_coul(eps_out) + Delta E_reac_eff, the mesh ONLY affects Delta E_reac!
    Wait: in our exact two-body BEM formulation, Delta E_bind = Delta E_reac (since there are no
    direct inter-body charges inside the same cavity — A and B communicate exclusively through
    the exterior solvent via the boundary integral!).
    """
    return 0.0


def evaluate_mesh(
    npz_path: Path,
    pos_q: np.ndarray,
    val_q: np.ndarray,
    poses: list[dict[str, Any]],
) -> dict[str, Any]:
    data = np.load(npz_path)
    verts = np.asarray(data["vertices"], dtype=np.float64)
    faces = np.asarray(data["faces"], dtype=np.int64)
    tris = verts[faces]
    n_tri = int(faces.shape[0])

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sweep = BEMRigidPoseSweep(
        tris,
        pos_q,
        val_q,
        identical_bodies=True,
        epsilon_in=float(CONFIG["epsilon_in"]),
        epsilon_out=float(CONFIG["epsilon_out"]),
        kappa_A_inverse=float(CONFIG["kappa_A_inverse"]),
        coulomb_prefactor_kJ_mol_A_e2=float(CONFIG["coulomb_prefactor_kJ_mol_A_e2"]),
        device="cuda",
        dtype=str(CONFIG["dtype"]),
        intra_near_factor=float(CONFIG["intra_near_factor"]),
        intra_med_factor=float(CONFIG["intra_med_factor"]),
        intra_med_order=int(CONFIG["intra_med_order"]),
        intra_near_outer_order=int(CONFIG["intra_near_outer_order"]),
        cross_near_factor=float(CONFIG["cross_near_factor"]),
        cross_med_factor=float(CONFIG["cross_med_factor"]),
        cross_med_order=int(CONFIG["cross_med_order"]),
        cross_near_outer_order=int(CONFIG["cross_near_outer_order"]),
    )
    e_iso = float(sweep.E_iso_A)
    t_pre = float(sweep.precompute_time_s)

    pose_dE: dict[str, float] = {}
    pose_iters: dict[str, int] = {}
    t_poses = 0.0
    for p in poses:
        R = np.asarray(p["rotation"], dtype=np.float64)
        t = np.asarray(p["translation"], dtype=np.float64)
        res = sweep.evaluate_pose(R, t)
        pose_dE[p["name"]] = float(res.binding_reaction_energy_kJ_mol)
        pose_iters[p["name"]] = int(res.schur_iterations)
        t_poses += float(res.cross_assembly_time_s + res.solve_time_s)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    del sweep
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_tri": n_tri,
        "E_iso_kJ_mol": e_iso,
        "pose_dE": pose_dE,
        "pose_iters": pose_iters,
        "t_precompute_s": t_pre,
        "t_poses_total_s": t_poses,
        "peak_vram_gb": peak_vram_gb,
        "peak_rss_gb": peak_rss_gb,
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

    cache_dir = PROJECT_ROOT / CONFIG["mesh_cache_dir"]
    atoms = np.load(cache_dir / "bsa_4f5s_atoms.npz")
    pos_all = np.asarray(atoms["positions_A"], dtype=np.float64)
    q_all = np.asarray(atoms["charges_e"], dtype=np.float64)
    nz = np.abs(q_all) > 1.0e-12
    pos_q = pos_all[nz]
    val_q = q_all[nz]

    gpu_props = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu_props.name} ({gpu_props.total_memory / 1024**3:.2f} GB VRAM)", flush=True)
    print(f"BSA 4F5S nonzero charges: {pos_q.shape[0]} (net_q = {val_q.sum():.3f} e)", flush=True)

    # Build 6 exact non-overlapping poses on finest reference mesh
    ref_v = np.asarray(np.load(cache_dir / "ref_ses_smooth_vol_16000.npz")["vertices"], dtype=np.float64)
    poses = build_six_poses(ref_v)
    (out_dir / "poses.json").write_text(json.dumps(poses, indent=2), encoding="utf-8")
    (out_dir / "parameters.json").write_text(
        json.dumps({"config": CONFIG, "hostname": platform.node(), "gpu": gpu_props.name, "timestamp": stamp}, indent=2),
        encoding="utf-8",
    )
    print("\n=== 6 BSA-BSA Dimer Poses ===", flush=True)
    for p in poses:
        print(f"  {p['name']:16s} | gap={p['actual_gap_A']:5.2f} A | center_dist={p['center_dist_A']:6.2f} A | {p['description']}", flush=True)

    # 1. Evaluate high-res references (14k and 16k -> use highest successful as ground truth!)
    print("\n=== Evaluating High-Res Reference Meshes ===", flush=True)
    ref_results: dict[str, dict[str, Any]] = {}
    best_ref_key = ""
    for rkey, rfile in CONFIG["reference_files"]:
        try:
            res = evaluate_mesh(cache_dir / rfile, pos_q, val_q, poses)
            ref_results[rkey] = res
            best_ref_key = rkey
            de_str = ", ".join(f"{res['pose_dE'][p['name']]:+.3f}" for p in poses)
            print(
                f"  {rkey:10s} (N={res['n_tri']:5d}): E_iso={res['E_iso_kJ_mol']:11.3f} kJ/mol | "
                f"dE=[{de_str}] | "
                f"vram={res['peak_vram_gb']:.2f} GB | pre={res['t_precompute_s']:.1f}s poses={res['t_poses_total_s']:.1f}s",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  {rkey:10s}: OOM on RTX 3060 — falling back to previous reference", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    ref = ref_results[best_ref_key]
    (out_dir / "reference_results.json").write_text(
        json.dumps({"best_reference": best_ref_key, "references": ref_results}, indent=2),
        encoding="utf-8",
    )
    if len(ref_results) == 2:
        r14, r16 = ref_results["ref_14000"], ref_results["ref_16000"]
        e_diff = abs(r14["E_iso_kJ_mol"] - r16["E_iso_kJ_mol"]) / abs(r16["E_iso_kJ_mol"])
        de_diffs = [abs(r14["pose_dE"][p["name"]] - r16["pose_dE"][p["name"]]) / max(abs(r16["pose_dE"][p["name"]]), 1e-6) for p in poses]
        print(f"  Ref convergence (14k vs 16k): E_iso diff={e_diff:.3%}, median dE diff={np.median(de_diffs):.3%}", flush=True)

    # 2. Load geometric diagnostics from cache_dir
    geom_map: dict[tuple[str, int], dict[str, str]] = {}
    with (cache_dir / "mesh_quality_summary.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["tag"] == "benchmark":
                geom_map[(row["method"], int(row["target_N"]))] = row

    # 3. Evaluate all 7 methods x 5 triangle budgets
    print("\n=== Benchmarking All 7 Methods x 5 Budgets Across 6 Poses ===", flush=True)
    summary_rows: list[dict[str, Any]] = []
    pose_rows: list[dict[str, Any]] = []

    for method in CONFIG["methods"]:
        for n_target in CONFIG["target_budgets"]:
            npz_path = cache_dir / f"{method}_{n_target}.npz"
            res = evaluate_mesh(npz_path, pos_q, val_q, poses)
            err_iso = abs(res["E_iso_kJ_mol"] - ref["E_iso_kJ_mol"]) / abs(ref["E_iso_kJ_mol"])

            pose_rel_errs = []
            pose_abs_errs = []
            iters_list = []
            for p in poses:
                pname = p["name"]
                val = res["pose_dE"][pname]
                rval = ref["pose_dE"][pname]
                aerr = abs(val - rval)
                rerr = aerr / max(abs(rval), 1.0e-9)
                pose_rel_errs.append(rerr)
                pose_abs_errs.append(aerr)
                iters_list.append(res["pose_iters"][pname])
                pose_rows.append({
                    "method": method,
                    "target_N": n_target,
                    "n_tri": res["n_tri"],
                    "pose": pname,
                    "gap_A": p["actual_gap_A"],
                    "dE_kJ_mol": val,
                    "dE_ref_kJ_mol": rval,
                    "abs_err_kJ_mol": aerr,
                    "rel_err": rerr,
                    "schur_iters": res["pose_iters"][pname],
                })

            gm = geom_map.get((method, n_target), {})
            row = {
                "method": method,
                "target_N": n_target,
                "n_tri": res["n_tri"],
                "E_iso_kJ_mol": res["E_iso_kJ_mol"],
                "E_iso_ref_kJ_mol": ref["E_iso_kJ_mol"],
                "err_E_iso": err_iso,
                "err_dE_mean": float(np.mean(pose_rel_errs)),
                "err_dE_median": float(np.median(pose_rel_errs)),
                "err_dE_max": float(np.max(pose_rel_errs)),
                "abs_err_dE_rms_kJ_mol": float(np.sqrt(np.mean(np.square(pose_abs_errs)))),
                "mean_schur_iters": float(np.mean(iters_list)),
                "t_precompute_s": res["t_precompute_s"],
                "t_poses_total_s": res["t_poses_total_s"],
                "peak_vram_gb": res["peak_vram_gb"],
                "peak_rss_gb": res["peak_rss_gb"],
                "signed_volume_err": gm.get("signed_volume_err", ""),
                "rel_area_err": gm.get("rel_area_err", ""),
                "quality_p05": gm.get("quality_p05", ""),
                "min_angle_deg_p05": gm.get("min_angle_deg_p05", ""),
                "n_charges_outside": gm.get("n_charges_outside", ""),
                "min_charge_clearance_A": gm.get("min_charge_clearance_A", ""),
            }
            summary_rows.append(row)
            print(
                f"  {method:22s} N={res['n_tri']:5d} | err_Eiso={err_iso:7.2%} | "
                f"err_dE(med/max)={row['err_dE_median']:6.2%}/{row['err_dE_max']:6.2%} | "
                f"it={row['mean_schur_iters']:4.1f} | out_q={str(row['n_charges_outside']):>3s} | "
                f"{res['t_precompute_s']+res['t_poses_total_s']:5.1f}s",
                flush=True,
            )

    write_csv(out_dir / "benchmark_summary.csv", summary_rows)
    write_csv(out_dir / "benchmark_poses.csv", pose_rows)
    print(f"\nDONE! Saved results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
