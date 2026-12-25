"""Continuous Production BEM Pose Tabulation for BSA (4F5S) Homodimer.

Pipeline:
  Phase 0 (Steric Feasibility Scan, ~10 s with Numba):
    - Sweeps COM-to-COM distances d from 30 A to 104 A (plus 0.5 A fine refinement near onset)
      using exact PQR atom-atom VdW overlap AND exact 3D BEM triangle-mesh intersection.
    - Records p_valid(d), p_mesh_only(d), p_atoms_only(d), p_both(d) into
      `steric_feasibility_scan.csv`.
    - Determines the exact minimum feasible distance d_min_any and the sampling lower bound
      d_min_sample (smallest d with p_valid(d) >= min_valid_prob_for_sampling) so sampling
      never enters an infinite loop.

  Phase 1 (Continuous Streaming BEM Sampling):
    - Precomputes the exact all-atom BEM monomer operator ONCE (ses_qem_flip_vol_8000.npz,
      8000 triangles/monomer, all 9221 PQR atoms / 4328 non-zero charges, RTX 3060 GPU fp32).
    - Repeatedly draws a random COM distance d ~ Uniform(d_min_sample, d_max_A), then draws
      random mutual orientations (u in S^2, unit quaternion q in SO(3)):
        * If overlap occurs (`mesh_only`, `atoms_only`, or `both`):
            Immediately logs the pose and exact clash type to `bem_poses_dataset.csv` with
            empty energy (NO BEM run!), keeps the SAME distance d, and re-draws ONLY the
            mutual orientation until a valid (`none`) pose is found (capped by safety limit).
        * If collision-free (`none`):
            Evaluates exact all-atom BEM binding energy + fast all-atom Yukawa energy on GPU,
            immediately writes & flushes the row to `bem_poses_dataset.csv`, and advances to
            the next random distance d!
    - Continuously updates `progress_summary.json` and gracefully handles SIGTERM/SIGINT so
      stopping after 10+ hours preserves 100% of completed data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_cache import BEMRigidPoseSweep
from src.protein_collision import (
    HAS_NUMBA,
    ProteinHomodimerCollisionChecker,
    quaternion_to_rotation_matrix,
    random_unit_quaternions,
    random_unit_vectors,
)

# =============================================================================
# CENTRALIZED EXPERIMENT PARAMETERS (100% REPRODUCIBLE)
# =============================================================================
CONFIG: dict[str, Any] = {
    "experiment_name": "bsa_4f5s_bem_tabulation",
    "random_seed": 20261223,
    "pqr_source_file": "INPUT/4F5S_A_fix_pH7.19.pqr",
    "mesh_npz": "INPUT/protein_meshes_4F5S/ses_qem_flip_vol_8000.npz",
    "atoms_npz": "INPUT/protein_meshes_4F5S/bsa_4f5s_atoms.npz",
    "physical": {
        "epsilon_in": 4.0,
        "epsilon_out": 78.54,
        "kappa_A_inverse": 0.125,
        "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    },
    "bem": {
        "device": "cuda",
        "dtype": "float32",
        "identical_bodies": True,
        "intra_near_factor": 4.0,
        "intra_med_factor": 25.0,
        "intra_med_order": 4,
        "intra_near_outer_order": 6,
        "cross_near_factor": 3.0,
        "cross_near_gap_factor": 0.5,
        "cross_med_factor": 20.0,
        "cross_med_order": 2,
        "cross_near_outer_order": 5,
    },
    "steric_scan": {
        "d_start_A": 30.0,
        "d_stop_A": 104.0,
        "d_step_A": 2.0,
        "samples_per_d": 8000,
        "fine_step_A": 0.5,
        "fine_samples_per_d": 16000,
        "min_valid_prob_for_sampling": 0.001,
    },
    "sampling": {
        "d_max_A": 125.0,
        "max_valid_poses": 1000000,
        "max_attempts_per_distance": 50000,
        "compute_min_atom_gap_below_A": 106.0,
        "progress_every_valid": 25,
        "max_runtime_seconds": 0.0,  # 0 = run indefinitely until stopped or max_valid_poses reached
    },
}

CSV_FIELDS = [
    "attempt_id",
    "valid_id",
    "distance_A",
    "ux",
    "uy",
    "uz",
    "qw",
    "qx",
    "qy",
    "qz",
    "clash_status",
    "energy_bem_kJ_mol",
    "energy_yukawa_kJ_mol",
    "min_atom_gap_A",
    "schur_iters",
    "bem_time_s",
]

_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[SIGNAL {signum}] Stop requested — finishing current pose and flushing cleanly...", flush=True)


class FastGPUAllAtomYukawa:
    """Sub-millisecond exact all-atom Yukawa energy evaluator on CUDA for instant comparison."""

    def __init__(
        self,
        atom_pos_A: np.ndarray,
        atom_q_e: np.ndarray,
        *,
        eps_out: float,
        kappa: float,
        kC: float,
    ) -> None:
        mask = np.abs(atom_q_e) > 1.0e-12
        self.pos_t = torch.as_tensor(atom_pos_A[mask], device="cuda", dtype=torch.float32)
        self.q_t = torch.as_tensor(atom_q_e[mask], device="cuda", dtype=torch.float32)
        self.qq_t = self.q_t[:, None] * self.q_t[None, :]
        self.prefac = float(kC / eps_out)
        self.kappa = float(kappa)

    @torch.no_grad()
    def evaluate(self, R_rel: np.ndarray, t_rel: np.ndarray) -> float:
        R_t = torch.as_tensor(R_rel, device="cuda", dtype=torch.float32)
        t_t = torch.as_tensor(t_rel, device="cuda", dtype=torch.float32)
        pB = self.pos_t @ R_t.T + t_t[None, :]
        d = torch.cdist(self.pos_t, pB)
        e = torch.sum(self.qq_t * torch.exp(-self.kappa * d) / torch.clamp(d, min=1.0e-4))
        return self.prefac * float(e.item())


def run_phase0_steric_scan(
    checker: ProteinHomodimerCollisionChecker,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    out_dir: Path,
) -> dict[str, Any]:
    """Scan COM distances to find exact steric onset d_min_any and safe sampling bound d_min_sample."""
    sc = cfg["steric_scan"]
    t0 = time.perf_counter()
    print("=== Phase 0: Steric Feasibility Scan (exact PQR atoms + 8000-tri BEM mesh) ===", flush=True)
    print(
        f"  HAS_NUMBA={HAS_NUMBA} | R_max_atoms={checker.R_max_atoms:.3f} A | "
        f"R_max_mesh={checker.R_max_mesh:.3f} A | 2*R_max={2.0 * checker.R_max_overall:.3f} A",
        flush=True,
    )

    def eval_distance(d_val: float, n_samp: int) -> dict[str, Any]:
        us = random_unit_vectors(n_samp, rng)
        qs = random_unit_quaternions(n_samp, rng)
        c_none = c_mesh = c_atoms = c_both = 0
        for i in range(n_samp):
            R = quaternion_to_rotation_matrix(qs[i])
            t = d_val * us[i]
            res = checker.check_pose(R, t, compute_min_atom_gap=False)
            if res.status == "none":
                c_none += 1
            elif res.status == "mesh_only":
                c_mesh += 1
            elif res.status == "atoms_only":
                c_atoms += 1
            else:
                c_both += 1
        return {
            "distance_A": float(d_val),
            "n_samples": int(n_samp),
            "n_valid": int(c_none),
            "n_mesh_only": int(c_mesh),
            "n_atoms_only": int(c_atoms),
            "n_both": int(c_both),
            "p_valid": float(c_none / n_samp),
            "p_mesh_only": float(c_mesh / n_samp),
            "p_atoms_only": float(c_atoms / n_samp),
            "p_both": float(c_both / n_samp),
        }

    # Coarse scan
    d_grid = np.arange(float(sc["d_start_A"]), float(sc["d_stop_A"]) + 1e-9, float(sc["d_step_A"]))
    rows_by_d: dict[float, dict[str, Any]] = {}
    first_valid_d: float | None = None
    for d_val in d_grid:
        row = eval_distance(float(d_val), int(sc["samples_per_d"]))
        rows_by_d[round(float(d_val), 4)] = row
        if row["n_valid"] > 0 and first_valid_d is None:
            first_valid_d = float(d_val)
        if row["n_valid"] > 0 or int(round(d_val)) % 6 == 0:
            print(
                f"  d={d_val:6.2f} A: p_valid={row['p_valid']:.5f} "
                f"(valid={row['n_valid']:5d}, mesh_only={row['n_mesh_only']:4d}, "
                f"atoms_only={row['n_atoms_only']:4d}, both={row['n_both']:5d})",
                flush=True,
            )

    # Fine 0.5 A refinement around steric onset
    if first_valid_d is not None:
        fine_lo = max(float(sc["d_start_A"]), first_valid_d - 4.0)
        fine_hi = min(float(sc["d_stop_A"]), first_valid_d + 6.0)
        fine_grid = np.arange(fine_lo, fine_hi + 1e-9, float(sc["fine_step_A"]))
        print(f"  Refining onset in [{fine_lo:.1f}, {fine_hi:.1f}] A (step {sc['fine_step_A']} A, {sc['fine_samples_per_d']} samples/d)...", flush=True)
        for d_val in fine_grid:
            row = eval_distance(float(d_val), int(sc["fine_samples_per_d"]))
            rows_by_d[round(float(d_val), 4)] = row
            print(
                f"  [fine] d={d_val:6.2f} A: p_valid={row['p_valid']:.5f} "
                f"(valid={row['n_valid']:5d}, mesh_only={row['n_mesh_only']:4d}, "
                f"atoms_only={row['n_atoms_only']:4d}, both={row['n_both']:5d})",
                flush=True,
            )

    sorted_rows = [rows_by_d[k] for k in sorted(rows_by_d.keys())]
    with (out_dir / "steric_feasibility_scan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sorted_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted_rows)

    p_thresh = float(sc["min_valid_prob_for_sampling"])
    valid_ds = [r["distance_A"] for r in sorted_rows if r["n_valid"] > 0]
    sample_ds = [r["distance_A"] for r in sorted_rows if r["p_valid"] >= p_thresh]
    if not sample_ds:
        raise RuntimeError("No distance met min_valid_prob_for_sampling in Phase 0 scan!")

    d_min_any = float(min(valid_ds))
    d_min_sample = float(min(sample_ds))
    dt = time.perf_counter() - t0
    print(
        f"=== Phase 0 done in {dt:.1f} s: d_min_any={d_min_any:.2f} A, "
        f"d_min_sample (p>={p_thresh:.4f})={d_min_sample:.2f} A ===",
        flush=True,
    )
    return {
        "scan_seconds": dt,
        "d_min_any_A": d_min_any,
        "d_min_sample_A": d_min_sample,
        "R_max_atoms_A": checker.R_max_atoms,
        "R_max_mesh_A": checker.R_max_mesh,
        "two_R_max_overall_A": 2.0 * checker.R_max_overall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous BSA 4F5S all-atom BEM pose tabulation.")
    parser.add_argument("--max-valid", type=int, default=None, help="Override CONFIG['sampling']['max_valid_poses']")
    parser.add_argument("--max-seconds", type=float, default=None, help="Override CONFIG['sampling']['max_runtime_seconds']")
    parser.add_argument("--scan-samples", type=int, default=None, help="Override Phase 0 coarse samples_per_d")
    parser.add_argument("--fine-samples", type=int, default=None, help="Override Phase 0 fine samples_per_d")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--d-min-sample", type=float, default=None, help="Skip Phase 0 scan and use this d_min_sample_A directly")
    args = parser.parse_args()

    cfg = json.loads(json.dumps(CONFIG))
    if args.max_valid is not None:
        cfg["sampling"]["max_valid_poses"] = int(args.max_valid)
    if args.max_seconds is not None:
        cfg["sampling"]["max_runtime_seconds"] = float(args.max_seconds)
    if args.scan_samples is not None:
        cfg["steric_scan"]["samples_per_d"] = int(args.scan_samples)
    if args.fine_samples is not None:
        cfg["steric_scan"]["fine_samples_per_d"] = int(args.fine_samples)
    if args.seed is not None:
        cfg["random_seed"] = int(args.seed)

    if cfg["bem"]["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for production BSA BEM tabulation!")

    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    t_global0 = time.perf_counter()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{cfg['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Load BSA mesh and all-atom PQR data
    mesh_data = np.load(PROJECT_ROOT / cfg["mesh_npz"])
    verts = mesh_data["vertices"].astype(np.float64)
    faces = mesh_data["faces"].astype(np.int64)
    triangles = verts[faces]

    atoms_data = np.load(PROJECT_ROOT / cfg["atoms_npz"])
    atom_pos = atoms_data["positions_A"].astype(np.float64)
    atom_q = atoms_data["charges_e"].astype(np.float64)
    atom_r = atoms_data["radii_A"].astype(np.float64)
    nonzero_mask = np.abs(atom_q) > 1.0e-12
    charged_pos = atom_pos[nonzero_mask]
    charged_q = atom_q[nonzero_mask]

    rng = np.random.default_rng(int(cfg["random_seed"]))

    # Build exact collision checker (all 9,221 atoms + 8,000-triangle BEM mesh)
    checker = ProteinHomodimerCollisionChecker(atom_pos, atom_r, verts, faces)

    # Phase 0: exact steric onset scan (or reuse known d_min_sample for continuation runs)
    if args.d_min_sample is not None:
        d_min_sample = float(args.d_min_sample)
        steric_meta = {
            "scan_seconds": 0.0,
            "d_min_any_A": 44.5,
            "d_min_sample_A": d_min_sample,
            "R_max_atoms_A": checker.R_max_atoms,
            "R_max_mesh_A": checker.R_max_mesh,
            "two_R_max_overall_A": 2.0 * checker.R_max_overall,
            "note": "Phase 0 skipped via --d-min-sample (continuation of job_2026-12-23_04-09-59_68dfd477)",
        }
        print(f"=== Skipping Phase 0 via --d-min-sample={d_min_sample:.2f} A (continuation run) ===", flush=True)
    else:
        steric_meta = run_phase0_steric_scan(checker, cfg, rng, out_dir)
        d_min_sample = float(steric_meta["d_min_sample_A"])
    d_max_sample = float(cfg["sampling"]["d_max_A"])

    # Phase 1: Initialize exact all-atom BEMRigidPoseSweep on GPU
    print(
        f"\n=== Phase 1: Precomputing Monomer BEM LU (N={faces.shape[0]} tri, "
        f"{charged_q.size} non-zero atomic charges, Q_tot={float(atom_q.sum()):.4f} e, "
        f"{cfg['bem']['dtype']} on {torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )
    phys = cfg["physical"]
    bem_cfg = cfg["bem"]
    bem_cache = BEMRigidPoseSweep(
        triangles,
        charged_pos,
        charged_q,
        identical_bodies=bool(bem_cfg["identical_bodies"]),
        epsilon_in=float(phys["epsilon_in"]),
        epsilon_out=float(phys["epsilon_out"]),
        kappa_A_inverse=float(phys["kappa_A_inverse"]),
        coulomb_prefactor_kJ_mol_A_e2=float(phys["coulomb_prefactor_kJ_mol_A_e2"]),
        device=str(bem_cfg["device"]),
        dtype=str(bem_cfg["dtype"]),
        intra_near_factor=float(bem_cfg["intra_near_factor"]),
        intra_med_factor=float(bem_cfg["intra_med_factor"]),
        intra_med_order=int(bem_cfg["intra_med_order"]),
        intra_near_outer_order=int(bem_cfg["intra_near_outer_order"]),
        cross_near_factor=float(bem_cfg["cross_near_factor"]),
        cross_near_gap_factor=float(bem_cfg["cross_near_gap_factor"]),
        cross_med_factor=float(bem_cfg["cross_med_factor"]),
        cross_med_order=int(bem_cfg["cross_med_order"]),
        cross_near_outer_order=int(bem_cfg["cross_near_outer_order"]),
    )
    yukawa_eval = FastGPUAllAtomYukawa(
        atom_pos,
        atom_q,
        eps_out=float(phys["epsilon_out"]),
        kappa=float(phys["kappa_A_inverse"]),
        kC=float(phys["coulomb_prefactor_kJ_mol_A_e2"]),
    )
    print(
        f"  Monomer BEM ready in {bem_cache.precompute_time_s:.2f} s | "
        f"E_iso_A={bem_cache.E_iso_A:.2f} kJ/mol",
        flush=True,
    )

    # Save complete reproducibility metadata BEFORE entering the long loop
    params_payload = {
        "config": cfg,
        "steric_scan_summary": steric_meta,
        "protein_summary": {
            "n_triangles_monomer": int(faces.shape[0]),
            "n_vertices_monomer": int(verts.shape[0]),
            "n_atoms_total": int(atom_q.size),
            "n_nonzero_charges": int(charged_q.size),
            "net_charge_e": float(np.sum(atom_q)),
            "E_iso_monomer_kJ_mol": float(bem_cache.E_iso_A),
            "bem_precompute_time_s": float(bem_cache.precompute_time_s),
        },
        "sampling_distance_bounds_A": [d_min_sample, d_max_sample],
        "orientation_convention": (
            "Protein A fixed at origin with identity rotation; Protein B transformed by "
            "x_B = x_A @ R(qw,qx,qy,qz).T + distance_A * [ux, uy, uz], with qw >= 0."
        ),
        "environment": {
            "hostname": platform.node(),
            "python": sys.version,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "has_numba": bool(HAS_NUMBA),
            "timestamp": stamp,
        },
    }
    (out_dir / "parameters.json").write_text(json.dumps(params_payload, indent=2), encoding="utf-8")

    # Open streaming CSV dataset
    csv_path = out_dir / "bem_poses_dataset.csv"
    proc = psutil.Process(os.getpid())
    max_valid = int(cfg["sampling"]["max_valid_poses"])
    max_attempts_per_d = int(cfg["sampling"]["max_attempts_per_distance"])
    max_runtime_s = float(cfg["sampling"]["max_runtime_seconds"])
    gap_cutoff = float(cfg["sampling"]["compute_min_atom_gap_below_A"])
    prog_every = int(cfg["sampling"]["progress_every_valid"])

    attempt_id = 0
    valid_id = 0
    bem_failures = 0
    skipped_d_caps = 0
    counts = {"none": 0, "mesh_only": 0, "atoms_only": 0, "both": 0}
    bem_time_sum = 0.0
    t_loop0 = time.perf_counter()

    def write_progress(final: bool = False) -> None:
        elapsed = time.perf_counter() - t_loop0
        rate_hr = (valid_id / max(elapsed, 1e-6)) * 3600.0
        rss_gb = proc.memory_info().rss / (1024.0 ** 3)
        vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        payload = {
            "status": ("stopped_cleanly" if _STOP_REQUESTED else "completed") if final else "running",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sampling_seconds": elapsed,
            "total_runtime_seconds": time.perf_counter() - t_global0,
            "valid_poses_completed": valid_id,
            "total_attempts_logged": attempt_id,
            "clash_counts": counts,
            "bem_failures": bem_failures,
            "distance_retry_caps_hit": skipped_d_caps,
            "mean_bem_time_per_valid_pose_s": bem_time_sum / max(valid_id, 1),
            "valid_poses_per_hour": rate_hr,
            "d_min_sample_A": d_min_sample,
            "d_max_sample_A": d_max_sample,
            "rss_gb": rss_gb,
            "peak_vram_gb": vram_gb,
            "csv_size_mb": csv_path.stat().st_size / (1024.0 ** 2) if csv_path.exists() else 0.0,
            "output_directory": str(out_dir),
        }
        tmp = out_dir / "progress_summary.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(out_dir / "progress_summary.json")

    print(
        f"\n=== Phase 2: Continuous Random Sampling on d in [{d_min_sample:.2f}, {d_max_sample:.2f}] A ===\n"
        f"  Output CSV: {csv_path}\n"
        f"  Target: up to {max_valid} valid poses (runs continuously until stopped)",
        flush=True,
    )

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CSV_FIELDS)
        csv_file.flush()

        # Pre-generate random orientation chunks for ultra-low overhead
        chunk_size = 2048
        u_buf = random_unit_vectors(chunk_size, rng)
        q_buf = random_unit_quaternions(chunk_size, rng)
        buf_idx = 0

        def next_orientation() -> tuple[np.ndarray, np.ndarray]:
            nonlocal u_buf, q_buf, buf_idx
            if buf_idx >= chunk_size:
                u_buf = random_unit_vectors(chunk_size, rng)
                q_buf = random_unit_quaternions(chunk_size, rng)
                buf_idx = 0
            u_i = u_buf[buf_idx]
            q_i = q_buf[buf_idx]
            buf_idx += 1
            return u_i, q_i

        while valid_id < max_valid and not _STOP_REQUESTED:
            if max_runtime_s > 0.0 and (time.perf_counter() - t_loop0) >= max_runtime_s:
                break

            # Draw a new random COM distance d; retry ONLY orientations at this SAME d if clashing!
            d_val = float(rng.uniform(d_min_sample, d_max_sample))
            got_valid = False
            local_tries = 0

            while local_tries < max_attempts_per_d and not _STOP_REQUESTED:
                if max_runtime_s > 0.0 and (time.perf_counter() - t_loop0) >= max_runtime_s:
                    break
                local_tries += 1
                u_vec, q_vec = next_orientation()
                R_rel = quaternion_to_rotation_matrix(q_vec)
                t_rel = d_val * u_vec

                col = checker.check_pose(R_rel, t_rel, compute_min_atom_gap=False)
                if col.status != "none":
                    counts[col.status] += 1
                    writer.writerow([
                        attempt_id,
                        "",
                        f"{d_val:.6f}",
                        f"{u_vec[0]:.8f}",
                        f"{u_vec[1]:.8f}",
                        f"{u_vec[2]:.8f}",
                        f"{q_vec[0]:.8f}",
                        f"{q_vec[1]:.8f}",
                        f"{q_vec[2]:.8f}",
                        f"{q_vec[3]:.8f}",
                        col.status,
                        "",
                        "",
                        "",
                        "",
                        "",
                    ])
                    attempt_id += 1
                    continue

                # Valid non-overlapping pose -> compute optional min atom gap & exact BEM!
                if d_val < gap_cutoff:
                    col_gap = checker.check_pose(R_rel, t_rel, compute_min_atom_gap=True)
                    gap_str = f"{col_gap.min_atom_gap_A:.4f}" if math.isfinite(col_gap.min_atom_gap_A) else ""
                else:
                    gap_str = ""

                t_b0 = time.perf_counter()
                try:
                    bem_res = bem_cache.evaluate_pose(rotation_B=R_rel, translation_B=t_rel)
                    e_bem = float(bem_res.binding_reaction_energy_kJ_mol)
                    if not math.isfinite(e_bem):
                        raise RuntimeError(f"Non-finite BEM energy: {e_bem}")
                    e_yuk = yukawa_eval.evaluate(R_rel, t_rel)
                    dt_b = time.perf_counter() - t_b0
                except Exception as exc:
                    bem_failures += 1
                    print(f"  [WARN] BEM failed at d={d_val:.3f} A (attempt={attempt_id}): {exc}", flush=True)
                    writer.writerow([
                        attempt_id,
                        "",
                        f"{d_val:.6f}",
                        f"{u_vec[0]:.8f}",
                        f"{u_vec[1]:.8f}",
                        f"{u_vec[2]:.8f}",
                        f"{q_vec[0]:.8f}",
                        f"{q_vec[1]:.8f}",
                        f"{q_vec[2]:.8f}",
                        f"{q_vec[3]:.8f}",
                        "bem_failed",
                        "",
                        "",
                        gap_str,
                        "",
                        "",
                    ])
                    attempt_id += 1
                    csv_file.flush()
                    continue

                counts["none"] += 1
                bem_time_sum += dt_b
                writer.writerow([
                    attempt_id,
                    valid_id,
                    f"{d_val:.6f}",
                    f"{u_vec[0]:.8f}",
                    f"{u_vec[1]:.8f}",
                    f"{u_vec[2]:.8f}",
                    f"{q_vec[0]:.8f}",
                    f"{q_vec[1]:.8f}",
                    f"{q_vec[2]:.8f}",
                    f"{q_vec[3]:.8f}",
                    "none",
                    f"{e_bem:.8f}",
                    f"{e_yuk:.8f}",
                    gap_str,
                    int(bem_res.schur_iterations),
                    f"{dt_b:.4f}",
                ])
                attempt_id += 1
                valid_id += 1
                got_valid = True
                csv_file.flush()

                if valid_id % prog_every == 0 or valid_id <= 5:
                    write_progress(final=False)
                    el = time.perf_counter() - t_loop0
                    rate_hr = (valid_id / max(el, 1e-6)) * 3600.0
                    rss_gb = proc.memory_info().rss / (1024.0 ** 3)
                    vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    print(
                        f"  valid={valid_id:6d} | attempts={attempt_id:8d} "
                        f"(mesh={counts['mesh_only']}, atoms={counts['atoms_only']}, both={counts['both']}) | "
                        f"last d={d_val:6.2f} A, dE={e_bem:+8.4f} kJ/mol (it={bem_res.schur_iterations}) | "
                        f"rate={rate_hr:6.0f} valid/h | RAM={rss_gb:.2f} GB, VRAM={vram_gb:.2f} GB",
                        flush=True,
                    )
                break

            if not got_valid and not _STOP_REQUESTED and (max_runtime_s <= 0.0 or (time.perf_counter() - t_loop0) < max_runtime_s):
                skipped_d_caps += 1
                print(f"  [WARN] Hit max_attempts={max_attempts_per_d} at d={d_val:.3f} A; drawing new distance.", flush=True)
                csv_file.flush()

    write_progress(final=True)
    print(
        f"\n=== Finished cleanly: valid={valid_id}, attempts={attempt_id}, "
        f"counts={counts}, bem_failures={bem_failures}, elapsed={time.perf_counter() - t_global0:.1f} s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
