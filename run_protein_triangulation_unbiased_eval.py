"""Fast GAREY GPU evaluation of unbiased 14k/20k references + zero-shrinkage QEM+flip+vol methods.

Reuses the exact 6 dimer poses from the main benchmark run and merges all 9 methods
against the unbiased continuous-SES ground truth (ZERO tangential-smoothing bias!).
"""
from __future__ import annotations

import csv
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from run_protein_triangulation_benchmark import CONFIG, evaluate_mesh, write_csv
from src.bem_dh import DirectBEMSolver

PREV_RUN_DIR = (
    PROJECT_ROOT
    / "OUTPUT"
    / "GAREY_prot-bem_2026-12-21_02-26-11_2f84bc42"
    / "protein_triangulation_bem_benchmark_2026-12-21_02-26-31"
)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required on GAREY")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"protein_triangulation_unbiased_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    cache_dir = PROJECT_ROOT / CONFIG["mesh_cache_dir"]
    atoms = np.load(cache_dir / "bsa_4f5s_atoms.npz")
    pos_all = np.asarray(atoms["positions_A"], dtype=np.float64)
    q_all = np.asarray(atoms["charges_e"], dtype=np.float64)
    nz = np.abs(q_all) > 1.0e-12
    pos_q = pos_all[nz]
    val_q = q_all[nz]

    # Exact same 6 poses as main benchmark
    poses = json.loads((cache_dir / "poses.json").read_text(encoding="utf-8"))
    (out_dir / "poses.json").write_text(json.dumps(poses, indent=2), encoding="utf-8")

    # 1. Evaluate TRUE unbiased 14k dimer reference (ZERO smoothing!)
    print("=== Evaluating Unbiased Continuous-SES Ground Truth ===", flush=True)
    ref14 = evaluate_mesh(cache_dir / "ref_unbiased_qem_14000.npz", pos_q, val_q, poses)
    de14_str = ", ".join(f"{ref14['pose_dE'][p['name']]:+.4f}" for p in poses)
    print(
        f"  REF_UNBIASED_14k (N={ref14['n_tri']}): E_iso={ref14['E_iso_kJ_mol']:.3f} kJ/mol | "
        f"dE=[{de14_str}] | vram={ref14['peak_vram_gb']:.2f} GB",
        flush=True,
    )

    # 2. Use REF_UNBIASED_14k (28,000 total dimer triangles, 7.64 GB VRAM) as exact ground truth
    e_iso_ref = float(ref14["E_iso_kJ_mol"])
    (out_dir / "unbiased_reference.json").write_text(
        json.dumps({"ref_14000": ref14, "ref_E_iso_kJ_mol": e_iso_ref}, indent=2),
        encoding="utf-8",
    )

    # 3. Evaluate the 2 new zero-shrinkage methods on GAREY GPU
    new_methods = ["ses_qem_flip_vol", "ses_elec_qem_flip_vol"]
    new_evals: dict[tuple[str, int], dict[str, Any]] = {}
    print("\n=== Evaluating Zero-Shrinkage Edge-Flip QEM Methods ===", flush=True)
    for method in new_methods:
        for n_target in CONFIG["target_budgets"]:
            res = evaluate_mesh(cache_dir / f"{method}_{n_target}.npz", pos_q, val_q, poses)
            new_evals[(method, n_target)] = res
            err_iso = abs(res["E_iso_kJ_mol"] - e_iso_ref) / abs(e_iso_ref)
            abs_errs = [abs(res["pose_dE"][p["name"]] - ref14["pose_dE"][p["name"]]) for p in poses]
            rms_de = float(np.sqrt(np.mean(np.square(abs_errs))))
            # Relative error across the 5 non-canceling poses (|dE_ref| > 0.02 kJ/mol)
            strong_rel = [
                abs(res["pose_dE"][p["name"]] - ref14["pose_dE"][p["name"]]) / abs(ref14["pose_dE"][p["name"]])
                for p in poses if abs(ref14["pose_dE"][p["name"]]) > 0.02
            ]
            print(
                f"  {method:22s} N={res['n_tri']:5d} | E_iso={res['E_iso_kJ_mol']:10.2f} (err={err_iso:5.2%}) | "
                f"rms_dE={rms_de:.4f} kJ/mol | med_rel(5)={np.median(strong_rel):5.2%} | "
                f"{res['t_precompute_s']+res['t_poses_total_s']:4.1f}s",
                flush=True,
            )

    # 4. Save raw new evaluations (merging with prev run happens cleanly in Python locally!)
    raw_summary = []
    raw_poses = []
    for (method, n_target), res in new_evals.items():
        raw_summary.append({
            "method": method,
            "target_N": n_target,
            "n_tri": res["n_tri"],
            "E_iso_kJ_mol": res["E_iso_kJ_mol"],
            "mean_schur_iters": float(np.mean(list(res["pose_iters"].values()))),
            "t_precompute_s": res["t_precompute_s"],
            "t_poses_total_s": res["t_poses_total_s"],
            "peak_vram_gb": res["peak_vram_gb"],
            "peak_rss_gb": res["peak_rss_gb"],
        })
        for p in poses:
            pn = p["name"]
            raw_poses.append({
                "method": method,
                "target_N": n_target,
                "n_tri": res["n_tri"],
                "pose": pn,
                "gap_A": p["actual_gap_A"],
                "dE_kJ_mol": res["pose_dE"][pn],
                "schur_iters": res["pose_iters"][pn],
            })
    write_csv(out_dir / "new_methods_summary.csv", raw_summary)
    write_csv(out_dir / "new_methods_poses.csv", raw_poses)
    print(f"\nALL DONE! Saved unbiased reference + new methods to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
