"""Compare exact continuum BEM (winning ses_qem_flip_vol 14k mesh) vs naive point-charge Yukawa
(no dielectric boundary, Duello-style) on BSA-BSA (4F5S) across distances, orientations, and salt.

Quantifies the true physical importance of the low-dielectric protein cavity (desolvation +
dielectric focusing + image charges) from close contact (2 A) to far range (30 A).
"""
from __future__ import annotations

import csv
import gc
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from run_protein_triangulation_benchmark import find_exact_gap_translation, rot_xyz, write_csv
from src.bem_cache import BEMRigidPoseSweep

CONFIG: dict[str, Any] = {
    "experiment_name": "bem_vs_naive_yukawa_bsa",
    "mesh_cache_dir": "INPUT/protein_meshes_4F5S",
    "mesh_file": "ref_unbiased_qem_14000.npz",
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappas_A_inverse": [0.125, 0.05],  # ~150 mM (Debye 8 A) and ~25 mM (Debye 20 A)
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "dtype": "float32",
    "gaps_A": [2.0, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0, 22.0, 30.0],
    "orientations": [
        {"name": "orient1_repulsive",  "dir": [0.0, 1.0, 0.0], "angles_deg": [35.0, 0.0, 90.0],  "label": "Odbojna krpa (os y, rot. 90 deg)"},
        {"name": "orient2_attractive", "dir": [0.0, 0.0, 1.0], "angles_deg": [0.0, 160.0, 45.0], "label": "Privlacna krpa (os z, rot. 160 deg)"},
        {"name": "orient3_mixed",      "dir": [1.0, 0.0, 0.0], "angles_deg": [0.0, 0.0, 0.0],    "label": "Mesana krpa (os x, 0 deg)"},
    ],
}


def naive_yukawa_cuda(
    posA_t: torch.Tensor,
    qA_t: torch.Tensor,
    posB_t: torch.Tensor,
    qB_t: torch.Tensor,
    kappa: float,
    prefac: float,
) -> float:
    """Exact pairwise point-charge Yukawa energy in homogeneous solvent eps_out (no dielectric)."""
    total = 0.0
    n = posA_t.shape[0]
    chunk = 512
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        d = torch.cdist(posA_t[s0:s1], posB_t)
        qq = qA_t[s0:s1, None] * qB_t[None, :]
        total += float(torch.sum(qq * torch.exp(-kappa * d) / d).item())
    return prefac * total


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

    mesh = np.load(cache_dir / CONFIG["mesh_file"])
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    faces = np.asarray(mesh["faces"], dtype=np.int64)
    tris = verts[faces]

    gpu_props = torch.cuda.get_device_properties(0)
    (out_dir / "parameters.json").write_text(
        json.dumps({"config": CONFIG, "hostname": platform.node(), "gpu": gpu_props.name, "timestamp": stamp}, indent=2),
        encoding="utf-8",
    )

    # Precompute exact non-overlapping translations for every (orientation, gap)
    pose_list: list[dict[str, Any]] = []
    for ori in CONFIG["orientations"]:
        R = rot_xyz(*ori["angles_deg"])
        vb_rot = verts @ R.T
        u = np.asarray(ori["dir"], dtype=np.float64)
        u /= np.linalg.norm(u)
        # Find contact translation s_contact (gap = 0) once, then shift by gap?
        # Even better: exact cKDTree gap per target_gap!
        for gap in CONFIG["gaps_A"]:
            t, actual_gap = find_exact_gap_translation(verts, vb_rot, u, float(gap))
            pose_list.append({
                "orient": ori["name"],
                "orient_label": ori["label"],
                "target_gap_A": float(gap),
                "actual_gap_A": float(actual_gap),
                "center_dist_A": float(np.linalg.norm(t)),
                "rotation": R,
                "translation": t,
            })

    posA_t = torch.as_tensor(pos_q, device="cuda", dtype=torch.float64)
    qA_t = torch.as_tensor(val_q, device="cuda", dtype=torch.float64)
    prefac_out = float(CONFIG["coulomb_prefactor_kJ_mol_A_e2"]) / float(CONFIG["epsilon_out"])
    rows: list[dict[str, Any]] = []

    for kap in CONFIG["kappas_A_inverse"]:
        print(f"\n=== Salt regime: kappa = {kap:.3f} A^-1 (Debye length = {1.0/kap:.1f} A) ===", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        sweep = BEMRigidPoseSweep(
            tris, pos_q, val_q,
            identical_bodies=True,
            epsilon_in=float(CONFIG["epsilon_in"]),
            epsilon_out=float(CONFIG["epsilon_out"]),
            kappa_A_inverse=float(kap),
            coulomb_prefactor_kJ_mol_A_e2=float(CONFIG["coulomb_prefactor_kJ_mol_A_e2"]),
            device="cuda",
            dtype=str(CONFIG["dtype"]),
            intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
            cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
        )
        print(f"  Precomputed 14k homodimer LU in {sweep.precompute_time_s:.1f}s (E_iso={sweep.E_iso_A:.2f} kJ/mol)", flush=True)
        for p in pose_list:
            R = p["rotation"]
            t = p["translation"]
            res = sweep.evaluate_pose(R, t)
            e_bem = float(res.binding_reaction_energy_kJ_mol)

            posB = pos_q @ R.T + t
            posB_t = torch.as_tensor(posB, device="cuda", dtype=torch.float64)
            e_yuk = naive_yukawa_cuda(posA_t, qA_t, posB_t, qA_t, float(kap), prefac_out)
            # Also compute simple monopole-only Yukawa (Q^2 / eps_out * exp(-k r_cm) / r_cm) for intuition!
            Q_net = float(np.sum(val_q))
            r_cm = float(p["center_dist_A"])
            e_mono = prefac_out * (Q_net * Q_net) * math.exp(-kap * r_cm) / r_cm

            diff = e_bem - e_yuk
            ratio = e_bem / e_yuk if abs(e_yuk) > 1.0e-8 else float("nan")
            rows.append({
                "kappa_A_inv": float(kap),
                "debye_len_A": 1.0 / float(kap),
                "orient": p["orient"],
                "gap_A": p["actual_gap_A"],
                "center_dist_A": r_cm,
                "E_bem_kJ_mol": e_bem,
                "E_yukawa_kJ_mol": e_yuk,
                "E_monopole_kJ_mol": e_mono,
                "E_dielec_diff_kJ_mol": diff,
                "ratio_bem_over_yukawa": ratio,
                "schur_iters": int(res.schur_iterations),
            })
            print(
                f"  {p['orient']:18s} g={p['actual_gap_A']:4.1f} A | BEM={e_bem:+9.4f} | Yuk={e_yuk:+9.4f} | "
                f"Dielec={diff:+9.4f} | BEM/Yuk={ratio:+6.2f}x",
                flush=True,
            )
        del sweep
        gc.collect()
        torch.cuda.empty_cache()

    write_csv(out_dir / "bem_vs_yukawa.csv", rows)
    print(f"\nDONE! Saved {len(rows)} rows to {out_dir / 'bem_vs_yukawa.csv'}", flush=True)


if __name__ == "__main__":
    main()
