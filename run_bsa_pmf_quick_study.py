"""Quick End-to-End BSA (4F5S) Residue-Charge BEM vs Fitted 1-Sphere & 5-Sphere PMF Study.

Pipeline (runs in ~10-15 min on GAREY RTX 3060):
  1. Generate 10 center-to-center distances x 60 collision-free BSA-BSA poses (30 train + 30 val = 600 poses).
  2. Evaluate exact BEM energies on 4500-triangle winning SES mesh (9000 dimer triangles) with 183 residue
     charges using BEMPoseSweep (Mode 1 Schur cache, fp32 GMRES on RTX 3060).
  3. Fit n = 10 effective charges (preserving net Q = -15.0 e) on the 300 training poses for:
       - Model 1: 1 dielectric sphere (protruding_volume_fit K=1, p=6), 10 interior charges
       - Model 2: 5 dielectric spheres (protruding_volume_fit K=5, p=4), 10 interior charges
       - Model 3: 5 dielectric spheres (protruding_volume_fit K=5, p=4), 10 charges allowing charges
                  into the physical gaps/crevices between & around the 5 spheres (via exterior "coprnija")
  4. Compare PMF curves W(r) = -kT ln <exp(-dE/kT)> and out-of-sample validation RMSE on the SAME plot!
"""
from __future__ import annotations

import csv
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_cache import BEMRigidPoseSweep
from src.multisphere_pose_fit import MultiSpherePoseCache, fit_multisphere_charges
from src.single_sphere_pair import random_rotation_matrices

LINE_THICKNESS = 1.25  # LINETHICKNESS
DOT_SIZE = 4.2  # DOT SIZE

CONFIG: dict[str, Any] = {
    "experiment_name": "bsa_residue_bem_vs_fitted_spheres_pmf",
    "random_seed": 20261221,
    "mesh_npz": "INPUT/protein_meshes_4F5S/ses_qem_flip_vol_4500.npz",
    "residues_npz": "INPUT/protein_meshes_4F5S/bsa_4f5s_residues.npz",
    "atoms_npz": "INPUT/protein_meshes_4F5S/bsa_4f5s_atoms.npz",
    "sphere_k1_npz": "INPUT/protein_spheres_4F5S/protruding_volume_fit_K01.npz",
    "sphere_k5_npz": "INPUT/protein_spheres_4F5S/protruding_volume_fit_K05.npz",
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "temperature_K": 298.15,
    "bem_dtype": "float32",
    "distances_A": [58.0, 62.0, 66.0, 70.0, 75.0, 80.0, 86.0, 94.0, 104.0, 115.0],
    "train_orientations_per_distance": 30,
    "val_orientations_per_distance": 30,
    "min_mesh_gap_A": 2.2,
    "min_sphere_gap_A": 0.45,
    "n_effective_charges": 10,
    "p_k1": 6,
    "p_k5": 4,
    "adam_steps": 240,
    "lbfgs_steps": 50,
    "weight_floor": 0.05,
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sample_collision_free_poses(
    verts: np.ndarray,
    c1: np.ndarray,
    r1: np.ndarray,
    c5: np.ndarray,
    r5: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Sample collision-free rigid poses (R_rel, t_rel) at each COM distance r."""
    rng = np.random.default_rng(int(cfg["random_seed"]))
    n_tr = int(cfg["train_orientations_per_distance"])
    n_va = int(cfg["val_orientations_per_distance"])
    need = n_tr + n_va
    min_g = float(cfg["min_mesh_gap_A"])
    min_s = float(cfg["min_sphere_gap_A"])

    # Subsample mesh vertices slightly for ultra-fast collision screening (~1500 pts), then verify exact
    v_sub = verts[::2]
    tree_A = cKDTree(v_sub)

    distances_out: list[float] = []
    R_rel_out: list[np.ndarray] = []
    t_rel_out: list[np.ndarray] = []
    is_train_out: list[bool] = []
    gaps_out: list[float] = []
    free_frac_by_d: dict[float, float] = {}

    for dist in cfg["distances_A"]:
        d_val = float(dist)
        accepted = 0
        tried = 0
        while accepted < need:
            batch = 256
            Ra_b = random_rotation_matrices(batch, rng)
            Rb_b = random_rotation_matrices(batch, rng)
            for b in range(batch):
                if accepted >= need:
                    break
                tried += 1
                # Relative transform keeping protein A fixed at identity!
                R_rel = Ra_b[b].T @ Rb_b[b]
                t_rel = Ra_b[b].T @ np.array([d_val, 0.0, 0.0], dtype=np.float64)

                # Quick sphere clearance check first (microseconds!)
                cB5 = c5 @ R_rel.T + t_rel[None, :]
                g5 = float(np.min(np.linalg.norm(c5[:, None, :] - cB5[None, :, :], axis=2) - r5[:, None] - r5[None, :]))
                if g5 < min_s:
                    continue
                cB1 = c1 @ R_rel.T + t_rel[None, :]
                g1 = float(np.linalg.norm(c1[0] - cB1[0]) - 2.0 * r1[0])
                if g1 < min_s:
                    continue

                # Mesh clearance check
                vB = v_sub @ R_rel.T + t_rel[None, :]
                g_mesh = float(tree_A.query(vB)[0].min())
                if g_mesh < min_g:
                    continue

                distances_out.append(d_val)
                R_rel_out.append(R_rel)
                t_rel_out.append(t_rel)
                is_train_out.append(accepted < n_tr)
                gaps_out.append(g_mesh)
                accepted += 1
        free_frac_by_d[d_val] = accepted / max(tried, 1)
        print(f"  r={d_val:5.1f} A: sampled {accepted} free poses (p_free={free_frac_by_d[d_val]:.3f}, med_gap={np.median(gaps_out[-need:]):.1f} A)", flush=True)

    return {
        "distances_A": np.asarray(distances_out, dtype=np.float64),
        "R_rel": np.asarray(R_rel_out, dtype=np.float64),
        "t_rel": np.asarray(t_rel_out, dtype=np.float64),
        "is_train": np.asarray(is_train_out, dtype=bool),
        "gaps_A": np.asarray(gaps_out, dtype=np.float64),
        "free_frac_by_d": free_frac_by_d,
    }


def kmeans_charge_reduction(
    pos: np.ndarray,
    q: np.ndarray,
    n_clusters: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """|q|-weighted K-means clustering of residue charges into n_clusters initial effective charges."""
    rng = np.random.default_rng(int(seed))
    w = np.abs(q)
    idx0 = int(rng.choice(len(q), p=w / np.sum(w)))
    centers = [pos[idx0].copy()]
    d2 = np.sum((pos - centers[0]) ** 2, axis=1)
    for _ in range(1, n_clusters):
        probs = (d2 * w) / max(float(np.sum(d2 * w)), 1e-30)
        centers.append(pos[int(rng.choice(len(q), p=probs))].copy())
        d2 = np.minimum(d2, np.sum((pos - centers[-1]) ** 2, axis=1))
    C = np.asarray(centers, dtype=np.float64)
    for _ in range(25):
        lab = np.argmin(np.sum((pos[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)
        for k in range(n_clusters):
            m = lab == k
            if np.any(m):
                C[k] = np.sum(pos[m] * w[m, None], axis=0) / max(float(np.sum(w[m])), 1e-12)
    lab = np.argmin(np.sum((pos[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)
    q_c = np.array([float(np.sum(q[lab == k])) for k in range(n_clusters)], dtype=np.float64)
    return C, q_c


def push_outside_spheres(pts: np.ndarray, centers: np.ndarray, radii: np.ndarray, buf: float = 0.70) -> np.ndarray:
    out = np.asarray(pts, dtype=np.float64).copy()
    for _ in range(10):
        diff = out[:, None, :] - centers[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        viol = (radii[None, :] + buf) - d
        if float(np.max(viol)) <= 0.0:
            break
        for i in range(out.shape[0]):
            kb = int(np.argmax(viol[i]))
            if viol[i, kb] > 0.0:
                v = diff[i, kb]
                vn = max(float(np.linalg.norm(v)), 1e-9)
                out[i] = centers[kb] + (v / vn) * (radii[kb] + buf + 0.05)
    return out


def compute_pmf_by_distance(
    distances: np.ndarray,
    energies: np.ndarray,
    unique_d: list[float],
    temperature_K: float,
) -> tuple[np.ndarray, np.ndarray]:
    kT = 8.31446261815324e-3 * float(temperature_K)
    pmf = np.empty(len(unique_d), dtype=np.float64)
    mean_e = np.empty(len(unique_d), dtype=np.float64)
    for idx, d in enumerate(unique_d):
        m = np.isclose(distances, d, atol=1e-9)
        e = energies[m]
        emin = float(np.min(e))
        pmf[idx] = -kT * math.log(float(np.mean(np.exp(-(e - emin) / kT)))) + emin
        mean_e[idx] = float(np.mean(e))
    return pmf, mean_e


def naive_yukawa_energies(
    res_pos: np.ndarray,
    res_q: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
    *,
    eps_out: float,
    kappa: float,
    kC: float,
) -> np.ndarray:
    prefac = kC / eps_out
    pA = torch.as_tensor(res_pos, device="cuda", dtype=torch.float64)
    qA = torch.as_tensor(res_q, device="cuda", dtype=torch.float64)
    R_t = torch.as_tensor(R_rel, device="cuda", dtype=torch.float64)
    t_t = torch.as_tensor(t_rel, device="cuda", dtype=torch.float64)
    out = np.empty(R_rel.shape[0], dtype=np.float64)
    with torch.no_grad():
        for s in range(R_rel.shape[0]):
            pB = pA @ R_t[s].T + t_t[s][None, :]
            d = torch.cdist(pA, pB)
            out[s] = prefac * float(torch.sum((qA[:, None] * qA[None, :]) * torch.exp(-kappa * d) / d).item())
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required on GAREY")

    t_start = time.perf_counter()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    mesh = np.load(PROJECT_ROOT / CONFIG["mesh_npz"])
    verts = mesh["vertices"].astype(np.float64)
    faces = mesh["faces"].astype(np.int64)
    triangles = verts[faces]
    res = np.load(PROJECT_ROOT / CONFIG["residues_npz"])
    res_pos = res["positions_A"].astype(np.float64)
    res_q = res["charges_e"].astype(np.float64)
    Q_tot = float(np.sum(res_q))
    atoms = np.load(PROJECT_ROOT / CONFIG["atoms_npz"])
    atom_anchors = atoms["positions_A"].astype(np.float64)[::6]  # ~1500 anchors covering BSA body

    s1 = np.load(PROJECT_ROOT / CONFIG["sphere_k1_npz"])
    c1, r1 = s1["centers_A"].astype(np.float64), s1["radii_A"].astype(np.float64)
    s5 = np.load(PROJECT_ROOT / CONFIG["sphere_k5_npz"])
    c5, r5 = s5["centers_A"].astype(np.float64), s5["radii_A"].astype(np.float64)

    (out_dir / "parameters.json").write_text(
        json.dumps(
            {
                "config": CONFIG,
                "n_triangles_monomer": int(faces.shape[0]),
                "n_residue_charges": int(res_q.size),
                "net_charge_e": Q_tot,
                "k1_radii": r1.tolist(),
                "k5_radii": r5.tolist(),
                "hostname": platform.node(),
                "gpu": torch.cuda.get_device_name(0),
                "timestamp": stamp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. Sample 600 collision-free dimer poses
    print("=== Step 1: Sampling collision-free BSA-BSA poses ===", flush=True)
    pose_data = sample_collision_free_poses(verts, c1, r1, c5, r5, CONFIG)
    S = int(pose_data["distances_A"].size)
    is_train = pose_data["is_train"]
    train_idx_np = np.flatnonzero(is_train)
    val_idx_np = np.flatnonzero(~is_train)

    # 2. Evaluate exact BEM energies via Mode 1 Schur cache on RTX 3060 GPU!
    print(f"\n=== Step 2: Running BEMPoseSweep (N={faces.shape[0]} tri/monomer, 183 residue charges, {S} poses) ===", flush=True)
    t_bem0 = time.perf_counter()
    bem_cache = BEMRigidPoseSweep(
        triangles,
        res_pos,
        res_q,
        identical_bodies=True,
        epsilon_in=CONFIG["epsilon_in"],
        epsilon_out=CONFIG["epsilon_out"],
        kappa_A_inverse=CONFIG["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
        device="cuda",
        dtype=CONFIG["bem_dtype"],
    )
    print(f"  Monomer LU precompute: {bem_cache.precompute_time_s:.2f} s, E_iso_A={bem_cache.E_iso_A:.2f} kJ/mol", flush=True)

    E_bem = np.empty(S, dtype=np.float64)
    for s in range(S):
        res_b = bem_cache.evaluate_pose(rotation_B=pose_data["R_rel"][s], translation_B=pose_data["t_rel"][s])
        E_bem[s] = float(res_b.binding_reaction_energy_kJ_mol)
        if (s + 1) % 60 == 0 or s + 1 == S:
            el = time.perf_counter() - t_bem0
            print(f"  BEM progress: {s + 1:3d}/{S} ({el:.1f} s, {el / (s + 1):.3f} s/pose)", flush=True)
    t_bem_tot = time.perf_counter() - t_bem0
    # Release BEM GPU memory before multi-sphere optimization
    del bem_cache
    torch.cuda.empty_cache()

    E_yuk = naive_yukawa_energies(
        res_pos, res_q, pose_data["R_rel"], pose_data["t_rel"],
        eps_out=CONFIG["epsilon_out"], kappa=CONFIG["kappa_A_inverse"], kC=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
    )

    np.savez_compressed(
        out_dir / "bem_dataset.npz",
        distances_A=pose_data["distances_A"],
        R_rel=pose_data["R_rel"],
        t_rel=pose_data["t_rel"],
        is_train=is_train,
        gaps_A=pose_data["gaps_A"],
        E_bem_kJ_mol=E_bem,
        E_naive_yukawa_kJ_mol=E_yuk,
    )

    # 3. Precompute exact MultiSpherePoseCache for K=1 and K=5
    print("\n=== Step 3: Precomputing exact spectral pose caches (K=1 & K=5) ===", flush=True)
    cache1 = MultiSpherePoseCache(
        c1, r1, pose_data["R_rel"], pose_data["t_rel"],
        epsilon_in=CONFIG["epsilon_in"], epsilon_out=CONFIG["epsilon_out"],
        kappa_A_inverse=CONFIG["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
        maximum_order=CONFIG["p_k1"], device="cuda", dtype="float64",
    )
    cache5 = MultiSpherePoseCache(
        c5, r5, pose_data["R_rel"], pose_data["t_rel"],
        epsilon_in=CONFIG["epsilon_in"], epsilon_out=CONFIG["epsilon_out"],
        kappa_A_inverse=CONFIG["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
        maximum_order=CONFIG["p_k5"], device="cuda", dtype="float64",
    )
    print(f"  Cache K=1 (p={CONFIG['p_k1']}): {cache1.precompute_seconds:.2f} s | Cache K=5 (p={CONFIG['p_k5']}): {cache5.precompute_seconds:.2f} s", flush=True)

    train_idx_t = torch.as_tensor(train_idx_np, device="cuda", dtype=torch.int64)
    target_tr_t = torch.as_tensor(E_bem[train_idx_np], device="cuda", dtype=torch.float64)
    n_q = int(CONFIG["n_effective_charges"])

    # 4. Fit all 3 models (n = 10 effective charges, Q_tot = -15.0 e)
    print("\n=== Step 4: Fitting n=10 effective charges for 1-sphere, 5-sphere (interior), and 5-sphere (+ gaps) ===", flush=True)
    fitted: dict[str, dict[str, Any]] = {}

    # --- Model 1: 1 sphere, 10 interior charges (best of 3 initializations) ---
    best1 = None
    for sd in (101, 102, 103):
        p0, q0 = kmeans_charge_reduction(res_pos, res_q, n_q, seed=sd)
        # Project inside 0.90 R1
        disp = p0 - c1[0]
        dn = np.linalg.norm(disp, axis=1)
        over = dn > 0.90 * r1[0]
        p0[over] = c1[0] + disp[over] / dn[over, None] * (0.90 * r1[0])
        res1 = fit_multisphere_charges(
            cache1, train_idx_t, target_tr_t,
            p0, np.zeros(n_q, dtype=np.int64), np.empty((0, 3)), q0,
            fixed_total_charge_e=Q_tot,
            temperature_K=CONFIG["temperature_K"], weight_floor=CONFIG["weight_floor"],
            adam_steps=CONFIG["adam_steps"], lbfgs_steps=CONFIG["lbfgs_steps"],
        )
        print(f"  [1_sphere_10q] seed={sd}: train_wRMSE={res1.train_weighted_rmse_kJ_mol:.4f}, rel={res1.train_relative_rmse:.4f} ({res1.runtime_seconds:.1f}s)", flush=True)
        if best1 is None or res1.train_weighted_rmse_kJ_mol < best1.train_weighted_rmse_kJ_mol:
            best1 = res1
    assert best1 is not None
    with torch.no_grad():
        E_k1 = cache1.energies(
            torch.as_tensor(best1.pos_in_A, device="cuda", dtype=torch.float64),
            torch.as_tensor(best1.q_in_e, device="cuda", dtype=torch.float64),
            torch.as_tensor(best1.lab_in, device="cuda", dtype=torch.int64),
        ).cpu().numpy()
    fitted["1_sphere_10q"] = {"res": best1, "E_all": E_k1}

    # --- Model 2: 5 spheres, 10 interior charges (try [2,2,2,2,2] and volume-proportional [3,1,1,3,2]) ---
    best5_in = None
    for split_name, counts in (("even_22222", [2, 2, 2, 2, 2]), ("vol_31132", [3, 1, 1, 3, 2])):
        for sd in (201, 202):
            rng_i = np.random.default_rng(sd)
            lab_list, p_list, q_list = [], [], []
            # Assign each residue to its nearest sphere to seed sphere-local charges
            near_k = np.argmin(np.linalg.norm(res_pos[:, None, :] - c5[None, :, :], axis=2) - r5[None, :], axis=1)
            for k in range(5):
                cnt = counts[k]
                mk = near_k == k
                if np.sum(mk) >= cnt:
                    pk, qk = kmeans_charge_reduction(res_pos[mk], res_q[mk], cnt, seed=sd + k * 13)
                else:
                    dirs = rng_i.normal(size=(cnt, 3))
                    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
                    pk = c5[k] + dirs * (0.55 * r5[k])
                    qk = np.full(cnt, Q_tot / n_q)
                disp = pk - c5[k]
                dn = np.linalg.norm(disp, axis=1)
                over = dn > 0.88 * r5[k]
                pk[over] = c5[k] + disp[over] / dn[over, None] * (0.88 * r5[k])
                p_list.append(pk); q_list.append(qk); lab_list.extend([k] * cnt)
            p0 = np.vstack(p_list)
            q0 = np.concatenate(q_list)
            q0 += (Q_tot - np.sum(q0)) / n_q
            lab0 = np.asarray(lab_list, dtype=np.int64)
            r_fit = fit_multisphere_charges(
                cache5, train_idx_t, target_tr_t,
                p0, lab0, np.empty((0, 3)), q0,
                fixed_total_charge_e=Q_tot,
                temperature_K=CONFIG["temperature_K"], weight_floor=CONFIG["weight_floor"],
                adam_steps=CONFIG["adam_steps"], lbfgs_steps=CONFIG["lbfgs_steps"],
            )
            print(f"  [5_spheres_interior_10q] {split_name} sd={sd}: train_wRMSE={r_fit.train_weighted_rmse_kJ_mol:.4f}, rel={r_fit.train_relative_rmse:.4f} ({r_fit.runtime_seconds:.1f}s)", flush=True)
            if best5_in is None or r_fit.train_weighted_rmse_kJ_mol < best5_in.train_weighted_rmse_kJ_mol:
                best5_in = r_fit
    assert best5_in is not None
    with torch.no_grad():
        E_k5_in = cache5.energies(
            torch.as_tensor(best5_in.pos_in_A, device="cuda", dtype=torch.float64),
            torch.as_tensor(best5_in.q_in_e, device="cuda", dtype=torch.float64),
            torch.as_tensor(best5_in.lab_in, device="cuda", dtype=torch.int64),
        ).cpu().numpy()
    fitted["5_spheres_interior_10q"] = {"res": best5_in, "E_all": E_k5_in}

    # --- Model 3: 5 spheres + charges allowed in the gaps/crevices between spheres! ---
    # Partition residues into those inside vs outside the 5 spheres to seed realistic splits:
    d_res_sph = np.linalg.norm(res_pos[:, None, :] - c5[None, :, :], axis=2) - r5[None, :]
    in_mask_res = np.min(d_res_sph, axis=1) < -0.25
    best5_gap = None
    best5_gap_split = ""
    for n_in_s, n_gap_s in ((5, 5), (3, 7), (2, 8)):
        for sd in (301, 302):
            # Interior seeds: pick spheres by largest radii (or 1 per sphere for n_in=5)
            if n_in_s == 5:
                lab0 = np.arange(5, dtype=np.int64)
            else:
                top_k = np.argsort(-r5)[:n_in_s]
                lab0 = np.asarray(top_k, dtype=np.int64)
            p_in0 = np.empty((n_in_s, 3), dtype=np.float64)
            q_in0 = np.empty(n_in_s, dtype=np.float64)
            near_k = np.argmin(d_res_sph, axis=1)
            for idx_i, k in enumerate(lab0):
                mk = in_mask_res & (near_k == k)
                if np.any(mk):
                    w_m = np.abs(res_q[mk])
                    p_in0[idx_i] = np.sum(res_pos[mk] * w_m[:, None], axis=0) / max(float(np.sum(w_m)), 1e-12)
                    q_in0[idx_i] = float(np.sum(res_q[mk]))
                else:
                    p_in0[idx_i] = c5[k].copy()
                    q_in0[idx_i] = Q_tot / n_q
                disp = p_in0[idx_i] - c5[k]
                dn = float(np.linalg.norm(disp))
                if dn > 0.85 * r5[k]:
                    p_in0[idx_i] = c5[k] + (disp / dn) * (0.85 * r5[k])

            # Gap seeds: K-means of residues lying OUTSIDE the 5 spheres (in the actual crevices/gaps of BSA!)
            p_ext0, q_ext0 = kmeans_charge_reduction(res_pos[~in_mask_res], res_q[~in_mask_res], n_gap_s, seed=sd)
            p_ext0 = push_outside_spheres(p_ext0, c5, r5, buf=0.75)
            q_all0 = np.concatenate((q_in0, q_ext0))
            q_all0 += (Q_tot - np.sum(q_all0)) / n_q

            r_fit = fit_multisphere_charges(
                cache5, train_idx_t, target_tr_t,
                p_in0, lab0, p_ext0, q_all0,
                fixed_total_charge_e=Q_tot,
                protein_anchor_points_A=atom_anchors,
                max_gap_anchor_dist_A=1.8,
                temperature_K=CONFIG["temperature_K"], weight_floor=CONFIG["weight_floor"],
                adam_steps=CONFIG["adam_steps"], lbfgs_steps=CONFIG["lbfgs_steps"],
                ext_sphere_buffer_A=0.60,
            )
            print(f"  [5_spheres_with_gaps_10q] split=({n_in_s}in+{n_gap_s}gap) sd={sd}: train_wRMSE={r_fit.train_weighted_rmse_kJ_mol:.4f}, rel={r_fit.train_relative_rmse:.4f} ({r_fit.runtime_seconds:.1f}s)", flush=True)
            if best5_gap is None or r_fit.train_weighted_rmse_kJ_mol < best5_gap.train_weighted_rmse_kJ_mol:
                best5_gap = r_fit
                best5_gap_split = f"{n_in_s}in+{n_gap_s}gap"
    assert best5_gap is not None
    with torch.no_grad():
        E_k5_gap = cache5.energies(
            torch.as_tensor(best5_gap.pos_in_A, device="cuda", dtype=torch.float64),
            torch.as_tensor(best5_gap.q_in_e, device="cuda", dtype=torch.float64),
            torch.as_tensor(best5_gap.lab_in, device="cuda", dtype=torch.int64),
            pos_ext_local=torch.as_tensor(best5_gap.pos_ext_A, device="cuda", dtype=torch.float64),
            q_ext=torch.as_tensor(best5_gap.q_ext_e, device="cuda", dtype=torch.float64),
        ).cpu().numpy()
    fitted["5_spheres_with_gaps_10q"] = {"res": best5_gap, "E_all": E_k5_gap, "split": best5_gap_split}

    # 5. Compute Validation Metrics & PMF Curves!
    unique_d = [float(d) for d in CONFIG["distances_A"]]
    kT = 8.31446261815324e-3 * float(CONFIG["temperature_K"])
    all_preds = {
        "BEM_4500_ref": E_bem,
        "1_sphere_10q": E_k1,
        "5_spheres_interior_10q": E_k5_in,
        "5_spheres_with_gaps_10q": E_k5_gap,
        "naive_yukawa_183res": E_yuk,
    }

    metrics_rows: list[dict[str, Any]] = []
    pmf_all_map: dict[str, np.ndarray] = {}
    pmf_val_map: dict[str, np.ndarray] = {}
    mean_val_map: dict[str, np.ndarray] = {}

    for mname, E_pred in all_preds.items():
        err_tr = E_pred[train_idx_np] - E_bem[train_idx_np]
        err_va = E_pred[val_idx_np] - E_bem[val_idx_np]
        pmf_all, _ = compute_pmf_by_distance(pose_data["distances_A"], E_pred, unique_d, CONFIG["temperature_K"])
        pmf_val, mean_val = compute_pmf_by_distance(pose_data["distances_A"][val_idx_np], E_pred[val_idx_np], unique_d, CONFIG["temperature_K"])
        pmf_all_map[mname] = pmf_all
        pmf_val_map[mname] = pmf_val
        mean_val_map[mname] = mean_val

        pmf_val_rmse = float(np.sqrt(np.mean((pmf_val - pmf_val_map["BEM_4500_ref"]) ** 2)))
        pmf_all_rmse = float(np.sqrt(np.mean((pmf_all - pmf_all_map["BEM_4500_ref"]) ** 2)))
        metrics_rows.append(
            {
                "model": mname,
                "train_rmse_kJ_mol": float(np.sqrt(np.mean(err_tr ** 2))),
                "val_rmse_kJ_mol": float(np.sqrt(np.mean(err_va ** 2))),
                "val_mae_kJ_mol": float(np.mean(np.abs(err_va))),
                "pmf_val_rmse_kJ_mol": pmf_val_rmse,
                "pmf_all600_rmse_kJ_mol": pmf_all_rmse,
                "extra": best5_gap_split if mname == "5_spheres_with_gaps_10q" else "",
            }
        )
    write_csv(out_dir / "model_metrics.csv", metrics_rows)

    pmf_rows: list[dict[str, Any]] = []
    for i, d in enumerate(unique_d):
        row: dict[str, Any] = {
            "distance_A": d,
            "free_fraction": pose_data["free_frac_by_d"][d],
            "steric_pmf_kJ_mol": -kT * math.log(max(pose_data["free_frac_by_d"][d], 1e-12)),
        }
        for mname in all_preds:
            row[f"pmf_val_{mname}"] = float(pmf_val_map[mname][i])
            row[f"pmf_all_{mname}"] = float(pmf_all_map[mname][i])
            row[f"mean_val_{mname}"] = float(mean_val_map[mname][i])
        pmf_rows.append(row)
    write_csv(out_dir / "pmf_curves.csv", pmf_rows)

    # Save fitted charge coordinates
    charges_payload = {}
    for mname in ("1_sphere_10q", "5_spheres_interior_10q", "5_spheres_with_gaps_10q"):
        r_obj = fitted[mname]["res"]
        charges_payload[mname] = {
            "pos_in_A": r_obj.pos_in_A.tolist(),
            "q_in_e": r_obj.q_in_e.tolist(),
            "lab_in": r_obj.lab_in.tolist(),
            "pos_ext_A": r_obj.pos_ext_A.tolist(),
            "q_ext_e": r_obj.q_ext_e.tolist(),
        }
    (out_dir / "fitted_charges.json").write_text(json.dumps(charges_payload, indent=2), encoding="utf-8")

    # 6. Plot PMF comparison (ALL curves on the SAME plot + validation scatter!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=220)
    styles = [
        ("BEM_4500_ref", r"Točni BEM ($4500$ trik., $183$ AK nabojev)", "#111827", "-", "o", 1.5),
        ("1_sphere_10q", r"$1$ krogla ($10$ fitanih nabojev)", "#DC2626", "--", "s", 1.1),
        ("5_spheres_interior_10q", r"$5$ krogel — samo notr. ($10$ nabojev)", "#D97706", "-.", "^", 1.15),
        ("5_spheres_with_gaps_10q", rf"$5$ krogel + reže ({best5_gap_split}, $10$ nabojev)", "#0E7490", "-", "D", 1.25),
        ("naive_yukawa_183res", r"Naivni Yukawa ($183$ AK, brez diel.)", "#9CA3AF", ":", "x", 0.95),
    ]
    for key, label, col, ls, mk, lw_mul in styles:
        ax1.plot(
            unique_d, pmf_all_map[key],
            linestyle=ls, color=col, linewidth=LINE_THICKNESS * lw_mul,
            marker=mk, markersize=DOT_SIZE, label=label,
        )
        ax2.plot(
            unique_d, pmf_val_map[key],
            linestyle=ls, color=col, linewidth=LINE_THICKNESS * lw_mul,
            marker=mk, markersize=DOT_SIZE, label=label,
        )

    ax1.axhline(0.0, color="#6B7280", linewidth=0.6)
    ax1.set_xlabel(r"Razdalja med središčema BSA $r$ $[\mathrm{\AA}]$")
    ax1.set_ylabel(r"Elektrostatski PMF $W_{\mathrm{el}}(r)$ $[\mathrm{kJ/mol}]$")
    ax1.set_title(r"(a) PMF na vseh $600$ pozah ($60$ orientacij / razdaljo)")
    ax1.grid(True, alpha=0.25, linewidth=0.6)
    ax1.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.92)

    ax2.axhline(0.0, color="#6B7280", linewidth=0.6)
    ax2.set_xlabel(r"Razdalja med središčema BSA $r$ $[\mathrm{\AA}]$")
    ax2.set_ylabel(r"Elektrostatski PMF $W_{\mathrm{el}}(r)$ $[\mathrm{kJ/mol}]$")
    ax2.set_title(r"(b) PMF samo na nevidenih validacijskih pozah ($30$ / razdaljo)")
    ax2.grid(True, alpha=0.25, linewidth=0.6)
    ax2.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    png_path = out_dir / "fig_bsa_pmf_bem_vs_fitted_spheres.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)

    summary = {
        "status": "completed",
        "total_runtime_seconds": time.perf_counter() - t_start,
        "bem_runtime_seconds": t_bem_tot,
        "n_poses_total": S,
        "best_5sph_gap_split": best5_gap_split,
        "metrics": metrics_rows,
        "output_directory": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
