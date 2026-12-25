from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
except ImportError:
    torch = None

try:
    import psutil
except ImportError:
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_autotune import (
    _eval_1tri_collocation_dunavant,
    _eval_1tri_collocation_reference,
    _eval_2tri_dunavant,
    _eval_wilton_outer,
    _reference_pair_integrals,
    autotune_bem_quadrature,
    benchmark_pair_timings,
    sample_mesh_distance_bins,
)
from src.bem_cache import (
    BEMFixedGeometryChargeSweep,
    BEMFixedPositionsMagnitudeSweep,
    BEMPoseAndChargeSweep,
    BEMRigidPoseSweep,
    rigid_transform_points,
)
from src.bem_dh import DUNAVANT_RULES, DirectBEMSolver
from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver
from src.sphere_mesh import build_multisphere_mesh, geodesic_icosphere


CONFIG: dict[str, Any] = {
    "experiment_name": "bem_quad_and_cache_study",
    "random_seed": 20261220,
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_dh": 0.25,          # for Exp A (distinct Poisson=0 vs strong DH=0.25 A^-1)
    "kappa_std": 0.125,        # standard physiological salt (~150 mM) for Exp B, C, D
    "coulomb_prefactor": 1389.35457644382,
    "quad_orders": [1, 2, 3, 4, 5, 6, 7, 8],
    "quad_samples_per_bin": 25,
    "bottleneck_frequencies_cpu": [1, 2, 3, 4],       # N_tri = 120, 480, 1080, 1920 (fast on CPU)
    "bottleneck_frequencies_gpu": [1, 2, 3, 4, 5, 6], # up to 4320 on GPU
    "cache_bench_freqs_gpu": [6, 8],                  # 2 spheres: N=1440 (720+720) and N=2560 (1280+1280)
    "cache_bench_freqs_cpu": [4, 6],                  # 2 spheres: N=640 and N=1440
    "cache_n_poses": 6,
    "cache_n_charge_sets": 6,
    "cache_batch_magnitudes": 1000,
}


def has_cuda() -> bool:
    return (torch is not None) and bool(torch.cuda.is_available())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


MS_PARAMS: dict[str, Any] = {
    "random_seed": 20261218,
    "n_spheres_A": 3,
    "n_spheres_B": 3,
    "radius_range_A": [2.2, 4.2],
    "intra_gap_range_A": [1.35, 1.85],
    "inter_cluster_gap_A": 2.0,
    "charges_per_sphere": 4,
    "charge_mag_range_e": [0.4, 2.0],
    "charge_radius_frac_range": [0.20, 0.65],
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
}


def make_cluster_3(
    n_spheres: int,
    radius_range: tuple[float, float],
    gap_range: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    radii = rng.uniform(radius_range[0], radius_range[1], size=n_spheres)
    radii[0] = float(rng.uniform(radius_range[1] - 0.5, radius_range[1]))
    radii[1] = float(rng.uniform(radius_range[0], radius_range[0] + 0.4))
    centers = np.zeros((n_spheres, 3), dtype=np.float64)
    for j in range(1, n_spheres):
        for _ in range(5000):
            anchor = int(rng.integers(0, j))
            d_hat = rng.normal(size=3)
            d_hat /= max(float(np.linalg.norm(d_hat)), 1e-12)
            gap = float(rng.uniform(gap_range[0], gap_range[1]))
            cand = centers[anchor] + d_hat * (radii[anchor] + radii[j] + gap)
            dists = np.linalg.norm(centers[:j] - cand[None, :], axis=1)
            if np.all(dists >= radii[:j] + radii[j] + gap_range[0] - 1e-9):
                centers[j] = cand
                break
    centers -= np.mean(centers, axis=0, keepdims=True)
    return centers, radii


def shift_cluster_B(cA: np.ndarray, rA: np.ndarray, cB: np.ndarray, rB: np.ndarray, target_gap: float) -> float:
    dx_req = -1.0e9
    for i in range(cA.shape[0]):
        for j in range(cB.shape[0]):
            d_perp2 = (cB[j, 1] - cA[i, 1]) ** 2 + (cB[j, 2] - cA[i, 2]) ** 2
            d_t = float(rA[i] + rB[j] + target_gap)
            if d_perp2 < d_t * d_t:
                dx_pair = (cA[i, 0] - cB[j, 0]) + math.sqrt(d_t * d_t - d_perp2)
                if dx_pair > dx_req:
                    dx_req = dx_pair
    return dx_req


def build_six_sphere_scene() -> tuple[list[DielectricSphere], np.ndarray, np.ndarray, np.ndarray]:
    """Exact same 6-sphere 2-cluster scene from bem_vs_veckrogelni_model.pdf."""
    rng = np.random.default_rng(MS_PARAMS["random_seed"])
    nA, nB = int(MS_PARAMS["n_spheres_A"]), int(MS_PARAMS["n_spheres_B"])
    N = nA + nB
    cA, rA = make_cluster_3(nA, tuple(MS_PARAMS["radius_range_A"]), tuple(MS_PARAMS["intra_gap_range_A"]), rng)
    cB0, rB = make_cluster_3(nB, tuple(MS_PARAMS["radius_range_A"]), tuple(MS_PARAMS["intra_gap_range_A"]), rng)
    dx = shift_cluster_B(cA, rA, cB0, rB, float(MS_PARAMS["inter_cluster_gap_A"]))
    cB = cB0 + np.array([dx, 0.0, 0.0])
    c_all = np.vstack([cA, cB])
    r_all = np.concatenate([rA, rB])
    eps_in = float(MS_PARAMS["epsilon_in"])
    spheres = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), eps_in) for j in range(N)]

    pos_list, q_list, lab_list = [], [], []
    fmin, fmax = MS_PARAMS["charge_radius_frac_range"]
    qmin, qmax = MS_PARAMS["charge_mag_range_e"]
    for j in range(N):
        for _ in range(int(MS_PARAMS["charges_per_sphere"])):
            u = rng.normal(size=3)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            frac = float(rng.uniform(fmin, fmax))
            pos_list.append(c_all[j] + u * (frac * float(r_all[j])))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            q_list.append(sign * float(rng.uniform(qmin, qmax)))
            lab_list.append(j)
    return spheres, np.asarray(pos_list, dtype=np.float64), np.asarray(q_list, dtype=np.float64), np.asarray(lab_list, dtype=np.int64)


def run_experiment_a(out_dir: Path) -> None:
    print("\n=== Experiment A: Quadrature error vs order p (1-tri vs 2-tri, Poisson vs DH) ===", flush=True)
    distance_bins = [
        ("r~0.7h (sosed)", 0.35, 0.95),
        ("r~1.5h", 1.25, 1.85),
        ("r~3h", 2.7, 3.3),
        ("r~6h", 5.5, 6.5),
        ("r~12h", 11.0, 13.0),
        ("r~24h", 22.0, 26.0),
    ]
    geom, bins = sample_mesh_distance_bins(
        radius=10.0, subdivisions=8, distance_bins_r_over_h=distance_bins,
        samples_per_bin=int(CONFIG["quad_samples_per_bin"]), seed=int(CONFIG["random_seed"]),
    )
    rows: list[dict[str, Any]] = []
    for kernel_name, kap in (("poisson", 0.0), ("dh", float(CONFIG["kappa_dh"]))):
        for bin_label, _, _ in distance_bins:
            ii, jj = bins[bin_label]
            S2_ref, K2_ref = _reference_pair_integrals(geom, ii, jj, kap, duffy_n=16)
            S1_ref, K1_ref = _eval_1tri_collocation_reference(geom, ii, jj, kap)
            S2_norm = max(float(np.mean(np.abs(S2_ref))), 1.0e-15)
            K2_norm = max(float(np.mean(np.abs(K2_ref))), 1.0e-15)
            S1_norm = max(float(np.mean(np.abs(S1_ref))), 1.0e-15)
            K1_norm = max(float(np.mean(np.abs(K1_ref))), 1.0e-15)

            for p in CONFIG["quad_orders"]:
                n1 = int(DUNAVANT_RULES[p][0].size)
                S2, K2 = _eval_2tri_dunavant(geom, ii, jj, p, kap)
                S1, K1 = _eval_1tri_collocation_dunavant(geom, ii, jj, p, kap)
                err_2tri_S = float(np.mean(np.abs(S2 - S2_ref))) / S2_norm
                err_2tri_K = float(np.mean(np.abs(K2 - K2_ref))) / K2_norm
                err_1tri_S = float(np.mean(np.abs(S1 - S1_ref))) / S1_norm
                err_1tri_K = float(np.mean(np.abs(K1 - K1_ref))) / K1_norm
                rows.append({
                    "kernel": kernel_name,
                    "kappa": kap,
                    "dist_bin": bin_label,
                    "order_p": p,
                    "n_pts_1tri": n1,
                    "n_pts_2tri": n1 * n1,
                    "err_2tri_S": err_2tri_S,
                    "err_2tri_K": err_2tri_K,
                    "err_2tri_max": max(err_2tri_S, err_2tri_K),
                    "err_1tri_S": err_1tri_S,
                    "err_1tri_K": err_1tri_K,
                    "err_1tri_max": max(err_1tri_S, err_1tri_K),
                })
            # Also evaluate Wilton + outer p=2,5,6 at this bin!
            for pw in (2, 5, 6):
                Sw, Kw = _eval_wilton_outer(geom, ii, jj, pw, kap)
                err_wS = float(np.mean(np.abs(Sw - S2_ref))) / S2_norm
                err_wK = float(np.mean(np.abs(Kw - K2_ref))) / K2_norm
                rows.append({
                    "kernel": kernel_name,
                    "kappa": kap,
                    "dist_bin": bin_label,
                    "order_p": -pw,  # negative codes Wilton + outer order pw
                    "n_pts_1tri": int(DUNAVANT_RULES[pw][0].size),
                    "n_pts_2tri": int(DUNAVANT_RULES[pw][0].size),
                    "err_2tri_S": err_wS,
                    "err_2tri_K": err_wK,
                    "err_2tri_max": max(err_wS, err_wK),
                    "err_1tri_S": 0.0,
                    "err_1tri_K": 0.0,
                    "err_1tri_max": 0.0,
                })
    write_csv(out_dir / "quadrature_convergence.csv", rows)
    print(f"  Saved {len(rows)} rows to quadrature_convergence.csv", flush=True)


def run_experiment_b(out_dir: Path) -> None:
    print("\n=== Experiment B: Analytical Wilton vs quadrature timings (Poisson & DH) ===", flush=True)
    rows: list[dict[str, Any]] = []
    targets = [("cpu", "float64"), ("cpu", "float32")]
    if has_cuda():
        targets += [("cuda", "float64"), ("cuda", "float32")]
    for kernel_name, kap in (("poisson", 0.0), ("dh", float(CONFIG["kappa_std"]))):
        for dev, dt in targets:
            tim = benchmark_pair_timings(device=dev, dtype=dt, kappa=kap, n_pairs=30_000, seed=7)
            for method, us_per_pair in tim.items():
                rows.append({
                    "kernel": kernel_name,
                    "kappa": kap,
                    "device": dev,
                    "dtype": dt,
                    "method": method,
                    "us_per_pair": us_per_pair,
                    "ratio_vs_1pt": us_per_pair / max(tim["1pt"], 1.0e-12),
                })
            print(f"  {kernel_name:7s} {dev:4s} {dt:7s}: 1pt={tim['1pt']:.4f} us, dun3x3={tim['dun_p2']:.4f} us, dun7x7={tim['dun_p5']:.4f} us, wilton7={tim['wilton_p5']:.4f} us", flush=True)
    write_csv(out_dir / "pair_timings.csv", rows)


def run_experiment_c(out_dir: Path) -> None:
    print("\n=== Experiment C: Quadrature bottleneck audit & N_tri guidance curve ===", flush=True)
    spheres, pos, q, lab = build_six_sphere_scene()
    eps_in = float(MS_PARAMS["epsilon_in"])
    eps_out = float(MS_PARAMS["epsilon_out"])
    kappa = float(MS_PARAMS["kappa_A_inverse"])
    coul = float(MS_PARAMS["coulomb_prefactor_kJ_mol_A_e2"])
    dev = "cuda" if has_cuda() else "cpu"

    # Exact MultiSphere reference (p=14 on CPU, p=16 on GPU — both <1e-9 accurate!)
    p_ref = 16 if dev == "cuda" else 14
    ms = MultiSphereDHSolver(
        spheres,
        maximum_order=p_ref,
        epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul,
        device=dev, dtype="float64", solver="gmres", gmres_rtol=1.0e-12,
    )
    maskA_sph = np.array([True, True, True, False, False, False], dtype=bool)
    e_reac_ref = float(ms.solve_charges(pos, q, lab).reaction_energy_kJ_mol)
    e_bind_ref = float(ms.solve_two_cluster_binding(pos, q, lab, maskA_sph).binding_energy_kJ_mol)
    print(f"  MultiSphere p={p_ref} ref ({dev}): E_reac={e_reac_ref:.6f}, DeltaE={e_bind_ref:.6f} kJ/mol", flush=True)

    profiles: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    freqs = CONFIG["bottleneck_frequencies_gpu"] if dev == "cuda" else CONFIG["bottleneck_frequencies_cpu"]

    for mode in ("none", "volume"):
        for k in freqs:
            mesh = build_multisphere_mesh(spheres, frequency=k, radius_correction=mode)
            ntri = int(mesh.triangles.shape[0])
            sol_mode = "lu" if ntri <= 1200 else "gmres"

            # 1. Ultra-high reference quadrature (12-pt outer + Wilton for r<4h, 6x6 med for r<25h -> <1e-6 quad err)
            b_ultra = DirectBEMSolver(
                mesh.triangles, mesh.component_labels,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype="float64", solver=sol_mode,
                near_factor=4.0, med_factor=25.0, med_order=4, near_outer_order=6, use_adjacency_guard=True,
            )
            e_reac_u = b_ultra.solve_charges(pos, q, lab).reaction_energy_kJ_mol
            e_bind_u = b_ultra.solve_two_cluster_binding(pos, q, lab, [0, 1, 2]).binding_energy_kJ_mol
            t_ultra = b_ultra.assembly_time_s
            del b_ultra
            if dev == "cuda" and torch is not None:
                torch.cuda.empty_cache()

            # 2. Standard 3-tier quadrature (our default in bem_vs_veckrogelni_model.pdf: near=3, med=20, 3x3, 7pt+W)
            b_std = DirectBEMSolver(
                mesh.triangles, mesh.component_labels,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype="float64", solver=sol_mode,
                near_factor=3.0, med_factor=20.0, med_order=2, near_outer_order=5, use_adjacency_guard=True,
            )
            e_reac_s = b_std.solve_charges(pos, q, lab).reaction_energy_kJ_mol
            e_bind_s = b_std.solve_two_cluster_binding(pos, q, lab, [0, 1, 2]).binding_energy_kJ_mol
            t_std = b_std.assembly_time_s
            del b_std
            if dev == "cuda" and torch is not None:
                torch.cuda.empty_cache()

            # 3. Fast aggressive 3-tier (near=2.0, med=10.0, 3x3, 3pt+W)
            b_fast = DirectBEMSolver(
                mesh.triangles, mesh.component_labels,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype="float64", solver=sol_mode,
                near_factor=2.0, med_factor=10.0, med_order=2, near_outer_order=2, use_adjacency_guard=True,
            )
            e_reac_f = b_fast.solve_charges(pos, q, lab).reaction_energy_kJ_mol
            e_bind_f = b_fast.solve_two_cluster_binding(pos, q, lab, [0, 1, 2]).binding_energy_kJ_mol
            t_fast = b_fast.assembly_time_s
            del b_fast
            if dev == "cuda" and torch is not None:
                torch.cuda.empty_cache()

            # 4. Hardware auto-tuned profile for 10% of mesh error budget at this N_tri
            if str(ntri) not in profiles:
                prof = autotune_bem_quadrature(
                    n_triangles=ntri, budget_fraction=0.10, device=dev, dtype="float64", kappa_A_inverse=kappa,
                )
                profiles[str(ntri)] = prof
            else:
                prof = profiles[str(ntri)]

            b_auto = DirectBEMSolver(
                mesh.triangles, mesh.component_labels,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype="float64", solver=sol_mode,
                quadrature_profile=prof,
            )
            e_reac_a = b_auto.solve_charges(pos, q, lab).reaction_energy_kJ_mol
            e_bind_a = b_auto.solve_two_cluster_binding(pos, q, lab, [0, 1, 2]).binding_energy_kJ_mol
            t_auto = b_auto.assembly_time_s
            del b_auto
            if dev == "cuda" and torch is not None:
                torch.cuda.empty_cache()

            mesh_err_reac = abs(e_reac_u - e_reac_ref) / abs(e_reac_ref)
            mesh_err_bind = abs(e_bind_u - e_bind_ref) / abs(e_bind_ref)
            qerr_std_reac = abs(e_reac_s - e_reac_u) / abs(e_reac_u)
            qerr_std_bind = abs(e_bind_s - e_bind_u) / abs(e_bind_u)
            qerr_fast_reac = abs(e_reac_f - e_reac_u) / abs(e_reac_u)
            qerr_fast_bind = abs(e_bind_f - e_bind_u) / abs(e_bind_u)
            qerr_auto_reac = abs(e_reac_a - e_reac_u) / abs(e_reac_u)
            qerr_auto_bind = abs(e_bind_a - e_bind_u) / abs(e_bind_u)

            rows.append({
                "mode": mode,
                "k": k,
                "N_tri": ntri,
                "mesh_err_reac": mesh_err_reac,
                "mesh_err_bind": mesh_err_bind,
                "qerr_std_reac": qerr_std_reac,
                "qerr_std_bind": qerr_std_bind,
                "qerr_fast_reac": qerr_fast_reac,
                "qerr_fast_bind": qerr_fast_bind,
                "qerr_auto_reac": qerr_auto_reac,
                "qerr_auto_bind": qerr_auto_bind,
                "t_asm_ultra_s": t_ultra,
                "t_asm_std_s": t_std,
                "t_asm_fast_s": t_fast,
                "t_asm_auto_s": t_auto,
                "auto_near_factor": prof.near_factor,
                "auto_med_factor": prof.med_factor,
                "auto_med_order": prof.med_order,
                "auto_near_outer_order": prof.near_outer_order,
                "auto_target_tol": prof.target_rel_error,
            })
            print(
                f"  mode={mode:6s} k={k} N={ntri:4d} | mesh_reac={mesh_err_reac:.2e} | "
                f"q_std={qerr_std_reac:.2e} q_fast={qerr_fast_reac:.2e} q_auto={qerr_auto_reac:.2e} | "
                f"t_auto={t_auto:.3f}s t_ultra={t_ultra:.3f}s",
                flush=True,
            )

    write_csv(out_dir / "bottleneck_and_guidance.csv", rows)
    (out_dir / "autotune_profiles.json").write_text(
        json.dumps({k: v.__dict__ for k, v in profiles.items()}, indent=2), encoding="utf-8"
    )


def run_experiment_d(out_dir: Path) -> None:
    print("\n=== Experiment D: Speedup benchmark of all 4 precomputation modes (2 bodies, CPU & GPU) ===", flush=True)
    rng = np.random.default_rng(int(CONFIG["random_seed"]) + 99)
    eps_in = float(CONFIG["epsilon_in"])
    eps_out = float(CONFIG["epsilon_out"])
    kappa = float(CONFIG["kappa_std"])
    coul = float(CONFIG["coulomb_prefactor"])
    n_poses = int(CONFIG["cache_n_poses"])
    n_chg_sets = int(CONFIG["cache_n_charge_sets"])
    n_batch_q = int(CONFIG["cache_batch_magnitudes"])

    rows: list[dict[str, Any]] = []
    bench_freqs = CONFIG["cache_bench_freqs_gpu"] if has_cuda() else CONFIG["cache_bench_freqs_cpu"]
    for freq in bench_freqs:
        # Two globular protein-like spheres of radius 10 A (720 + 720 = 1440 or 1280 + 1280 = 2560 tris)
        vA, fA, _, _, _ = geodesic_icosphere(freq, 10.0, center_A=(0.0, 0.0, 0.0), radius_correction="volume")
        vB, fB, _, _, _ = geodesic_icosphere(freq, 9.5, center_A=(0.0, 0.0, 0.0), radius_correction="volume")
        tri_A = vA[fA]
        tri_B_loc = vB[fB]
        NA, NB = tri_A.shape[0], tri_B_loc.shape[0]
        N_tot = NA + NB
        M_A = 20 if freq == 6 else 30
        M_B = 20 if freq == 6 else 30
        M_tot = M_A + M_B

        def sample_charges(M: int, R: float) -> tuple[np.ndarray, np.ndarray]:
            u = rng.normal(size=(M, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            rad = rng.uniform(0.25 * R, 0.72 * R, size=(M, 1))
            q = rng.choice([-1.0, 1.0], size=M) * rng.uniform(0.4, 1.8, size=M)
            return u * rad, q

        pos_A, q_A = sample_charges(M_A, 10.0)
        pos_B_loc, q_B = sample_charges(M_B, 9.5)

        # Generate n_poses random rotations & separations (gaps 2..10 A)
        poses: list[tuple[np.ndarray, np.ndarray]] = []
        for idx in range(n_poses):
            ang = 0.45 * (idx + 1)
            R_mat = np.array([
                [math.cos(ang), -math.sin(ang), 0.0],
                [math.sin(ang),  math.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ])
            gap = 2.5 + 1.5 * idx
            t_vec = np.array([19.5 + gap, 0.3 * idx, -0.2 * idx])
            poses.append((R_mat, t_vec))

        charge_sets = [(sample_charges(M_A, 10.0), sample_charges(M_B, 9.5)) for _ in range(n_chg_sets)]
        Q_batch = rng.normal(size=(n_batch_q, M_tot))

        # Test CPU fp64/fp32 (and GPU fp64/fp32 when CUDA is available)
        configs = [("cpu", "float64"), ("cpu", "float32")]
        if has_cuda():
            configs += [("cuda", "float64"), ("cuda", "float32")]
        for dev, dt in configs:
            if dev == "cpu" and N_tot > 1600:
                continue

            # 0. Naive full DirectBEMSolver baseline (1 pose)
            R0, t0_v = poses[0]
            tri_B0 = rigid_transform_points(tri_B_loc, R0, t0_v)
            pos_B0 = rigid_transform_points(pos_B_loc, R0, t0_v)
            tri_full0 = np.concatenate((tri_A, tri_B0), axis=0)
            lab_full0 = np.concatenate((np.zeros(NA, dtype=np.int64), np.ones(NB, dtype=np.int64)))
            pos_full0 = np.concatenate((pos_A, pos_B0), axis=0)
            q_full0 = np.concatenate((q_A, q_B))
            clab_full0 = np.concatenate((np.zeros(M_A, dtype=np.int64), np.ones(M_B, dtype=np.int64)))

            ts = time.perf_counter()
            d0 = DirectBEMSolver(
                tri_full0, lab_full0, epsilon_in=eps_in, epsilon_out=eps_out,
                kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul,
                device=dev, dtype=dt, solver="lu",
            )
            e_ref_bind = d0.solve_two_cluster_binding(pos_full0, q_full0, clab_full0, [0]).binding_energy_kJ_mol
            t_naive_eval = time.perf_counter() - ts
            del d0
            if dev == "cuda":
                torch.cuda.empty_cache()

            # Mode 1: RigidPoseSweep
            m1 = BEMRigidPoseSweep(
                tri_A, pos_A, q_A, tri_B_loc, pos_B_loc, q_B,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype=dt,
                intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
                cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
            )
            r1_0 = m1.evaluate_pose(R0, t0_v)
            err_m1 = abs(r1_0.binding_reaction_energy_kJ_mol - e_ref_bind) / max(abs(e_ref_bind), 1e-12)
            ts = time.perf_counter()
            iters_list = []
            for R_p, t_p in poses:
                rr = m1.evaluate_pose(R_p, t_p)
                iters_list.append(rr.schur_iterations)
            t_m1_eval = (time.perf_counter() - ts) / n_poses
            t_m1_pre = m1.precompute_time_s
            del m1

            # Mode 2: PoseAndChargeSweep
            m2 = BEMPoseAndChargeSweep(
                tri_A, tri_B_loc,
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype=dt,
                intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
                cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
            )
            r2_0 = m2.evaluate(pos_A, q_A, pos_B_loc, q_B, rotation_B=R0, translation_B=t0_v)
            err_m2 = abs(r2_0.binding_reaction_energy_kJ_mol - e_ref_bind) / max(abs(e_ref_bind), 1e-12)
            ts = time.perf_counter()
            for idx in range(n_poses):
                (pA_i, qA_i), (pB_i, qB_i) = charge_sets[idx]
                R_p, t_p = poses[idx]
                m2.evaluate(pA_i, qA_i, pB_i, qB_i, rotation_B=R_p, translation_B=t_p)
            t_m2_eval = (time.perf_counter() - ts) / n_poses
            t_m2_pre = m2.precompute_time_s
            del m2

            # Mode 3: FixedGeometryChargeSweep
            m3 = BEMFixedGeometryChargeSweep(
                tri_full0, lab_full0, cluster_A_components=[0],
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype=dt,
            )
            e3_0 = m3.evaluate_binding_energy(pos_full0, q_full0, clab_full0)
            err_m3 = abs(e3_0 - e_ref_bind) / max(abs(e_ref_bind), 1e-12)
            ts = time.perf_counter()
            for (pA_i, qA_i), (pB_i, qB_i) in charge_sets:
                pB_w = rigid_transform_points(pB_i, R0, t0_v)
                m3.evaluate_binding_energy(np.concatenate((pA_i, pB_w)), np.concatenate((qA_i, qB_i)), clab_full0)
            t_m3_eval = (time.perf_counter() - ts) / n_chg_sets
            t_m3_pre = m3.precompute_time_s
            del m3

            # Mode 4: FixedPositionsMagnitudeSweep
            m4 = BEMFixedPositionsMagnitudeSweep(
                tri_full0, pos_full0, lab_full0, clab_full0, cluster_A_components=[0],
                epsilon_in=eps_in, epsilon_out=eps_out, kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul, device=dev, dtype=dt,
            )
            e4_0 = float(m4.evaluate_binding_energy(q_full0))
            err_m4 = abs(e4_0 - e_ref_bind) / max(abs(e_ref_bind), 1e-12)
            # Single evaluation time
            ts = time.perf_counter()
            for b in range(200):
                _ = m4.evaluate_binding_energy(Q_batch[b])
            t_m4_single = (time.perf_counter() - ts) / 200.0
            # Batched evaluation time (1000 charge states at once)
            _ = m4.evaluate_binding_energy(Q_batch)
            ts = time.perf_counter()
            for _ in range(20):
                _ = m4.evaluate_binding_energy(Q_batch)
            t_m4_batch_per_eval = (time.perf_counter() - ts) / (20 * n_batch_q)
            t_m4_pre = m4.precompute_time_s
            del m4
            if dev == "cuda":
                torch.cuda.empty_cache()

            for mode_name, t_pre, t_ev, rel_err in (
                ("direct_full", 0.0, t_naive_eval, 0.0),
                ("mode1_rigid_pose", t_m1_pre, t_m1_eval, err_m1),
                ("mode2_pose_and_charges", t_m2_pre, t_m2_eval, err_m2),
                ("mode3_fixed_geom_charges", t_m3_pre, t_m3_eval, err_m3),
                ("mode4_fixed_pos_single", t_m4_pre, t_m4_single, err_m4),
                ("mode4_fixed_pos_batch1000", t_m4_pre, t_m4_batch_per_eval, err_m4),
            ):
                rows.append({
                    "N_tri": N_tot,
                    "M_chg": M_tot,
                    "device": dev,
                    "dtype": dt,
                    "mode": mode_name,
                    "precompute_s": t_pre,
                    "per_eval_ms": t_ev * 1000.0,
                    "speedup_vs_direct": t_naive_eval / max(t_ev, 1.0e-12),
                    "rel_err_vs_direct": rel_err,
                    "mean_schur_iters": float(np.mean(iters_list)) if "mode1" in mode_name or "mode2" in mode_name else 0.0,
                })
            print(
                f"  N={N_tot:4d} {dev:4s} {dt:7s} | direct={t_naive_eval*1e3:7.1f} ms | "
                f"M1={t_m1_eval*1e3:6.2f} ms ({t_naive_eval/t_m1_eval:4.1f}x, it={np.mean(iters_list):.1f}) | "
                f"M2={t_m2_eval*1e3:6.2f} ms | M3={t_m3_eval*1e3:6.2f} ms | "
                f"M4_batch={t_m4_batch_per_eval*1e6:5.2f} us | max_err={max(err_m1,err_m2,err_m3,err_m4):.2e}",
                flush=True,
            )

    write_csv(out_dir / "cache_modes_benchmark.csv", rows)


def main() -> None:
    if "--skip-tests" not in sys.argv:
        print(f"=== Running ALL unit tests (CUDA available: {has_cuda()}) ===", flush=True)
        suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise RuntimeError("Unit tests failed!")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    meta = {
        "config": CONFIG,
        "hostname": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if has_cuda() and torch is not None else "none (CPU only)",
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2) if psutil is not None else None,
        "timestamp": stamp,
    }
    (out_dir / "parameters.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    run_experiment_a(out_dir)
    run_experiment_b(out_dir)
    run_experiment_c(out_dir)
    run_experiment_d(out_dir)

    rss_str = f"{psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3):.2f} GB" if psutil is not None else "n/a"
    print(f"\nALL DONE! Output directory: {out_dir} | Peak process RSS: {rss_str}", flush=True)


if __name__ == "__main__":
    main()
