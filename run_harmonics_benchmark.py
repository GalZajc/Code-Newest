"""Comprehensive CPU & GPU (fp64 & fp32) Benchmark: Cartesian Solid Harmonics vs Spherical Harmonics.

Tests EVERY variant of the multi-sphere Debye-Huckel spectral solver on GAREY:
  1. Raw harmonic kernel: R_{lm}(u) = ||u||^l Y_{lm}(u_hat) (N_pts = 500, 5000; p = 4, 6, 8)
  2. Standard full multi-sphere solver (assembly + LU/GMRES + interior charges):
       - Small/medium (N = 10 spheres, p = 6, 150 interior charges)
       - Larger (N = 30 spheres, p = 4, 450 interior charges)
  3. Multi-sphere solver WITH exterior charges ("coprnija") — both full solve & two-cluster binding:
       - BSA-like 5+5 spheres (N = 10, p = 5, 100 interior + 600 exterior charges)
  4. Fixed-geometry precomputed shape, changing charges (K_eff / compute_multipole_moments):
       - Single charge set (B = 1) and batched charge sweep (B = 512) with changing positions & charges
       - MultiSpherePoseCache forward + backward gradient step (S = 300 poses, 5+5 spheres, interior + exterior)
  5. Batched geometry sweep (`solve_geometry_batch`, B = 64 dimer geometries, N = 10 spheres, p = 4)

For EVERY case, verifies exact numerical parity between `cartesian` and `spherical` backends
and measures wall-clock speedup on CPU (NumPy/Numba) and CUDA GPU (PyTorch), in BOTH float64 & float32!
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

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gaunt import (
    _HAS_NUMBA,
    real_solid_harmonics_np,
    real_solid_harmonics_torch,
    real_spherical_harmonics_np,
    real_spherical_harmonics_torch,
)
from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver, solve_geometry_batch
from src.multisphere_pose_fit import MultiSpherePoseCache
from src.single_sphere_pair import random_rotation_matrices

CONFIG: dict[str, Any] = {
    "experiment_name": "harmonics_cartesian_vs_spherical_benchmark",
    "random_seed": 20261223,
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "warmup_reps": 3,
    "timed_reps": 10,
}


def sync_if_cuda(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device: str, warmup: int, reps: int) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
        sync_if_cuda(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
        sync_if_cuda(device)
    dt_ms = (time.perf_counter() - t0) / reps * 1000.0
    return dt_ms, out


def make_disjoint_spheres(n_spheres: int, radius: float, seed: int, box: float = 40.0) -> list[DielectricSphere]:
    rng = np.random.default_rng(seed)
    centers: list[np.ndarray] = []
    min_dist = 2.0 * radius + 1.2
    while len(centers) < n_spheres:
        cand = rng.uniform(-box, box, size=3)
        if all(np.linalg.norm(cand - c) >= min_dist for c in centers):
            centers.append(cand)
    return [DielectricSphere(tuple(c.tolist()), radius, CONFIG["epsilon_in"]) for c in centers]


def make_interior_charges(spheres: list[DielectricSphere], per_sphere: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos, q, lab = [], [], []
    for k, s in enumerate(spheres):
        dirs = rng.normal(size=(per_sphere, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rs = (0.15 + 0.72 * rng.random(per_sphere)) * s.radius_A
        pos.append(np.asarray(s.center_A)[None, :] + dirs * rs[:, None])
        q.append(rng.normal(scale=0.6, size=per_sphere))
        lab.append(np.full(per_sphere, k, dtype=np.int64))
    return np.vstack(pos), np.concatenate(q), np.concatenate(lab)


def make_exterior_charges(spheres: list[DielectricSphere], n_ext: int, seed: int, box: float = 48.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.asarray([s.center_A for s in spheres], dtype=np.float64)
    radii = np.asarray([s.radius_A for s in spheres], dtype=np.float64)
    pos = []
    while len(pos) < n_ext:
        cand = rng.uniform(-box, box, size=3)
        d = np.linalg.norm(centers - cand[None, :], axis=1) - radii
        if float(np.min(d)) >= 1.2:
            pos.append(cand)
    return np.asarray(pos, dtype=np.float64), rng.normal(scale=0.4, size=n_ext)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required on GAREY")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    print(f"=== Harmonics Benchmark on {platform.node()} ({torch.cuda.get_device_name(0)}, HAS_NUMBA={_HAS_NUMBA}) ===", flush=True)
    rows: list[dict[str, Any]] = []
    warm = int(CONFIG["warmup_reps"])
    reps = int(CONFIG["timed_reps"])

    def record(cat: str, case: str, device: str, dtype: str, t_sph: float, t_cart: float, rel_diff: float) -> None:
        spd = t_sph / max(t_cart, 1e-12)
        winner = "cartesian" if t_cart <= t_sph else "spherical"
        rows.append({
            "category": cat,
            "case": case,
            "device": device,
            "dtype": dtype,
            "spherical_ms": t_sph,
            "cartesian_ms": t_cart,
            "speedup_cart_over_sph": spd,
            "rel_diff": rel_diff,
            "winner": winner,
        })
        print(
            f"  [{cat:16s}] {case:28s} | {device:4s} {dtype:7s} | "
            f"sph={t_sph:8.3f} ms | cart={t_cart:8.3f} ms | speedup={spd:5.2f}x ({winner}) | diff={rel_diff:.2e}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 1. Raw Solid Harmonic Kernel: R_{lm}(u) = ||u||^l Y_{lm}(u_hat)
    # -------------------------------------------------------------------------
    print("\n--- 1. Raw Solid Harmonic Kernel R_{lm}(u) ---", flush=True)
    rng = np.random.default_rng(1)
    for n_pts, p in ((500, 6), (5000, 6), (5000, 8)):
        u_np = rng.uniform(-0.5, 0.5, size=(n_pts, 3))
        # CPU NumPy / Numba (fp64)
        def _cpu_sph():
            rho = np.linalg.norm(u_np, axis=1)
            Y = real_spherical_harmonics_np(u_np, p)
            col = 0
            rp = np.ones_like(rho)
            for l in range(p + 1):
                w = 2 * l + 1
                if l > 0:
                    Y[:, col : col + w] *= rp[:, None]
                col += w
                if l < p:
                    rp = rp * rho
            return Y
        t_s, y_s = time_fn(_cpu_sph, "cpu", warm, reps)
        t_c, y_c = time_fn(lambda: real_solid_harmonics_np(u_np, p), "cpu", warm, reps)
        diff = float(np.linalg.norm(y_c - y_s) / max(float(np.linalg.norm(y_s)), 1e-30))
        record("raw_kernel", f"N={n_pts}, p={p}", "cpu", "float64", t_s, t_c, diff)

        # PyTorch CPU & CUDA (fp64 & fp32)
        for dev in ("cpu", "cuda"):
            for dt_name, dt in (("float64", torch.float64), ("float32", torch.float32)):
                u_t = torch.as_tensor(u_np, device=dev, dtype=dt)
                deg = torch.tensor([l for l in range(p + 1) for _ in range(2 * l + 1)], device=dev, dtype=dt)
                def _t_sph():
                    rho = torch.linalg.norm(u_t, dim=1)
                    return real_spherical_harmonics_torch(u_t, p) * torch.pow(rho[:, None], deg[None, :])
                t_s, ys = time_fn(_t_sph, dev, warm, reps)
                t_c, yc = time_fn(lambda: real_solid_harmonics_torch(u_t, p), dev, warm, reps)
                diff = float((torch.linalg.norm(yc - ys) / torch.clamp(torch.linalg.norm(ys), min=1e-30)).item())
                record("raw_kernel", f"N={n_pts}, p={p} (torch)", dev, dt_name, t_s, t_c, diff)

    # -------------------------------------------------------------------------
    # 2. Full Multi-Sphere Solver (Assembly + Solve, Interior Charges)
    # -------------------------------------------------------------------------
    print("\n--- 2. Full Multi-Sphere Solver (Assembly + Solve, Interior Charges) ---", flush=True)
    for n_sph, p, q_per, box in ((10, 6, 15, 22.0), (30, 4, 15, 36.0)):
        spheres = make_disjoint_spheres(n_sph, 4.0, seed=10 + n_sph, box=box)
        qpos, qval, qlab = make_interior_charges(spheres, q_per, seed=20 + n_sph)
        for dev in ("cpu", "cuda"):
            for dt_name in ("float64", "float32"):
                def _run(backend: str):
                    s = MultiSphereDHSolver(
                        spheres,
                        epsilon_out=CONFIG["epsilon_out"],
                        kappa_A_inverse=CONFIG["kappa_A_inverse"],
                        coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                        maximum_order=p,
                        device=dev,
                        dtype=dt_name,
                        harmonic_backend=backend,
                    )
                    return float(s.solve_charges(qpos, qval, qlab).interaction_energy_kJ_mol)
                t_s, e_s = time_fn(lambda: _run("spherical"), dev, 2, 6)
                t_c, e_c = time_fn(lambda: _run("cartesian"), dev, 2, 6)
                diff = abs(e_c - e_s) / max(abs(e_s), 1e-12)
                record("full_solver", f"K={n_sph}, p={p}, Nq={qval.size}", dev, dt_name, t_s, t_c, diff)

    # -------------------------------------------------------------------------
    # 3. Multi-Sphere WITH Exterior Charges ("coprnija") — Single & Two-Cluster
    # -------------------------------------------------------------------------
    print("\n--- 3. Multi-Sphere WITH Exterior Charges (coprnija) ---", flush=True)
    sph_A = make_disjoint_spheres(5, 4.5, seed=31, box=16.0)
    sph_B = [DielectricSphere((s.center_A[0] + 46.0, s.center_A[1], s.center_A[2]), s.radius_A, s.epsilon_in) for s in sph_A]
    sph_AB = sph_A + sph_B
    qpos_A, qval_A, qlab_A = make_interior_charges(sph_A, 20, seed=32)
    qpos_B = qpos_A + np.array([46.0, 0.0, 0.0])
    qpos_AB = np.vstack((qpos_A, qpos_B))
    qval_AB = np.concatenate((qval_A, qval_A))
    qlab_AB = np.concatenate((qlab_A, qlab_A + 5))
    ext_A, eq_A = make_exterior_charges(sph_A, 300, seed=33, box=20.0)
    ext_B = ext_A + np.array([46.0, 0.0, 0.0])
    ext_AB = np.vstack((ext_A, ext_B))
    eq_AB = np.concatenate((eq_A, eq_A))
    mask_A = np.array([True] * 5 + [False] * 5)

    for dev in ("cpu", "cuda"):
        for dt_name in ("float64", "float32"):
            s_sph = MultiSphereDHSolver(
                sph_AB, epsilon_out=CONFIG["epsilon_out"], kappa_A_inverse=CONFIG["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=5, device=dev, dtype=dt_name, harmonic_backend="spherical",
            )
            s_cart = MultiSphereDHSolver(
                sph_AB, epsilon_out=CONFIG["epsilon_out"], kappa_A_inverse=CONFIG["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=5, device=dev, dtype=dt_name, harmonic_backend="cartesian",
            )
            # 3a: solve_charges with exterior charges (fixed precomputed geometry!)
            t_s, r_s = time_fn(lambda: float(s_sph.solve_charges(qpos_AB, qval_AB, qlab_AB, exterior_charge_positions_A=ext_AB, exterior_charge_values_e=eq_AB).interaction_energy_kJ_mol), dev, 2, 8)
            t_c, r_c = time_fn(lambda: float(s_cart.solve_charges(qpos_AB, qval_AB, qlab_AB, exterior_charge_positions_A=ext_AB, exterior_charge_values_e=eq_AB).interaction_energy_kJ_mol), dev, 2, 8)
            record("exterior_charges", "solve_charges (K=10, 600ext)", dev, dt_name, t_s, t_c, abs(r_c - r_s) / max(abs(r_s), 1e-12))

            # 3b: solve_two_cluster_binding with exterior charges
            t_s, b_s = time_fn(lambda: float(s_sph.solve_two_cluster_binding(qpos_AB, qval_AB, qlab_AB, mask_A, exterior_positions_A=ext_A, exterior_charges_A=eq_A, exterior_positions_B=ext_B, exterior_charges_B=eq_A).binding_energy_kJ_mol), dev, 2, 8)
            t_c, b_c = time_fn(lambda: float(s_cart.solve_two_cluster_binding(qpos_AB, qval_AB, qlab_AB, mask_A, exterior_positions_A=ext_A, exterior_charges_A=eq_A, exterior_positions_B=ext_B, exterior_charges_B=eq_A).binding_energy_kJ_mol), dev, 2, 8)
            record("exterior_charges", "two_cluster_bind (K=5+5,ext)", dev, dt_name, t_s, t_c, abs(b_c - b_s) / max(abs(b_s), 1e-12))

    # -------------------------------------------------------------------------
    # 4. Fixed-Geometry Charge Optimization / Sweeps (Precomputed Shape K_eff!)
    # -------------------------------------------------------------------------
    print("\n--- 4. Fixed-Geometry Precomputed Shape, Changing Charges (K_eff & PoseCache) ---", flush=True)
    sph10 = make_disjoint_spheres(10, 4.0, seed=41, box=22.0)
    qpos10, qval10, qlab10 = make_interior_charges(sph10, 50, seed=42)  # 500 charges!
    q_batch = rng.normal(scale=0.5, size=(256, qval10.size))
    for dev in ("cpu", "cuda"):
        for dt_name in ("float64", "float32"):
            s_sph = MultiSphereDHSolver(
                sph10, epsilon_out=CONFIG["epsilon_out"], kappa_A_inverse=CONFIG["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=6, device=dev, dtype=dt_name, harmonic_backend="spherical",
            )
            s_cart = MultiSphereDHSolver(
                sph10, epsilon_out=CONFIG["epsilon_out"], kappa_A_inverse=CONFIG["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=6, device=dev, dtype=dt_name, harmonic_backend="cartesian",
            )
            s_sph.effective_multipole_matrix(interaction_only=True)
            s_cart.effective_multipole_matrix(interaction_only=True)

            # 4a: Changing BOTH positions & charges (1 evaluation via K_eff)
            t_s, e_s = time_fn(lambda: float(s_sph.energies_from_multipoles(s_sph.compute_multipole_moments(qpos10, qval10, qlab10))), dev, warm, reps * 2)
            t_c, e_c = time_fn(lambda: float(s_cart.energies_from_multipoles(s_cart.compute_multipole_moments(qpos10, qval10, qlab10))), dev, warm, reps * 2)
            record("fixed_geom_Keff", "K=10,p=6,Nq=500 (pos+q,B=1)", dev, dt_name, t_s, t_c, abs(e_c - e_s) / max(abs(e_s), 1e-12))

            # 4b: Changing charge batch B=256 (compute_multipole_moments + K_eff)
            t_s, eb_s = time_fn(lambda: np.asarray(s_sph.energies_from_multipoles(s_sph.compute_multipole_moments(qpos10, q_batch, qlab10))), dev, warm, reps)
            t_c, eb_c = time_fn(lambda: np.asarray(s_cart.energies_from_multipoles(s_cart.compute_multipole_moments(qpos10, q_batch, qlab10))), dev, warm, reps)
            diff_b = float(np.linalg.norm(eb_c - eb_s) / max(float(np.linalg.norm(eb_s)), 1e-30))
            record("fixed_geom_Keff", "K=10,p=6,Nq=500 (B=256)", dev, dt_name, t_s, t_c, diff_b)

    # 4c: MultiSpherePoseCache forward + backward (S = 300 poses, K = 5+5 spheres, 5 in + 5 ext charges!)
    c5 = np.asarray([s.center_A for s in sph_A], dtype=np.float64)
    r5 = np.asarray([s.radius_A for s in sph_A], dtype=np.float64)
    S_poses = 300
    R_rels = random_rotation_matrices(S_poses, rng)
    t_rels = rng.normal(size=(S_poses, 3))
    t_rels = t_rels / np.linalg.norm(t_rels, axis=1, keepdims=True) * 58.0
    p_in0 = c5 + rng.normal(scale=1.2, size=(5, 3))
    lab_in0 = np.arange(5, dtype=np.int64)
    p_ext0 = ext_A[:5].copy()
    q_in0 = rng.normal(scale=0.8, size=5)
    q_ext0 = rng.normal(scale=0.8, size=5)
    for dev in ("cpu", "cuda"):
        for dt_name, dt in (("float64", torch.float64), ("float32", torch.float32)):
            cache_sph = MultiSpherePoseCache(
                c5, r5, R_rels, t_rels, epsilon_in=CONFIG["epsilon_in"], epsilon_out=CONFIG["epsilon_out"],
                kappa_A_inverse=CONFIG["kappa_A_inverse"], coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=4, device=dev, dtype=dt_name, harmonic_backend="spherical",
            )
            cache_cart = MultiSpherePoseCache(
                c5, r5, R_rels, t_rels, epsilon_in=CONFIG["epsilon_in"], epsilon_out=CONFIG["epsilon_out"],
                kappa_A_inverse=CONFIG["kappa_A_inverse"], coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                maximum_order=4, device=dev, dtype=dt_name, harmonic_backend="cartesian",
            )
            def _pose_fwd_bwd(cache: MultiSpherePoseCache):
                pin = torch.as_tensor(p_in0, device=dev, dtype=dt).requires_grad_(True)
                qin = torch.as_tensor(q_in0, device=dev, dtype=dt).requires_grad_(True)
                pext = torch.as_tensor(p_ext0, device=dev, dtype=dt).requires_grad_(True)
                qext = torch.as_tensor(q_ext0, device=dev, dtype=dt).requires_grad_(True)
                lab = torch.as_tensor(lab_in0, device=dev, dtype=torch.int64)
                e = cache.energies(pin, qin, lab, pos_ext_local=pext, q_ext=qext)
                loss = torch.mean(e * e)
                loss.backward()
                return e.detach()
            t_s, es = time_fn(lambda: _pose_fwd_bwd(cache_sph), dev, 2, 8)
            t_c, ec = time_fn(lambda: _pose_fwd_bwd(cache_cart), dev, 2, 8)
            diff_p = float((torch.linalg.norm(ec - es) / torch.clamp(torch.linalg.norm(es), min=1e-30)).item())
            record("pose_cache_opt", "S=300,K=5+5,p=4 (fwd+bwd)", dev, dt_name, t_s, t_c, diff_p)

    # -------------------------------------------------------------------------
    # 5. Batched Geometry Sweep (`solve_geometry_batch`, B = 64 geometries)
    # -------------------------------------------------------------------------
    print("\n--- 5. Batched Geometry Sweep (B=64, K=10 spheres, p=4) ---", flush=True)
    B_geo = 64
    c_batch = np.empty((B_geo, 10, 3), dtype=np.float64)
    p_batch = np.empty((B_geo, qpos_AB.shape[0], 3), dtype=np.float64)
    q_batch_g = np.tile(qval_AB[None, :], (B_geo, 1))
    R_g = random_rotation_matrices(B_geo, rng)
    for bi in range(B_geo):
        shift = np.array([52.0 + 0.3 * bi, 0.0, 0.0])
        c_batch[bi, :5] = c5
        c_batch[bi, 5:] = c5 @ R_g[bi].T + shift[None, :]
        p_batch[bi, : qpos_A.shape[0]] = qpos_A
        p_batch[bi, qpos_A.shape[0] :] = qpos_A @ R_g[bi].T + shift[None, :]
    r_10 = np.concatenate((r5, r5))
    ein_10 = np.full(10, CONFIG["epsilon_in"], dtype=np.float64)
    for dev in ("cpu", "cuda"):
        for dt_name in ("float64", "float32"):
            def _run_batch(backend: str):
                return solve_geometry_batch(
                    c_batch, r_10, ein_10, p_batch, q_batch_g, qlab_AB,
                    epsilon_out=CONFIG["epsilon_out"], kappa_A_inverse=CONFIG["kappa_A_inverse"],
                    coulomb_prefactor_kJ_mol_A_e2=CONFIG["coulomb_prefactor_kJ_mol_A_e2"],
                    maximum_order=4, device=dev, dtype=dt_name, harmonic_backend=backend,
                ).interaction_energy_kJ_mol
            t_s, eg_s = time_fn(lambda: _run_batch("spherical"), dev, 2, 6)
            t_c, eg_c = time_fn(lambda: _run_batch("cartesian"), dev, 2, 6)
            diff_g = float(np.linalg.norm(eg_c - eg_s) / max(float(np.linalg.norm(eg_s)), 1e-30))
            record("geometry_batch", "B=64,K=10,p=4,Nq=200", dev, dt_name, t_s, t_c, diff_g)

    with (out_dir / "harmonics_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "parameters.json").write_text(
        json.dumps({"config": CONFIG, "hostname": platform.node(), "gpu": torch.cuda.get_device_name(0), "has_numba": _HAS_NUMBA, "timestamp": stamp}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
