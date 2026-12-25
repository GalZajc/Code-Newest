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
import psutil

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch with CUDA is required on GAREY") from exc

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_dh import DirectBEMSolver
from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver
from src.sphere_mesh import build_multisphere_mesh


# =============================================================================
# Centralized experiment parameters (100% reproducible)
# =============================================================================
PARAMS: dict[str, Any] = {
    "experiment_name": "bem_vs_multisphere_two_3sphere_clusters",
    "random_seed": 20261218,
    "n_spheres_A": 3,
    "n_spheres_B": 3,
    "radius_range_A": [2.2, 4.2],
    "intra_gap_range_A": [1.35, 1.85],      # compact yet strictly disjoint even for k=1 volume-scaled icospheres
    "inter_cluster_gap_A": 2.0,
    "charges_per_sphere": 4,
    "charge_mag_range_e": [0.4, 2.0],
    "charge_radius_frac_range": [0.20, 0.65],
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "spectral_p_ref": 16,
    "frequencies": [1, 2, 3, 4, 5, 6, 8],   # 20..1280 tris/sphere -> 120..7680 total tris
    "radius_corrections": ["none", "area", "volume"],
    "benchmark_frequencies": [3, 4, 5, 6],  # N_tri = 1080, 1920, 3000, 4320
}


def make_cluster_3(
    n_spheres: int,
    radius_range: tuple[float, float],
    gap_range: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    radii = rng.uniform(radius_range[0], radius_range[1], size=n_spheres)
    # Ensure distinct small, medium, large spheres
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required on GAREY!")

    # 1. Run ALL 12 unit tests (CPU + CUDA, MultiSphere + BEM, FP64 + FP32)
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    res_ut = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res_ut.wasSuccessful():
        raise RuntimeError("Unit tests failed on GAREY!")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{PARAMS['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(PARAMS["random_seed"])
    nA, nB = int(PARAMS["n_spheres_A"]), int(PARAMS["n_spheres_B"])
    N = nA + nB
    cA, rA = make_cluster_3(nA, tuple(PARAMS["radius_range_A"]), tuple(PARAMS["intra_gap_range_A"]), rng)
    cB0, rB = make_cluster_3(nB, tuple(PARAMS["radius_range_A"]), tuple(PARAMS["intra_gap_range_A"]), rng)
    dx = shift_cluster_B(cA, rA, cB0, rB, float(PARAMS["inter_cluster_gap_A"]))
    cB = cB0 + np.array([dx, 0.0, 0.0])

    c_all = np.vstack([cA, cB])
    r_all = np.concatenate([rA, rB])
    eps_in = float(PARAMS["epsilon_in"])
    eps_out = float(PARAMS["epsilon_out"])
    kappa = float(PARAMS["kappa_A_inverse"])
    coul = float(PARAMS["coulomb_prefactor_kJ_mol_A_e2"])
    spheres = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), eps_in) for j in range(N)]

    # Place random +/- charges inside each sphere
    pos_list, q_list, lab_list = [], [], []
    fmin, fmax = PARAMS["charge_radius_frac_range"]
    qmin, qmax = PARAMS["charge_mag_range_e"]
    for j in range(N):
        for _ in range(int(PARAMS["charges_per_sphere"])):
            u = rng.normal(size=3)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            frac = float(rng.uniform(fmin, fmax))
            pos_list.append(c_all[j] + u * (frac * float(r_all[j])))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            q_list.append(sign * float(rng.uniform(qmin, qmax)))
            lab_list.append(j)
    pos_all = np.vstack(pos_list)
    q_all = np.asarray(q_list, dtype=np.float64)
    lab_all = np.asarray(lab_list, dtype=np.int64)
    maskA = np.array([True] * nA + [False] * nB, dtype=bool)
    compA = list(range(nA))

    # 2. Exact analytical MultiSphere reference (p_ref = 14, float64)
    t0 = time.perf_counter()
    s_ref = MultiSphereDHSolver(
        spheres,
        epsilon_out=eps_out,
        kappa_A_inverse=kappa,
        coulomb_prefactor_kJ_mol_A_e2=coul,
        maximum_order=int(PARAMS["spectral_p_ref"]),
        device="cuda",
        dtype="float64",
        solver="gmres",
        gmres_rtol=1.0e-12,
    )
    r_ref = s_ref.solve_charges(pos_all, q_all, lab_all)
    b_ref = s_ref.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA)
    t_ref = time.perf_counter() - t0
    E_reac_ref = float(r_ref.reaction_energy_kJ_mol)
    dE_ref = float(b_ref.binding_energy_kJ_mol)
    print(f"\n=== REFERENCE MultiSphere (p={PARAMS['spectral_p_ref']}, M={s_ref.M}) [{t_ref*1e3:.1f} ms] ===")
    print(f"  E_reac_ref = {E_reac_ref:+.8f} kJ/mol | dE_ref = {dE_ref:+.8f} kJ/mol")

    # Save scene + coarse/medium mesh to JSON for Mathematica 3D rendering
    mesh_vis_2 = build_multisphere_mesh(spheres, 2, radius_correction="volume")
    mesh_vis_4 = build_multisphere_mesh(spheres, 4, radius_correction="volume")
    (out_dir / "bem_test_scene.json").write_text(
        json.dumps(
            {
                "nA": nA,
                "nB": nB,
                "centers": c_all.tolist(),
                "radii": r_all.tolist(),
                "charge_positions": pos_all.tolist(),
                "charge_values": q_all.tolist(),
                "charge_labels": lab_all.tolist(),
                "E_reac_ref": E_reac_ref,
                "dE_ref": dE_ref,
                "mesh_k2": {
                    "vertices": mesh_vis_2.vertices.tolist(),
                    "faces": mesh_vis_2.faces.tolist(),
                    "labels": mesh_vis_2.component_labels.tolist(),
                },
                "mesh_k4": {
                    "vertices": mesh_vis_4.vertices.tolist(),
                    "faces": mesh_vis_4.faces.tolist(),
                    "labels": mesh_vis_4.component_labels.tolist(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Convergence sweep over frequencies k = 1..8 and radius_correction in (none, area, volume) + fp32 on volume
    conv_rows: list[dict[str, Any]] = []
    for corr in PARAMS["radius_corrections"]:
        for freq in PARAMS["frequencies"]:
            mesh = build_multisphere_mesh(spheres, int(freq), radius_correction=corr)
            n_tri = int(mesh.triangles.shape[0])
            dtypes_to_run = ("float64", "float32") if corr == "volume" else ("float64",)
            for dt_name in dtypes_to_run:
                t_a0 = time.perf_counter()
                bem = DirectBEMSolver(
                    mesh.triangles,
                    mesh.component_labels,
                    epsilon_in=eps_in,
                    epsilon_out=eps_out,
                    kappa_A_inverse=kappa,
                    coulomb_prefactor_kJ_mol_A_e2=coul,
                    device="cuda",
                    dtype=dt_name,
                    solver="gmres",
                )
                t_solve0 = time.perf_counter()
                res_full = bem.solve_charges(pos_all, q_all, lab_all)
                res_bind = bem.solve_two_cluster_binding(pos_all, q_all, lab_all, compA)
                t_solve = time.perf_counter() - t_solve0
                t_tot = time.perf_counter() - t_a0

                E_reac = float(res_full.reaction_energy_kJ_mol)
                dE = float(res_bind.binding_energy_kJ_mol)
                rel_reac = abs(E_reac - E_reac_ref) / abs(E_reac_ref)
                rel_dE = abs(dE - dE_ref) / abs(dE_ref)

                conv_rows.append({
                    "radius_correction": corr,
                    "dtype": dt_name,
                    "frequency": int(freq),
                    "n_tri_per_sphere": 20 * int(freq) * int(freq),
                    "n_tri_total": n_tri,
                    "system_size": 2 * n_tri,
                    "E_reac_kJ_mol": E_reac,
                    "dE_kJ_mol": dE,
                    "rel_err_E_reac": rel_reac,
                    "rel_err_dE": rel_dE,
                    "gmres_iters_full": res_full.iterations,
                    "gmres_iters_bind": res_bind.iterations,
                    "assembly_s": bem.assembly_time_s,
                    "solve_s": t_solve,
                    "total_s": t_tot,
                })
                print(
                    f"[{corr:6s} | {dt_name:7s} | k={freq} (N_tri={n_tri:4d}, 2N={2*n_tri:5d})]: "
                    f"relErr(E_reac)={rel_reac:.3e} | relErr(dE)={rel_dE:.3e} | "
                    f"it={res_full.iterations:2d}/{res_bind.iterations:2d} | asm={bem.assembly_time_s:.3f}s solve={t_solve:.3f}s",
                    flush=True,
                )
                del bem
                torch.cuda.empty_cache()

    write_csv(out_dir / "bem_convergence.csv", conv_rows)

    # 4. Speed & precision benchmark: CPU64 vs GPU64 vs GPU32 (LU and GMRES)
    bench_rows: list[dict[str, Any]] = []
    print("\n=== BEM SPEED & PRECISION BENCHMARK (CPU64 vs GPU64 vs GPU32) ===")
    for freq in PARAMS["benchmark_frequencies"]:
        mesh = build_multisphere_mesh(spheres, int(freq), radius_correction="volume")
        n_tri = int(mesh.triangles.shape[0])
        row: dict[str, Any] = {"frequency": int(freq), "n_tri_total": n_tri, "system_size": 2 * n_tri}
        dE_ref_mesh = None

        configs = [
            ("gpu64_gmres", "cuda", "float64", "gmres"),
            ("gpu32_gmres", "cuda", "float32", "gmres"),
            ("gpu64_lu", "cuda", "float64", "lu"),
            ("gpu32_lu", "cuda", "float32", "lu"),
        ]
        # Run CPU64 only up to k=5 (N=3000, 2N=6000) so benchmark stays fast
        if freq <= 5:
            configs.insert(0, ("cpu64_gmres", "cpu", "float64", "gmres"))
            if freq <= 4:
                configs.insert(1, ("cpu64_lu", "cpu", "float64", "lu"))

        for tag, dev, dt_name, solv in configs:
            t0 = time.perf_counter()
            bem = DirectBEMSolver(
                mesh.triangles,
                mesh.component_labels,
                epsilon_in=eps_in,
                epsilon_out=eps_out,
                kappa_A_inverse=kappa,
                coulomb_prefactor_kJ_mol_A_e2=coul,
                device=dev,
                dtype=dt_name,
                solver=solv,
            )
            t_s0 = time.perf_counter()
            res_b = bem.solve_two_cluster_binding(pos_all, q_all, lab_all, compA)
            t_s = time.perf_counter() - t_s0
            t_tot = time.perf_counter() - t0
            dE_val = float(res_b.binding_energy_kJ_mol)
            if tag == "gpu64_gmres":
                dE_ref_mesh = dE_val
            row[f"{tag}_asm_s"] = bem.assembly_time_s
            row[f"{tag}_fac_s"] = bem.factor_time_s
            row[f"{tag}_solve_s"] = t_s
            row[f"{tag}_total_s"] = t_tot
            row[f"{tag}_dE"] = dE_val
            del bem
            torch.cuda.empty_cache()

        assert dE_ref_mesh is not None
        row["fp32_vs_fp64_rel_diff_gmres"] = abs(row["gpu32_gmres_dE"] - dE_ref_mesh) / abs(dE_ref_mesh)
        row["fp32_vs_fp64_rel_diff_lu"] = abs(row["gpu32_lu_dE"] - dE_ref_mesh) / abs(dE_ref_mesh)
        bench_rows.append(row)
        print(
            f"k={freq} (N_tri={n_tri:4d}, 2N={2*n_tri:4d}): "
            f"GPU64_gm={row['gpu64_gmres_total_s']:.3f}s | GPU32_gm={row['gpu32_gmres_total_s']:.3f}s "
            f"({row['gpu64_gmres_total_s']/row['gpu32_gmres_total_s']:.2f}x) | "
            f"GPU64_lu={row['gpu64_lu_total_s']:.3f}s | GPU32_lu={row['gpu32_lu_total_s']:.3f}s "
            f"({row['gpu64_lu_total_s']/row['gpu32_lu_total_s']:.2f}x) | "
            f"fp32_diff={row['fp32_vs_fp64_rel_diff_gmres']:.2e}",
            flush=True,
        )

    write_csv(out_dir / "bem_speed_benchmark.csv", bench_rows)

    (out_dir / "parameters.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now().astimezone().isoformat(),
                "params": PARAMS,
                "reference": {
                    "E_reac_ref_kJ_mol": E_reac_ref,
                    "dE_ref_kJ_mol": dE_ref,
                    "spectral_time_s": t_ref,
                },
                "environment": {
                    "hostname": platform.node(),
                    "cpu_count": os.cpu_count(),
                    "gpu": torch.cuda.get_device_name(0),
                    "torch": torch.__version__,
                    "peak_rss_GB": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3),
                },
                "unit_tests_run": res_ut.testsRun,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
