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
from typing import Any, Callable

import numpy as np
import psutil
from scipy import linalg, special
from tqdm import tqdm

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch with CUDA is required on GAREY") from exc

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from reference_code_new.multisphere_spectral import (
    MultiSphereSpectralSolver,
    interaction_energy_between_sphere_groups,
)
from reference_code_new.pb_reference_fvm import (
    DielectricSphere as CN_Sphere,
    FixedCharge as CN_Charge,
)
from src.gaunt import get_real_gaunt_table, real_spherical_harmonics_np
from src.geometry import DielectricSphere, make_3d_sphere_cluster, make_random_charges
from src.multisphere_dh import (
    MultiSphereDHSolver,
    assemble_translation_matrix_cpu,
    assemble_translation_matrix_torch,
    compute_multipole_moments_np,
    compute_multipole_moments_torch,
    gmres_torch_batched,
    local_scattering_coefficients,
    solve_geometry_batch,
)


def time_callable(
    fn: Callable[[], Any],
    *,
    is_gpu: bool,
    warmup: int = 2,
    min_repeats: int = 5,
    max_repeats: int = 25,
    target_seconds: float = 0.08,
) -> float:
    for _ in range(warmup):
        fn()
    if is_gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if is_gpu:
        torch.cuda.synchronize()
    dt_probe = max(time.perf_counter() - t0, 1.0e-7)
    n_rep = max(min_repeats, min(max_repeats, int(math.ceil(target_seconds / dt_probe))))
    times = [dt_probe]
    for _ in range(n_rep - 1):
        t0 = time.perf_counter()
        fn()
        if is_gpu:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fit_power_law(x: list[float], y: list[float], tail: int | None = None) -> tuple[float, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya) & (xa > 0) & (ya > 0)
    xa, ya = xa[m], ya[m]
    if xa.size < 2:
        return float("nan"), float("nan")
    if tail is not None and xa.size > tail:
        xa, ya = xa[-tail:], ya[-tail:]
    slope, intercept = np.polyfit(np.log(xa), np.log(ya), 1)
    return float(slope), float(intercept)


def run_unit_tests() -> dict[str, Any]:
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Code-Newest unit tests failed!")
    return {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
    }


def run_accuracy_comparison(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Compare Code-Newest (CPU/GPU/LU/GMRES/K_eff/K_site/Batched) directly against Code-New."""
    phys = cfg["physical"]
    acfg = cfg["accuracy_check"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 1)

    N = int(acfg["N"])
    Nq = int(acfg["Nq"])
    centers, radii = make_3d_sphere_cluster(N, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    eps_in = np.full(N, phys["epsilon_in"], dtype=np.float64)
    pos, q, lab = make_random_charges(centers, radii, Nq, phys["charge_radius_fraction"], rng)

    spheres_new = [DielectricSphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N)]
    spheres_old = [CN_Sphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N)]

    acc_rows = []
    for p in tqdm(acfg["p_values"], desc="Accuracy check vs Code-New"):
        p = int(p)
        s_cpu_lu = MultiSphereDHSolver(
            spheres_new, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p,
            device="cpu", solver="lu",
        )
        s_gpu_lu = MultiSphereDHSolver(
            spheres_new, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p,
            device="cuda", solver="lu",
        )
        s_gpu_gm = MultiSphereDHSolver(
            spheres_new, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p,
            device="cuda", solver="gmres", gmres_rtol=1e-11,
        )
        rc = s_cpu_lu.solve_charges(pos, q, lab)
        rgl = s_gpu_lu.solve_charges(pos, q, lab)
        rgg = s_gpu_gm.solve_charges(pos, q, lab)

        Q_g = s_gpu_lu.compute_multipole_moments(pos, q, lab)
        E_keff = float(s_gpu_lu.energies_from_multipoles(Q_g, interaction_only=True))
        K_site = s_gpu_lu.fixed_site_quadratic_matrix(pos, lab, interaction_only=True)
        E_ksite = float(s_gpu_lu.energies_from_fixed_sites(K_site, q))

        cn = MultiSphereSpectralSolver(
            spheres_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p,
            device="cpu",
        )
        sol_cn = cn.solve_charges(pos, q, lab)
        E_reac_cn = float(cn.reaction_energy_kJ_mol(sol_cn, pos, q, lab))
        E_int_cn = float(cn.interaction_reaction_energy_kJ_mol(pos, q, lab, source_maximum_order=p))

        acc_rows.append({
            "p": p,
            "M": s_cpu_lu.M,
            "E_reac_newest_cpu": float(rc.reaction_energy_kJ_mol),
            "E_reac_newest_gpu": float(rgl.reaction_energy_kJ_mol),
            "E_reac_code_new": E_reac_cn,
            "rel_diff_E_reac_vs_code_new": abs(float(rc.reaction_energy_kJ_mol) - E_reac_cn) / max(abs(E_reac_cn), 1e-30),
            "E_int_newest_cpu_lu": float(rc.interaction_energy_kJ_mol),
            "E_int_newest_gpu_lu": float(rgl.interaction_energy_kJ_mol),
            "E_int_newest_gpu_gmres": float(rgg.interaction_energy_kJ_mol),
            "E_int_newest_keff": E_keff,
            "E_int_newest_ksite": E_ksite,
            "E_int_code_new": E_int_cn,
            "rel_diff_E_int_vs_code_new": abs(float(rc.interaction_energy_kJ_mol) - E_int_cn) / max(abs(E_int_cn), 1e-30),
            "rel_diff_cpu_vs_gpu": abs(float(rc.interaction_energy_kJ_mol) - float(rgl.interaction_energy_kJ_mol)) / max(abs(float(rc.interaction_energy_kJ_mol)), 1e-30),
            "gmres_iters_gpu": rgg.iterations,
        })
    write_csv(out_dir / "accuracy_vs_code_new.csv", acc_rows)

    # Two-cluster binding energy comparison: Code-Newest perturbation vs Code-New naive subtraction
    Nc = int(acfg["two_cluster_N_per_cluster"])
    pc = int(acfg["two_cluster_p"])
    cA, rA = make_3d_sphere_cluster(Nc, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    cB, rB = make_3d_sphere_cluster(Nc, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    max_xA = float(np.max(cA[:, 0] + rA))
    min_xB = float(np.min(cB[:, 0] - rB))
    posA, qA, labA = make_random_charges(cA, rA, 4 * Nc, phys["charge_radius_fraction"], rng)
    posB, qB, labB = make_random_charges(cB, rB, 4 * Nc, phys["charge_radius_fraction"], rng)

    tc_rows = []
    for gap in tqdm(acfg["two_cluster_gaps_A"], desc="Two-cluster binding vs Code-New"):
        shift = (max_xA - min_xB) + float(gap)
        cB_s = cB + np.array([shift, 0.0, 0.0])
        posB_s = posB + np.array([shift, 0.0, 0.0])
        c_all = np.vstack([cA, cB_s])
        r_all = np.concatenate([rA, rB])
        pos_all = np.vstack([posA, posB_s])
        q_all = np.concatenate([qA, qB])
        lab_all = np.concatenate([labA, labB + Nc])
        maskA = np.array([True] * Nc + [False] * Nc)
        group_ids = [0] * Nc + [1] * Nc

        sp_new = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), phys["epsilon_in"], f"S{j}") for j in range(2 * Nc)]
        sp_old = [CN_Sphere(tuple(c_all[j]), float(r_all[j]), phys["epsilon_in"], f"S{j}") for j in range(2 * Nc)]
        ch_old = [CN_Charge(tuple(pos_all[k]), float(q_all[k]), int(lab_all[k])) for k in range(pos_all.shape[0])]

        t0 = time.perf_counter()
        s_gpu = MultiSphereDHSolver(
            sp_new, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=pc,
            device="cuda", solver="gmres",
        )
        res_prec = s_gpu.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA, use_preconditioner=True, rtol=1e-12)
        t_newest_gpu = time.perf_counter() - t0
        res_noprec = s_gpu.solve_two_cluster_binding(pos_all, q_all, lab_all, maskA, use_preconditioner=False, rtol=1e-12)

        t1 = time.perf_counter()
        dE_cn, _ = interaction_energy_between_sphere_groups(
            sp_old, ch_old, group_ids,
            epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=pc,
            device="cpu",
        )
        t_code_new = time.perf_counter() - t1

        dE_new = float(res_prec.binding_energy_kJ_mol)
        tc_rows.append({
            "surface_gap_A": float(gap),
            "dE_newest_gpu_kJ_mol": dE_new,
            "dE_code_new_kJ_mol": float(dE_cn),
            "rel_diff_code_new_vs_newest": abs(float(dE_cn) - dE_new) / max(abs(dE_new), 1e-30),
            "gmres_iters_precond": res_prec.iterations,
            "gmres_iters_noprecond": res_noprec.iterations,
            "time_newest_gpu_s": t_newest_gpu,
            "time_code_new_cpu_s": t_code_new,
            "speedup_over_code_new": t_code_new / max(t_newest_gpu, 1e-9),
        })
    write_csv(out_dir / "two_cluster_vs_code_new.csv", tc_rows)
    return {
        "max_E_int_rel_diff_vs_code_new": max(r["rel_diff_E_int_vs_code_new"] for r in acc_rows),
        "max_cpu_gpu_rel_diff": max(r["rel_diff_cpu_vs_gpu"] for r in acc_rows),
        "two_cluster_speedup_median": float(np.median([r["speedup_over_code_new"] for r in tc_rows])),
    }


def _choose_point_batch(n_pts: int, max_pts: int = 32768) -> int:
    return 1 if n_pts >= max_pts else max(1, min(256, max_pts // n_pts))


def _choose_geom_batch(M: int, max_bytes: int, max_B: int = 64) -> int:
    bytes_per_sys = max(3 * M * M * 8, 1)
    if M >= 1200:
        return 1
    if M >= 700:
        return min(4, max(1, max_bytes // bytes_per_sys))
    if M >= 400:
        return min(16, max(1, max_bytes // bytes_per_sys))
    return min(max_B, max(1, max_bytes // bytes_per_sys))


def run_multipoles_benchmarks(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    phys = cfg["physical"]
    tcfg = cfg["timing"]
    mcfg = cfg["multipoles_scaling"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 10)

    N = int(mcfg["fixed_N"])
    p_fix = int(mcfg["fixed_p"])
    centers, radii = make_3d_sphere_cluster(N, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    eps_in = np.full(N, phys["epsilon_in"], dtype=np.float64)
    sp_old = [CN_Sphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N)]
    cn_pfix = MultiSphereSpectralSolver(
        sp_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p_fix, device="cpu",
    )
    centers_g = torch.as_tensor(centers, device="cuda", dtype=torch.float64)
    radii_g = torch.as_tensor(radii, device="cuda", dtype=torch.float64)

    rows_nq = []
    for Nq in tqdm(mcfg["Nq_values"], desc="Multipoles vs Nq"):
        Nq = int(Nq)
        pos, q, lab = make_random_charges(centers, radii, Nq, phys["charge_radius_fraction"], rng)
        B = _choose_point_batch(Nq, 32768)
        pos_b = np.tile(pos, (B, 1))
        q_b = np.tile(q, B)
        lab_b = np.tile(lab, B)
        pos_b_g = torch.as_tensor(pos_b, device="cuda", dtype=torch.float64)
        q_b_g = torch.as_tensor(q_b, device="cuda", dtype=torch.float64)
        lab_b_g = torch.as_tensor(lab_b, device="cuda", dtype=torch.int64)

        t_cpu = min(
            time_callable(lambda: compute_multipole_moments_np(centers, radii, pos, q, lab, p_fix), is_gpu=False, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=tcfg["max_repeats"], target_seconds=tcfg["target_repeat_seconds"]),
            time_callable(lambda: compute_multipole_moments_np(centers, radii, pos_b, q_b, lab_b, p_fix), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B,
        )
        t_gpu = time_callable(lambda: compute_multipole_moments_torch(centers_g, radii_g, pos_b_g, q_b_g, lab_b_g, p_fix), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=tcfg["max_repeats"], target_seconds=tcfg["target_repeat_seconds"]) / B
        t_cn = time_callable(lambda: cn_pfix.source_response_matrix(pos, lab), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"])
        rows_nq.append({"Nq": Nq, "p": p_fix, "batch_B": B, "newest_cpu_s": t_cpu, "newest_gpu_s": t_gpu, "code_new_cpu_s": t_cn})
    write_csv(out_dir / "exp1a_multipoles_vs_Nq.csv", rows_nq)

    Nq_fix = int(mcfg["fixed_Nq"])
    pos, q, lab = make_random_charges(centers, radii, Nq_fix, phys["charge_radius_fraction"], rng)
    B = _choose_point_batch(Nq_fix, 32768)
    pos_b = np.tile(pos, (B, 1))
    q_b = np.tile(q, B)
    lab_b = np.tile(lab, B)
    pos_b_g = torch.as_tensor(pos_b, device="cuda", dtype=torch.float64)
    q_b_g = torch.as_tensor(q_b, device="cuda", dtype=torch.float64)
    lab_b_g = torch.as_tensor(lab_b, device="cuda", dtype=torch.int64)

    rows_p = []
    for p in tqdm(mcfg["p_values"], desc="Multipoles vs p"):
        p = int(p)
        t_cpu = min(
            time_callable(lambda: compute_multipole_moments_np(centers, radii, pos, q, lab, p), is_gpu=False, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=tcfg["max_repeats"], target_seconds=tcfg["target_repeat_seconds"]),
            time_callable(lambda: compute_multipole_moments_np(centers, radii, pos_b, q_b, lab_b, p), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B,
        )
        t_gpu = time_callable(lambda: compute_multipole_moments_torch(centers_g, radii_g, pos_b_g, q_b_g, lab_b_g, p), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=tcfg["max_repeats"], target_seconds=tcfg["target_repeat_seconds"]) / B
        t_cn = float("nan")
        if p <= int(mcfg["code_new_max_p"]):
            cn_p = MultiSphereSpectralSolver(
                sp_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cpu",
            )
            t_cn = time_callable(lambda: cn_p.source_response_matrix(pos, lab), is_gpu=False, warmup=1, min_repeats=3, max_repeats=8, target_seconds=tcfg["target_repeat_seconds"])
        rows_p.append({"p": p, "L": (p + 1) ** 2, "Nq": Nq_fix, "batch_B": B, "newest_cpu_s": t_cpu, "newest_gpu_s": t_gpu, "code_new_cpu_s": t_cn})
    write_csv(out_dir / "exp1b_multipoles_vs_p.csv", rows_p)
    torch.cuda.empty_cache()
    return {
        "slope_Nq_cpu": fit_power_law([r["Nq"] for r in rows_nq], [r["newest_cpu_s"] for r in rows_nq], 6)[0],
        "slope_Nq_gpu": fit_power_law([r["Nq"] for r in rows_nq], [r["newest_gpu_s"] for r in rows_nq], 6)[0],
        "slope_p_cpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["newest_cpu_s"] for r in rows_p], 5)[0],
        "slope_p_gpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["newest_gpu_s"] for r in rows_p], 5)[0],
    }


def run_assembly_benchmarks(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    phys = cfg["physical"]
    tcfg = cfg["timing"]
    acfg = cfg["assembly_scaling"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 20)

    p_fix = int(acfg["fixed_p"])
    gaunt_p = get_real_gaunt_table(p_fix)
    rows_n = []
    for N in tqdm(acfg["N_values"], desc="Assembly vs N"):
        N = int(N)
        centers, radii = make_3d_sphere_cluster(N, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
        eps_in = np.full(N, phys["epsilon_in"], dtype=np.float64)
        loc = local_scattering_coefficients(radii, eps_in, phys["epsilon_out"], phys["kappa_A_inverse"], phys["coulomb_prefactor_kJ_mol_A_e2"], p_fix)
        M = N * gaunt_p.L
        B = _choose_geom_batch(M, int(tcfg["max_batch_bytes"]) // 3, max_B=32)

        c_b_cpu = torch.as_tensor(np.broadcast_to(centers, (B, N, 3)).copy(), dtype=torch.float64)
        rf_cpu = torch.as_tensor(loc["row_fac"], dtype=torch.float64)
        cf_cpu = torch.as_tensor(loc["col_fac"], dtype=torch.float64)
        c_b_gpu = c_b_cpu.to("cuda")
        rf_gpu = rf_cpu.to("cuda")
        cf_gpu = cf_cpu.to("cuda")

        t_cpu = min(
            time_callable(lambda: assemble_translation_matrix_cpu(centers, loc, phys["kappa_A_inverse"], gaunt_p), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]),
            time_callable(lambda: assemble_translation_matrix_torch(c_b_cpu, rf_cpu, cf_cpu, phys["kappa_A_inverse"], gaunt_p), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B,
        )
        t_gpu = time_callable(lambda: assemble_translation_matrix_torch(c_b_gpu, rf_gpu, cf_gpu, phys["kappa_A_inverse"], gaunt_p), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B

        t_cn = float("nan")
        if N <= int(acfg["code_new_max_N"]):
            sp_old = [CN_Sphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N)]
            cn = MultiSphereSpectralSolver(
                sp_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p_fix, device="cpu",
            )
            t_cn = time_callable(lambda: cn._assemble_system(), is_gpu=False, warmup=1, min_repeats=3, max_repeats=6, target_seconds=tcfg["target_repeat_seconds"])
        rows_n.append({"N": N, "p": p_fix, "L": gaunt_p.L, "batch_B": B, "newest_cpu_s": t_cpu, "newest_gpu_s": t_gpu, "code_new_cpu_s": t_cn})
        del c_b_cpu, c_b_gpu, rf_gpu, cf_gpu
    write_csv(out_dir / "exp2a_assembly_vs_N.csv", rows_n)

    N_fix = int(acfg["fixed_N"])
    centers, radii = make_3d_sphere_cluster(N_fix, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    eps_in = np.full(N_fix, phys["epsilon_in"], dtype=np.float64)
    sp_old = [CN_Sphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N_fix)]

    rows_p = []
    for p in tqdm(acfg["p_values"], desc="Assembly vs p"):
        p = int(p)
        gaunt = get_real_gaunt_table(p)
        loc = local_scattering_coefficients(radii, eps_in, phys["epsilon_out"], phys["kappa_A_inverse"], phys["coulomb_prefactor_kJ_mol_A_e2"], p)
        M = N_fix * gaunt.L
        B = _choose_geom_batch(M, int(tcfg["max_batch_bytes"]) // 3, max_B=32)

        c_b_cpu = torch.as_tensor(np.broadcast_to(centers, (B, N_fix, 3)).copy(), dtype=torch.float64)
        rf_cpu = torch.as_tensor(loc["row_fac"], dtype=torch.float64)
        cf_cpu = torch.as_tensor(loc["col_fac"], dtype=torch.float64)
        c_b_gpu = c_b_cpu.to("cuda")
        rf_gpu = rf_cpu.to("cuda")
        cf_gpu = cf_cpu.to("cuda")

        t_cpu = min(
            time_callable(lambda: assemble_translation_matrix_cpu(centers, loc, phys["kappa_A_inverse"], gaunt), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]),
            time_callable(lambda: assemble_translation_matrix_torch(c_b_cpu, rf_cpu, cf_cpu, phys["kappa_A_inverse"], gaunt), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B,
        )
        t_gpu = time_callable(lambda: assemble_translation_matrix_torch(c_b_gpu, rf_gpu, cf_gpu, phys["kappa_A_inverse"], gaunt), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B

        t_cn = float("nan")
        if p <= int(acfg["code_new_max_p"]):
            cn = MultiSphereSpectralSolver(
                sp_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cpu",
            )
            t_cn = time_callable(lambda: cn._assemble_system(), is_gpu=False, warmup=1, min_repeats=3, max_repeats=6, target_seconds=tcfg["target_repeat_seconds"])
        rows_p.append({"p": p, "L": gaunt.L, "N": N_fix, "gaunt_nnz": gaunt.nnz, "batch_B": B, "newest_cpu_s": t_cpu, "newest_gpu_s": t_gpu, "code_new_cpu_s": t_cn})
        del c_b_cpu, c_b_gpu, rf_gpu, cf_gpu
    write_csv(out_dir / "exp2b_assembly_vs_p.csv", rows_p)
    torch.cuda.empty_cache()
    return {
        "slope_N_cpu": fit_power_law([r["N"] for r in rows_n], [r["newest_cpu_s"] for r in rows_n], 5)[0],
        "slope_N_gpu": fit_power_law([r["N"] for r in rows_n], [r["newest_gpu_s"] for r in rows_n], 5)[0],
        "slope_p_cpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["newest_cpu_s"] for r in rows_p], 4)[0],
        "slope_p_gpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["newest_gpu_s"] for r in rows_p], 4)[0],
    }


def _bench_case_a_point(
    centers: np.ndarray,
    radii: np.ndarray,
    p: int,
    phys: dict[str, Any],
    tcfg: dict[str, Any],
    ccfg: dict[str, Any],
    rng: np.random.Generator,
    do_code_new_full: bool,
) -> dict[str, Any]:
    N = centers.shape[0]
    L = (p + 1) ** 2
    M = N * L
    eps_in = np.full(N, phys["epsilon_in"], dtype=np.float64)
    Nq = max(4 * N, 8)
    pos, q, lab = make_random_charges(centers, radii, Nq, phys["charge_radius_fraction"], rng)

    B = _choose_geom_batch(M, int(tcfg["max_batch_bytes"]), max_B=64)
    centers_b = np.broadcast_to(centers, (B, N, 3)).copy()
    pos_b = np.broadcast_to(pos, (B, Nq, 3)).copy()
    q_b = np.broadcast_to(q, (B, Nq)).copy()

    # 1. FULL end-to-end Code-Newest solve_geometry_batch (multipoles + Gaunt T + LU or GMRES + energies)
    t_e2e_lu_cpu = time_callable(
        lambda: solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, lab,
            epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
            maximum_order=p, device="cpu", solver="lu",
        ),
        is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"],
    ) / B
    t_e2e_lu_gpu = time_callable(
        lambda: solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, lab,
            epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
            maximum_order=p, device="cuda", solver="lu",
        ),
        is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"],
    ) / B
    t_e2e_gm_cpu = time_callable(
        lambda: solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, lab,
            epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
            maximum_order=p, device="cpu", solver="gmres",
            gmres_rtol=float(ccfg["gmres_rtol"]), gmres_maxiter=int(ccfg["gmres_maxiter"]),
        ),
        is_gpu=False, warmup=1, min_repeats=3, max_repeats=8, target_seconds=tcfg["target_repeat_seconds"],
    ) / B
    t_e2e_gm_gpu = time_callable(
        lambda: solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, lab,
            epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
            coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
            maximum_order=p, device="cuda", solver="gmres",
            gmres_rtol=float(ccfg["gmres_rtol"]), gmres_maxiter=int(ccfg["gmres_maxiter"]),
        ),
        is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"],
    ) / B

    # 2. Pure solver-only timings (LU vs GMRES vs Code-New 2M LU)
    gaunt = get_real_gaunt_table(p)
    loc = local_scattering_coefficients(radii, eps_in, phys["epsilon_out"], phys["kappa_A_inverse"], phys["coulomb_prefactor_kJ_mol_A_e2"], p)
    T = assemble_translation_matrix_cpu(centers, loc, phys["kappa_A_inverse"], gaunt)
    A = np.eye(M, dtype=np.float64) - loc["sigma_tilde"][:, None] * T
    Q = compute_multipole_moments_np(centers, radii, pos, q, lab, p)
    rhs = loc["tau_tilde"] * loc["s_scale"] * Q

    A_b_cpu = torch.as_tensor(np.broadcast_to(A, (B, M, M)).copy(), dtype=torch.float64)
    rhs_b_cpu = torch.as_tensor(np.broadcast_to(rhs, (B, M)).copy(), dtype=torch.float64)
    A_b_gpu = A_b_cpu.to("cuda")
    rhs_b_gpu = rhs_b_cpu.to("cuda")

    _, gm_iters = gmres_torch_batched(A_b_gpu, rhs_b_gpu, rtol=float(ccfg["gmres_rtol"]), maxiter=int(ccfg["gmres_maxiter"]))
    t_lu_cpu = min(
        time_callable(lambda: linalg.lu_factor(A), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]),
        time_callable(lambda: torch.linalg.lu_factor(A_b_cpu), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B,
    )
    t_lu_gpu = time_callable(lambda: torch.linalg.lu_factor(A_b_gpu), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B
    t_gm_cpu = time_callable(lambda: gmres_torch_batched(A_b_cpu, rhs_b_cpu, rtol=float(ccfg["gmres_rtol"]), maxiter=int(ccfg["gmres_maxiter"])), is_gpu=False, warmup=1, min_repeats=3, max_repeats=8, target_seconds=tcfg["target_repeat_seconds"]) / B
    t_gm_gpu = time_callable(lambda: gmres_torch_batched(A_b_gpu, rhs_b_gpu, rtol=float(ccfg["gmres_rtol"]), maxiter=int(ccfg["gmres_maxiter"])), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B
    del A_b_cpu, rhs_b_cpu, A_b_gpu, rhs_b_gpu

    # 3. Full Code-New end-to-end (when feasible)
    t_cn_full_cpu = float("nan")
    t_cn_full_gpu = float("nan")
    if do_code_new_full:
        sp_old = [CN_Sphere(tuple(centers[j]), float(radii[j]), float(eps_in[j]), f"S{j}") for j in range(N)]

        def run_cn(dev: str) -> float:
            s = MultiSphereSpectralSolver(
                sp_old, epsilon_out=phys["epsilon_out"], kappa_A_inverse=phys["kappa_A_inverse"],
                coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device=dev,
            )
            sol = s.solve_charges(pos, q, lab)
            return float(s.reaction_energy_kJ_mol(sol, pos, q, lab))

        t_cn_full_cpu = time_callable(lambda: run_cn("cpu"), is_gpu=False, warmup=1, min_repeats=3, max_repeats=5, target_seconds=0.05)
        t_cn_full_gpu = time_callable(lambda: run_cn("cuda"), is_gpu=True, warmup=1, min_repeats=3, max_repeats=5, target_seconds=0.05)

    torch.cuda.empty_cache()
    return {
        "N": N,
        "p": p,
        "L": L,
        "M": M,
        "batch_B": B,
        "gmres_iters": gm_iters,
        "e2e_lu_cpu_s": t_e2e_lu_cpu,
        "e2e_lu_gpu_s": t_e2e_lu_gpu,
        "e2e_gmres_cpu_s": t_e2e_gm_cpu,
        "e2e_gmres_gpu_s": t_e2e_gm_gpu,
        "solver_lu_cpu_s": t_lu_cpu,
        "solver_lu_gpu_s": t_lu_gpu,
        "solver_gmres_cpu_s": t_gm_cpu,
        "solver_gmres_gpu_s": t_gm_gpu,
        "code_new_full_cpu_s": t_cn_full_cpu,
        "code_new_full_gpu_s": t_cn_full_gpu,
    }


def run_case_a_benchmarks(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    phys = cfg["physical"]
    tcfg = cfg["timing"]
    ccfg = cfg["case_a_new_geometry"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 30)

    p_fix = int(ccfg["fixed_p"])
    rows_n = []
    for N in tqdm(ccfg["N_values"], desc="Case(a) new-geom vs N"):
        N = int(N)
        centers, radii = make_3d_sphere_cluster(N, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
        rows_n.append(_bench_case_a_point(centers, radii, p_fix, phys, tcfg, ccfg, rng, N <= int(ccfg["code_new_full_max_N"])))
    write_csv(out_dir / "exp3a_case_a_vs_N.csv", rows_n)

    N_fix = int(ccfg["fixed_N"])
    centers_fix, radii_fix = make_3d_sphere_cluster(N_fix, phys["sphere_radius_A"], phys["lattice_spacing_A"], rng)
    rows_p = []
    for p in tqdm(ccfg["p_values"], desc="Case(a) new-geom vs p"):
        p = int(p)
        rows_p.append(_bench_case_a_point(centers_fix, radii_fix, p, phys, tcfg, ccfg, rng, p <= int(ccfg["code_new_full_max_p"])))
    write_csv(out_dir / "exp3b_case_a_vs_p.csv", rows_p)

    return {
        "slope_N_solver_lu_gpu": fit_power_law([r["N"] for r in rows_n], [r["solver_lu_gpu_s"] for r in rows_n], 4)[0],
        "slope_N_solver_gmres_gpu": fit_power_law([r["N"] for r in rows_n], [r["solver_gmres_gpu_s"] for r in rows_n], 5)[0],
        "slope_p_solver_lu_gpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["solver_lu_gpu_s"] for r in rows_p], 4)[0],
        "slope_p_solver_gmres_gpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["solver_gmres_gpu_s"] for r in rows_p], 4)[0],
    }


def _bench_case_b_size(M: int, Nq: int, batches: list[int], tcfg: dict[str, Any], rng: np.random.Generator) -> dict[str, float]:
    A_m = np.eye(M, dtype=np.float64) + (0.1 / math.sqrt(M)) * rng.normal(size=(M, M))
    lu_m_cpu = linalg.lu_factor(A_m)
    Keff_cpu = rng.normal(size=(M, M))
    Ksite_cpu = rng.normal(size=(Nq, Nq))

    A_m_gpu = torch.as_tensor(A_m, device="cuda", dtype=torch.float64)
    lu_m_gpu, piv_m_gpu = torch.linalg.lu_factor(A_m_gpu)
    Keff_gpu = torch.as_tensor(Keff_cpu, device="cuda", dtype=torch.float64)
    Ksite_gpu = torch.as_tensor(Ksite_cpu, device="cuda", dtype=torch.float64)

    do_2m = 2 * M <= 3400
    if do_2m:
        M2 = 2 * M
        A_2m = np.eye(M2, dtype=np.float64) + (0.1 / math.sqrt(M2)) * rng.normal(size=(M2, M2))
        lu_2m_cpu = linalg.lu_factor(A_2m)
        A_2m_gpu = torch.as_tensor(A_2m, device="cuda", dtype=torch.float64)
        lu_2m_gpu, piv_2m_gpu = torch.linalg.lu_factor(A_2m_gpu)
        del A_2m, A_2m_gpu

    best = {
        "lu_M_cpu_s": float("inf"),
        "lu_M_gpu_s": float("inf"),
        "keff_cpu_s": float("inf"),
        "keff_gpu_s": float("inf"),
        "ksite_cpu_s": float("inf"),
        "ksite_gpu_s": float("inf"),
        "code_new_lu_2M_cpu_s": float("inf") if do_2m else float("nan"),
        "code_new_lu_2M_gpu_s": float("inf") if do_2m else float("nan"),
    }
    max_b = int(tcfg["max_batch_bytes"]) // 4
    for B in batches:
        B = int(B)
        if B * M * 8 > max_b:
            continue
        rhs_cpu = rng.normal(size=(M, B))
        Q_cpu = rng.normal(size=(B, M))
        q_cpu = rng.normal(size=(B, Nq))
        rhs_gpu = torch.as_tensor(rhs_cpu, device="cuda", dtype=torch.float64)
        Q_gpu = torch.as_tensor(Q_cpu, device="cuda", dtype=torch.float64)
        q_gpu = torch.as_tensor(q_cpu, device="cuda", dtype=torch.float64)

        best["lu_M_cpu_s"] = min(best["lu_M_cpu_s"], time_callable(lambda: linalg.lu_solve(lu_m_cpu, rhs_cpu), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B)
        best["lu_M_gpu_s"] = min(best["lu_M_gpu_s"], time_callable(lambda: torch.linalg.lu_solve(lu_m_gpu, piv_m_gpu, rhs_gpu), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B)
        best["keff_cpu_s"] = min(best["keff_cpu_s"], time_callable(lambda: np.sum((Q_cpu @ Keff_cpu) * Q_cpu, axis=1), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B)
        best["keff_gpu_s"] = min(best["keff_gpu_s"], time_callable(lambda: torch.sum((Q_gpu @ Keff_gpu) * Q_gpu, dim=1), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B)
        best["ksite_cpu_s"] = min(best["ksite_cpu_s"], time_callable(lambda: np.sum((q_cpu @ Ksite_cpu) * q_cpu, axis=1), is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B)
        best["ksite_gpu_s"] = min(best["ksite_gpu_s"], time_callable(lambda: torch.sum((q_gpu @ Ksite_gpu) * q_gpu, dim=1), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B)

        if do_2m and B * (2 * M) * 8 <= max_b:
            rhs2_cpu = rng.normal(size=(2 * M, B))
            rhs2_gpu = torch.as_tensor(rhs2_cpu, device="cuda", dtype=torch.float64)
            best["code_new_lu_2M_cpu_s"] = min(best["code_new_lu_2M_cpu_s"], time_callable(lambda: linalg.lu_solve(lu_2m_cpu, rhs2_cpu), is_gpu=False, warmup=1, min_repeats=3, max_repeats=10, target_seconds=tcfg["target_repeat_seconds"]) / B)
            best["code_new_lu_2M_gpu_s"] = min(best["code_new_lu_2M_gpu_s"], time_callable(lambda: torch.linalg.lu_solve(lu_2m_gpu, piv_2m_gpu, rhs2_gpu), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B)
            del rhs2_cpu, rhs2_gpu
        del rhs_cpu, Q_cpu, q_cpu, rhs_gpu, Q_gpu, q_gpu

    del A_m, A_m_gpu, lu_m_gpu, piv_m_gpu, Keff_gpu, Ksite_gpu
    if do_2m:
        del lu_2m_gpu, piv_2m_gpu
    torch.cuda.empty_cache()
    return best


def run_case_b_benchmarks(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    tcfg = cfg["timing"]
    bcfg = cfg["case_b_fixed_geometry"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 40)
    batches = [int(b) for b in bcfg["rhs_batch_sizes"]]
    cps = int(bcfg["charges_per_sphere"])

    p_fix = int(bcfg["fixed_p"])
    L_fix = (p_fix + 1) ** 2
    rows_n = []
    for N in tqdm(bcfg["N_values"], desc="Case(b) fixed-geom vs N"):
        N = int(N)
        rows_n.append({"N": N, "p": p_fix, "L": L_fix, "M": N * L_fix, "Nq": N * cps, **_bench_case_b_size(N * L_fix, N * cps, batches, tcfg, rng)})
    write_csv(out_dir / "exp4a_case_b_vs_N.csv", rows_n)

    N_fix = int(bcfg["fixed_N"])
    Nq_fix = N_fix * cps
    rows_p = []
    for p in tqdm(bcfg["p_values"], desc="Case(b) fixed-geom vs p"):
        p = int(p)
        L = (p + 1) ** 2
        rows_p.append({"N": N_fix, "p": p, "L": L, "M": N_fix * L, "Nq": Nq_fix, **_bench_case_b_size(N_fix * L, Nq_fix, batches, tcfg, rng)})
    write_csv(out_dir / "exp4b_case_b_vs_p.csv", rows_p)
    return {
        "slope_N_keff_gpu": fit_power_law([r["N"] for r in rows_n], [r["keff_gpu_s"] for r in rows_n], 5)[0],
        "slope_p_keff_gpu": fit_power_law([r["p"] + 1 for r in rows_p], [r["keff_gpu_s"] for r in rows_p], 4)[0],
    }


def run_yukawa_cutoff_benchmarks(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    phys = cfg["physical"]
    tcfg = cfg["timing"]
    ycfg = cfg["yukawa_cutoff"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 50)

    p = int(ycfg["p"])
    kappa = float(ycfg["kappa_A_inverse"])
    r_cut = float(ycfg["cutoff_center_distance_A"])
    B = int(ycfg["rhs_batch_size"])

    rows = []
    for N in tqdm(ycfg["N_values"], desc="Yukawa cutoff vs N"):
        N = int(N)
        centers, radii = make_3d_sphere_cluster(N, float(ycfg["sphere_radius_A"]), float(ycfg["lattice_spacing_A"]), rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), phys["epsilon_in"], f"S{j}") for j in range(N)]

        s_d_cpu = MultiSphereDHSolver(spheres, epsilon_out=phys["epsilon_out"], kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cpu", solver="gmres")
        s_c_cpu = MultiSphereDHSolver(spheres, epsilon_out=phys["epsilon_out"], kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cpu", solver="gmres", cutoff_distance_A=r_cut)
        s_d_gpu = MultiSphereDHSolver(spheres, epsilon_out=phys["epsilon_out"], kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cuda", solver="gmres")
        s_c_gpu = MultiSphereDHSolver(spheres, epsilon_out=phys["epsilon_out"], kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"], maximum_order=p, device="cuda", solver="gmres", cutoff_distance_A=r_cut)

        M = s_d_cpu.M
        V_cpu = rng.normal(size=(M, B))
        V_gpu = torch.as_tensor(V_cpu, device="cuda", dtype=torch.float64)
        v1 = V_cpu[:, 0]
        rel_err = float(np.linalg.norm(s_d_cpu.T_cpu @ v1 - s_c_cpu.T_cpu @ v1) / max(np.linalg.norm(s_d_cpu.T_cpu @ v1), 1e-30))

        t_d_cpu = time_callable(lambda: s_d_cpu.T_cpu @ V_cpu, is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B
        t_c_cpu = time_callable(lambda: s_c_cpu.T_cpu @ V_cpu, is_gpu=False, warmup=1, min_repeats=tcfg["min_repeats"], max_repeats=15, target_seconds=tcfg["target_repeat_seconds"]) / B
        t_d_gpu = time_callable(lambda: s_d_gpu.T_gpu @ V_gpu, is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B
        t_c_gpu = time_callable(lambda: torch.sparse.mm(s_c_gpu.T_gpu, V_gpu), is_gpu=True, warmup=tcfg["warmup_runs"], min_repeats=tcfg["min_repeats"], max_repeats=20, target_seconds=tcfg["target_repeat_seconds"]) / B

        rows.append({
            "N": N,
            "M": M,
            "p": p,
            "cutoff_rel_err": rel_err,
            "dense_cpu_s": t_d_cpu,
            "cutoff_cpu_s": t_c_cpu,
            "dense_gpu_s": t_d_gpu,
            "cutoff_gpu_s": t_c_gpu,
            "asm_dense_gpu_s": s_d_gpu.assembly_seconds,
            "asm_cutoff_gpu_s": s_c_gpu.assembly_seconds,
        })
        del s_d_cpu, s_c_cpu, s_d_gpu, s_c_gpu, V_cpu, V_gpu
        torch.cuda.empty_cache()

    write_csv(out_dir / "exp5_yukawa_cutoff.csv", rows)
    return {
        "slope_dense_gpu": fit_power_law([r["N"] for r in rows], [r["dense_gpu_s"] for r in rows], 4)[0],
        "slope_cutoff_gpu": fit_power_law([r["N"] for r in rows], [r["cutoff_gpu_s"] for r in rows], 4)[0],
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GAREY benchmark run; no silent CPU fallback!")

    cfg = json.loads((PROJECT_ROOT / "config_spectral.json").read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{cfg['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    print(f"Code-Newest validation & benchmark -> {out_dir}")
    print(f"CPU threads: {os.cpu_count()}, GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.perf_counter()
    test_summary = run_unit_tests()
    summary = {
        "unit_tests": test_summary,
        "accuracy": run_accuracy_comparison(cfg, out_dir),
        "multipoles": run_multipoles_benchmarks(cfg, out_dir),
        "assembly": run_assembly_benchmarks(cfg, out_dir),
        "case_a": run_case_a_benchmarks(cfg, out_dir),
        "case_b": run_case_b_benchmarks(cfg, out_dir),
        "yukawa_cutoff": run_yukawa_cutoff_benchmarks(cfg, out_dir),
        "total_wall_seconds": time.perf_counter() - t0,
        "peak_rss_GB": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3),
        "peak_cuda_allocated_GB": torch.cuda.max_memory_allocated() / (1024 ** 3),
    }

    payload = {
        "created_at_local": datetime.now().astimezone().isoformat(),
        "config": cfg,
        "environment": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
        },
        "summary": summary,
    }
    (out_dir / "parameters.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCOMPLETE in {summary['total_wall_seconds']:.1f} s! Peak RSS={summary['peak_rss_GB']:.2f} GB")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
