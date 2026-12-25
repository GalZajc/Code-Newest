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
from scipy import linalg

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch with CUDA is required on GAREY") from exc

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.gaunt import get_real_gaunt_table, real_spherical_harmonics_torch
from src.geometry import DielectricSphere, make_3d_sphere_cluster, make_random_charges
from src.multisphere_dh import (
    MultiSphereDHSolver,
    assemble_translation_matrix_cpu,
    assemble_translation_matrix_torch,
    local_scattering_coefficients,
    solve_geometry_batch,
)


PARAMS = {
    "experiment_name": "fp32_and_gpu_opt_benchmark",
    "random_seed": 20261218,
    "epsilon_in": 4.0,
    "epsilon_out": 78.54,
    "kappa_A_inverse": 0.125,
    "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    "sphere_radius_A": 3.5,
    "lattice_spacing_A": 10.0,
    "charge_radius_fraction": 0.65,
    "accuracy_orders": [2, 4, 6, 8, 10, 12],
    "accuracy_N_list": [4, 16, 48],
    "two_cluster_gaps_A": [1.0, 4.0, 15.0, 60.0, 90.0],
    "case_a_configs": [
        {"N": 8, "p": 4, "B": 64},
        {"N": 16, "p": 4, "B": 32},
        {"N": 32, "p": 4, "B": 16},
        {"N": 64, "p": 4, "B": 8},
        {"N": 8, "p": 8, "B": 16},
        {"N": 8, "p": 12, "B": 8},
    ],
    "case_b_configs": [
        {"N": 8, "p": 4, "B": 4096},
        {"N": 32, "p": 4, "B": 2048},
        {"N": 64, "p": 4, "B": 2048},
    ],
}


def tm(fn: Callable[[], Any], *, is_gpu: bool, warmup: int = 2, min_reps: int = 5, target_s: float = 0.08) -> float:
    for _ in range(warmup):
        fn()
    if is_gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if is_gpu:
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-7)
    reps = max(min_reps, min(25, int(math.ceil(target_s / dt))))
    ts = [dt]
    for _ in range(reps - 1):
        t0 = time.perf_counter()
        fn()
        if is_gpu:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required on GAREY!")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{PARAMS['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Run ALL 8 unit tests (including CUDA FP64 & FP32!)
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    res_ut = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res_ut.wasSuccessful():
        raise RuntimeError("Unit tests failed on GAREY!")

    rng = np.random.default_rng(PARAMS["random_seed"])
    eps_out = PARAMS["epsilon_out"]
    kappa = PARAMS["kappa_A_inverse"]
    coul = PARAMS["coulomb_prefactor_kJ_mol_A_e2"]

    # 2. Check assembly & Y_lm optimization (FP64 & FP32, sparse vs dense Gaunt)
    asm_rows = []
    for N, p in [(8, 12), (48, 5), (24, 4), (64, 4)]:
        c, r = make_3d_sphere_cluster(N, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
        g = get_real_gaunt_table(p)
        loc = local_scattering_coefficients(r, np.full(N, PARAMS["epsilon_in"]), eps_out, kappa, coul, p)
        jj, kk = np.nonzero(~np.eye(N, dtype=bool))
        dv64 = torch.tensor(c[jj] - c[kk], device="cuda", dtype=torch.float64)
        dv32 = dv64.float()
        c64 = torch.tensor(c, device="cuda", dtype=torch.float64)
        rf64 = torch.tensor(loc["row_fac"], device="cuda", dtype=torch.float64)
        cf64 = torch.tensor(loc["col_fac"], device="cuda", dtype=torch.float64)
        c32, rf32, cf32 = c64.float(), rf64.float(), cf64.float()

        t_y64 = tm(lambda: real_spherical_harmonics_torch(dv64, 2 * p), is_gpu=True) * 1e3
        t_y32 = tm(lambda: real_spherical_harmonics_torch(dv32, 2 * p), is_gpu=True) * 1e3
        t_cpu64 = tm(lambda: assemble_translation_matrix_cpu(c, loc, kappa, g, dtype=np.float64), is_gpu=False) * 1e3
        t_gpu64_sp = tm(lambda: assemble_translation_matrix_torch(c64, rf64, cf64, kappa, g, gaunt_mode="sparse"), is_gpu=True) * 1e3
        t_gpu32_sp = tm(lambda: assemble_translation_matrix_torch(c32, rf32, cf32, kappa, g, gaunt_mode="sparse"), is_gpu=True) * 1e3
        t_gpu32_dn = tm(lambda: assemble_translation_matrix_torch(c32, rf32, cf32, kappa, g, gaunt_mode="dense"), is_gpu=True) * 1e3 if p <= 8 else float("nan")
        t_gpu32_auto = tm(lambda: assemble_translation_matrix_torch(c32, rf32, cf32, kappa, g, gaunt_mode="auto"), is_gpu=True) * 1e3

        # Verify T accuracy FP32 vs FP64
        T64 = assemble_translation_matrix_torch(c64, rf64, cf64, kappa, g, gaunt_mode="sparse")
        T32 = assemble_translation_matrix_torch(c32, rf32, cf32, kappa, g, gaunt_mode="auto")
        rel_T_err = float(torch.linalg.norm(T32.double() - T64) / torch.linalg.norm(T64))
        asm_rows.append({
            "N": N, "p": p, "M": N * (p + 1) ** 2,
            "Y2p_gpu64_ms": t_y64, "Y2p_gpu32_ms": t_y32,
            "asm_cpu64_ms": t_cpu64, "asm_gpu64_ms": t_gpu64_sp,
            "asm_gpu32_sparse_ms": t_gpu32_sp, "asm_gpu32_dense_ms": t_gpu32_dn,
            "asm_gpu32_auto_ms": t_gpu32_auto, "T_fp32_rel_err": rel_T_err,
        })
    write_csv(out_dir / "assembly_opt.csv", asm_rows)

    # 3. Accuracy of FP32 vs FP64 across p = 2..12 and N = 4, 16, 48
    acc_rows = []
    c8, r8 = make_3d_sphere_cluster(8, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
    sp8 = [DielectricSphere(tuple(c8[j]), float(r8[j]), PARAMS["epsilon_in"]) for j in range(8)]
    pos8, q8, lab8 = make_random_charges(c8, r8, 32, PARAMS["charge_radius_fraction"], rng)
    for p in PARAMS["accuracy_orders"]:
        s64 = MultiSphereDHSolver(sp8, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cuda", dtype="float64", solver="lu")
        s32_lu = MultiSphereDHSolver(sp8, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cuda", dtype="float32", solver="lu")
        s32_gm = MultiSphereDHSolver(sp8, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cuda", dtype="float32", solver="gmres")
        r64 = s64.solve_charges(pos8, q8, lab8)
        r32l = s32_lu.solve_charges(pos8, q8, lab8)
        r32g = s32_gm.solve_charges(pos8, q8, lab8)
        acc_rows.append({
            "case": f"N=8,p={p}", "N": 8, "p": p, "M": s64.M,
            "E_reac_fp64": float(r64.reaction_energy_kJ_mol),
            "E_int_fp64": float(r64.interaction_energy_kJ_mol),
            "rel_err_E_reac_fp32_lu": abs(float(r32l.reaction_energy_kJ_mol) - float(r64.reaction_energy_kJ_mol)) / abs(float(r64.reaction_energy_kJ_mol)),
            "rel_err_E_int_fp32_lu": abs(float(r32l.interaction_energy_kJ_mol) - float(r64.interaction_energy_kJ_mol)) / abs(float(r64.interaction_energy_kJ_mol)),
            "rel_err_E_int_fp32_gmres": abs(float(r32g.interaction_energy_kJ_mol) - float(r64.interaction_energy_kJ_mol)) / abs(float(r64.interaction_energy_kJ_mol)),
            "gmres_iters_fp32": r32g.iterations,
        })
    for N in PARAMS["accuracy_N_list"]:
        cN, rN = make_3d_sphere_cluster(N, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
        spN = [DielectricSphere(tuple(cN[j]), float(rN[j]), PARAMS["epsilon_in"]) for j in range(N)]
        posN, qN, labN = make_random_charges(cN, rN, 4 * N, PARAMS["charge_radius_fraction"], rng)
        s64 = MultiSphereDHSolver(spN, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=4, device="cuda", dtype="float64", solver="lu")
        s32_lu = MultiSphereDHSolver(spN, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=4, device="cuda", dtype="float32", solver="lu")
        s32_gm = MultiSphereDHSolver(spN, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=4, device="cuda", dtype="float32", solver="gmres")
        r64 = s64.solve_charges(posN, qN, labN)
        r32l = s32_lu.solve_charges(posN, qN, labN)
        r32g = s32_gm.solve_charges(posN, qN, labN)
        acc_rows.append({
            "case": f"N={N},p=4", "N": N, "p": 4, "M": s64.M,
            "E_reac_fp64": float(r64.reaction_energy_kJ_mol),
            "E_int_fp64": float(r64.interaction_energy_kJ_mol),
            "rel_err_E_reac_fp32_lu": abs(float(r32l.reaction_energy_kJ_mol) - float(r64.reaction_energy_kJ_mol)) / abs(float(r64.reaction_energy_kJ_mol)),
            "rel_err_E_int_fp32_lu": abs(float(r32l.interaction_energy_kJ_mol) - float(r64.interaction_energy_kJ_mol)) / abs(float(r64.interaction_energy_kJ_mol)),
            "rel_err_E_int_fp32_gmres": abs(float(r32g.interaction_energy_kJ_mol) - float(r64.interaction_energy_kJ_mol)) / abs(float(r64.interaction_energy_kJ_mol)),
            "gmres_iters_fp32": r32g.iterations,
        })
    write_csv(out_dir / "fp32_accuracy.csv", acc_rows)

    # Two-cluster FP32 vs FP64 accuracy up to 90 A
    cA, rA = make_3d_sphere_cluster(4, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
    cB, rB = make_3d_sphere_cluster(4, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
    posA, qA, labA = make_random_charges(cA, rA, 16, PARAMS["charge_radius_fraction"], rng)
    posB, qB, labB = make_random_charges(cB, rB, 16, PARAMS["charge_radius_fraction"], rng)
    max_xA, min_xB = float(np.max(cA[:, 0] + rA)), float(np.min(cB[:, 0] - rB))
    tc_rows = []
    for gap in PARAMS["two_cluster_gaps_A"]:
        sh = (max_xA - min_xB) + float(gap)
        c_all = np.vstack([cA, cB + np.array([sh, 0.0, 0.0])])
        r_all = np.concatenate([rA, rB])
        p_all = np.vstack([posA, posB + np.array([sh, 0.0, 0.0])])
        q_all = np.concatenate([qA, qB])
        l_all = np.concatenate([labA, labB + 4])
        mA = np.array([True] * 4 + [False] * 4)
        sp_all = [DielectricSphere(tuple(c_all[j]), float(r_all[j]), PARAMS["epsilon_in"]) for j in range(8)]
        s64 = MultiSphereDHSolver(sp_all, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=4, device="cuda", dtype="float64", solver="gmres")
        s32 = MultiSphereDHSolver(sp_all, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=4, device="cuda", dtype="float32", solver="gmres")
        b64 = s64.solve_two_cluster_binding(p_all, q_all, l_all, mA)
        b32 = s32.solve_two_cluster_binding(p_all, q_all, l_all, mA)
        e64, e32 = float(b64.binding_energy_kJ_mol), float(b32.binding_energy_kJ_mol)
        tc_rows.append({
            "gap_A": gap, "dE_fp64": e64, "dE_fp32": e32,
            "rel_err_fp32": abs(e32 - e64) / max(abs(e64), 1e-30),
            "iters_fp64": b64.iterations, "iters_fp32": b32.iterations,
        })
    write_csv(out_dir / "two_cluster_fp32_accuracy.csv", tc_rows)

    # 4. Case (a) End-to-End solve_geometry_batch speed: CPU64, CPU32, GPU64, GPU32 (LU & GMRES)
    ca_rows = []
    for cfg_a in PARAMS["case_a_configs"]:
        N, p, B = int(cfg_a["N"]), int(cfg_a["p"]), int(cfg_a["B"])
        M = N * (p + 1) ** 2
        c, r = make_3d_sphere_cluster(N, PARAMS["sphere_radius_A"], PARAMS["lattice_spacing_A"], rng)
        eps_in = np.full(N, PARAMS["epsilon_in"])
        pos, q, lab = make_random_charges(c, r, 4 * N, PARAMS["charge_radius_fraction"], rng)
        cb = np.broadcast_to(c, (B, N, 3)).copy()
        pb = np.broadcast_to(pos, (B, 4 * N, 3)).copy()
        qb = np.broadcast_to(q, (B, 4 * N)).copy()
        B32 = min(B * 2, 128) if M <= 800 else min(B * 2, 16)
        cb32 = np.broadcast_to(c, (B32, N, 3)).copy()
        pb32 = np.broadcast_to(pos, (B32, 4 * N, 3)).copy()
        qb32 = np.broadcast_to(q, (B32, 4 * N)).copy()

        row = {"N": N, "p": p, "M": M, "B_fp64": B, "B_fp32": B32}
        for solver in ("lu", "gmres"):
            t_c64 = tm(lambda: solve_geometry_batch(cb, r, eps_in, pb, qb, lab, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cpu", dtype="float64", solver=solver), is_gpu=False, warmup=1, min_reps=3) / B * 1e3
            t_c32 = tm(lambda: solve_geometry_batch(cb32, r, eps_in, pb32, qb32, lab, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cpu", dtype="float32", solver=solver), is_gpu=False, warmup=1, min_reps=3) / B32 * 1e3
            t_g64 = tm(lambda: solve_geometry_batch(cb, r, eps_in, pb, qb, lab, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cuda", dtype="float64", solver=solver), is_gpu=True) / B * 1e3
            t_g32 = tm(lambda: solve_geometry_batch(cb32, r, eps_in, pb32, qb32, lab, epsilon_out=eps_out, kappa_A_inverse=kappa, coulomb_prefactor_kJ_mol_A_e2=coul, maximum_order=p, device="cuda", dtype="float32", solver=solver), is_gpu=True) / B32 * 1e3
            row[f"{solver}_cpu64_ms"] = t_c64
            row[f"{solver}_cpu32_ms"] = t_c32
            row[f"{solver}_gpu64_ms"] = t_g64
            row[f"{solver}_gpu32_ms"] = t_g32
            row[f"{solver}_gpu32_vs_cpu64"] = t_c64 / t_g32
            row[f"{solver}_gpu32_vs_gpu64"] = t_g64 / t_g32
        ca_rows.append(row)
        torch.cuda.empty_cache()
    write_csv(out_dir / "case_a_fp32_vs_fp64.csv", ca_rows)

    # 5. Case (b) Fixed geometry: K_eff & LU-solve FP64 vs FP32 on CPU & GPU
    cb_rows = []
    for cfg_b in PARAMS["case_b_configs"]:
        N, p, B = int(cfg_b["N"]), int(cfg_b["p"]), int(cfg_b["B"])
        M = N * (p + 1) ** 2
        K64c = rng.normal(size=(M, M))
        K32c = K64c.astype(np.float32)
        Q64c = rng.normal(size=(B, M))
        Q32c = Q64c.astype(np.float32)
        K64g = torch.as_tensor(K64c, device="cuda", dtype=torch.float64)
        K32g = torch.as_tensor(K32c, device="cuda", dtype=torch.float32)
        Q64g = torch.as_tensor(Q64c, device="cuda", dtype=torch.float64)
        Q32g = torch.as_tensor(Q32c, device="cuda", dtype=torch.float32)

        A64c = np.eye(M) + (0.1 / math.sqrt(M)) * rng.normal(size=(M, M))
        A32c = A64c.astype(np.float32)
        lu64c = linalg.lu_factor(A64c)
        lu32c = linalg.lu_factor(A32c)
        lu64g, p64g = torch.linalg.lu_factor(torch.as_tensor(A64c, device="cuda", dtype=torch.float64))
        lu32g, p32g = torch.linalg.lu_factor(torch.as_tensor(A32c, device="cuda", dtype=torch.float32))
        R64c = Q64c.T.copy()
        R32c = Q32c.T.copy()
        R64g = Q64g.T.contiguous()
        R32g = Q32g.T.contiguous()

        t_kf_c64 = tm(lambda: np.sum((Q64c @ K64c) * Q64c, axis=1), is_gpu=False) / B * 1e6
        t_kf_c32 = tm(lambda: np.sum((Q32c @ K32c) * Q32c, axis=1), is_gpu=False) / B * 1e6
        t_kf_g64 = tm(lambda: torch.sum((Q64g @ K64g) * Q64g, dim=1), is_gpu=True) / B * 1e6
        t_kf_g32 = tm(lambda: torch.sum((Q32g @ K32g) * Q32g, dim=1), is_gpu=True) / B * 1e6
        t_lu_c64 = tm(lambda: linalg.lu_solve(lu64c, R64c), is_gpu=False) / B * 1e6
        t_lu_c32 = tm(lambda: linalg.lu_solve(lu32c, R32c), is_gpu=False) / B * 1e6
        t_lu_g64 = tm(lambda: torch.linalg.lu_solve(lu64g, p64g, R64g), is_gpu=True) / B * 1e6
        t_lu_g32 = tm(lambda: torch.linalg.lu_solve(lu32g, p32g, R32g), is_gpu=True) / B * 1e6
        cb_rows.append({
            "N": N, "p": p, "M": M, "B": B,
            "keff_cpu64_us": t_kf_c64, "keff_cpu32_us": t_kf_c32,
            "keff_gpu64_us": t_kf_g64, "keff_gpu32_us": t_kf_g32,
            "keff_gpu32_vs_cpu64": t_kf_c64 / t_kf_g32,
            "keff_gpu32_vs_gpu64": t_kf_g64 / t_kf_g32,
            "lusolve_cpu64_us": t_lu_c64, "lusolve_cpu32_us": t_lu_c32,
            "lusolve_gpu64_us": t_lu_g64, "lusolve_gpu32_us": t_lu_g32,
            "lusolve_gpu32_vs_cpu64": t_lu_c64 / t_lu_g32,
        })
        torch.cuda.empty_cache()
    write_csv(out_dir / "case_b_fp32_vs_fp64.csv", cb_rows)

    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "params": PARAMS,
        "environment": {
            "hostname": platform.node(),
            "cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "peak_rss_GB": psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3),
        },
        "unit_tests_run": res_ut.testsRun,
    }
    (out_dir / "parameters.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print clean summary tables
    print("\n=== 1. ASSEMBLY & Y_lm OPTIMIZATION (ms) ===")
    for r in asm_rows:
        print(f"N={r['N']:2d},p={r['p']:2d} (M={r['M']:4d}): Y2p_g64={r['Y2p_gpu64_ms']:5.2f} Y2p_g32={r['Y2p_gpu32_ms']:5.2f} | asm_c64={r['asm_cpu64_ms']:6.2f} asm_g64={r['asm_gpu64_ms']:5.2f} asm_g32_sp={r['asm_gpu32_sparse_ms']:5.2f} asm_g32_dn={r['asm_gpu32_dense_ms']:5.2f} asm_g32_auto={r['asm_gpu32_auto_ms']:5.2f} | relErrT={r['T_fp32_rel_err']:.2e}")

    print("\n=== 2. FP32 vs FP64 ACCURACY ===")
    for r in acc_rows:
        print(f"{r['case']:10s} (M={r['M']:4d}): relErr_Ereac={r['rel_err_E_reac_fp32_lu']:.2e} relErr_Eint_LU={r['rel_err_E_int_fp32_lu']:.2e} relErr_Eint_GMRES={r['rel_err_E_int_fp32_gmres']:.2e} (it={r['gmres_iters_fp32']})")
    print("Two-cluster FP32 vs FP64:")
    for r in tc_rows:
        print(f"  gap={r['gap_A']:4.1f} A: dE64={r['dE_fp64']:+.4e} relErr32={r['rel_err_fp32']:.2e} it64={r['iters_fp64']} it32={r['iters_fp32']}")

    print("\n=== 3. CASE (a) END-TO-END solve_geometry_batch (ms/geom) ===")
    for r in ca_rows:
        print(f"N={r['N']:2d},p={r['p']:2d} (M={r['M']:4d}): LU [c64={r['lu_cpu64_ms']:6.2f} c32={r['lu_cpu32_ms']:6.2f} g64={r['lu_gpu64_ms']:6.2f} g32={r['lu_gpu32_ms']:5.2f} ({r['lu_gpu32_vs_cpu64']:4.1f}x)] | GMRES [c64={r['gmres_cpu64_ms']:6.2f} c32={r['gmres_cpu32_ms']:6.2f} g64={r['gmres_gpu64_ms']:6.2f} g32={r['gmres_gpu32_ms']:5.2f} ({r['gmres_gpu32_vs_cpu64']:4.1f}x vs c64, {r['gmres_gpu32_vs_gpu64']:4.1f}x vs g64)]")

    print("\n=== 4. CASE (b) FIXED GEOMETRY (us/eval, batched) ===")
    for r in cb_rows:
        print(f"N={r['N']:2d},p={r['p']:2d} (M={r['M']:4d}): Keff [c64={r['keff_cpu64_us']:5.2f} c32={r['keff_cpu32_us']:5.2f} g64={r['keff_gpu64_us']:5.2f} g32={r['keff_gpu32_us']:5.3f} ({r['keff_gpu32_vs_cpu64']:5.1f}x vs c64, {r['keff_gpu32_vs_gpu64']:4.1f}x vs g64)] | LU-solve [c64={r['lusolve_cpu64_us']:5.2f} g64={r['lusolve_gpu64_us']:5.2f} g32={r['lusolve_gpu32_us']:5.2f} ({r['lusolve_gpu32_vs_cpu64']:4.1f}x)]")


if __name__ == "__main__":
    main()
