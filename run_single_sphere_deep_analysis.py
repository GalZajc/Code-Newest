"""Deep Single-Sphere Charge-Optimization Analysis (Code-Newest Exact Spectral Engine).

Runs a comprehensive 6-part numerical investigation on GAREY (parallel multi-core CPU):
  1. Coordinate rescaling & exact 23x23 Hessian spectrum (condition number, Adam & L-BFGS speed).
  2. Local basin stability, characteristic basin radius r_50 (S=30 vs S=120 orientations),
     and rough estimation of total local minima count (23D volume bound + 80-start empirical census).
  3. 2D & 1D landscape slices (full feasible random slice, stiffest-vs-softest Hessian canyon slice,
     global-to-spurious-local-minimum double-well barrier slice).
  4. Fixed vs free net total charge (homodimer q -> -q sign-flip symmetry & convergence).
  5. Detailed optimization trajectory trace + head-to-head comparison of 5 global optimization
     algorithms (Multi-start L-BFGS, Multi-start Adam+L-BFGS, Basin-Hopping w/ exact grad,
     Differential Evolution + L-BFGS, Dual Annealing + L-BFGS).
  6. Charge compression hierarchy n = 6 -> 1 (backward elimination vs best global starts) on
     well-determined S=120 training + S=192 validation sets + orientational PMF curves W(d).
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.single_sphere_fit import (
    ChargeModel,
    assignment_metrics,
    boltzmann_weights,
    energy_error_statistics,
    fit_local_model,
    perturb_exact_model,
    positions_to_raw,
    random_charge_model,
)
from src.single_sphere_pair import (
    OrientationDataset,
    SingleSpherePairSpectralEngine,
    make_orientation_dataset,
)

CONFIG: dict[str, Any] = {
    "experiment_name": "single_sphere_deep_analysis",
    "random_seed": 20260728,
    "physical": {
        "sphere_radius_A": 5.5,
        "epsilon_in": 4.0,
        "epsilon_out": 78.54,
        "kappa_A_inverse": 0.125,
        "coulomb_prefactor_kJ_mol_A_e2": 1389.35457644382,
    },
    "spectral_order_p": 8,  # high multipole order for charges near 0.97 R at gap 1 A
    "reference_charges": [
        {"q_e": -0.5944838833023105, "position_A": [-0.36353689368810305, 4.445507481447072, -2.7390782996222995]},
        {"q_e": 0.4513568525119551,  "position_A": [1.2702162079947117, 2.1356504644412504, 1.7859473356271005]},
        {"q_e": 0.9554735294695604,  "position_A": [-0.2611783419699518, -3.935473768844549, -3.5993264657658814]},
        {"q_e": -0.7798794005237688, "position_A": [-1.0453561761531467, 0.6052650163748824, 2.630670539105741]},
        {"q_e": 0.997245293903682,   "position_A": [-1.55961835438563, 3.6364225189632595, -0.13927502136717262]},
        {"q_e": -0.9395989629719212, "position_A": [3.1543192596309937, 1.2749717971958292, -0.89547430774538]},
    ],
    "distances_A": [12.0, 15.0, 20.0],
    "orientations_small_per_d": 10,   # S = 30 (like Code-New)
    "orientations_train_per_d": 40,   # S = 120 (well-determined: 5x parameters!)
    "orientations_val_per_d": 64,     # S = 192 untouched validation poses
    "pmf_distances_A": [11.5, 12.0, 12.5, 13.0, 14.0, 15.0, 16.5, 18.0, 20.0, 22.5, 25.0],
    "pmf_orientations_per_d": 256,
    "temperature_K": 298.15,
    "weight_floor": 0.02,
    "position_radius_fraction": 0.985,
    "basin_sigmas": [0.001, 0.003, 0.007, 0.015, 0.03, 0.06, 0.10, 0.16, 0.25],
    "basin_reps_per_sigma": 16,
    "census_starts_n6": 60,
    "census_starts_n4": 32,
    "census_starts_n3": 32,
    "success_pos_rms_A": 0.08,
    "success_q_rms_e": 0.03,
    "success_rel_rmse": 5.0e-4,
    "global_time_budget_s": 18.0,
    "landscape_grid": 81,
    "max_workers": 4,
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _ref_arrays() -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray([c["position_A"] for c in CONFIG["reference_charges"]], dtype=np.float64)
    q = np.asarray([c["q_e"] for c in CONFIG["reference_charges"]], dtype=np.float64)
    return pos, q


def _build_engine(p: int | None = None) -> SingleSpherePairSpectralEngine:
    phys = CONFIG["physical"]
    return SingleSpherePairSpectralEngine(
        radius_A=phys["sphere_radius_A"],
        distances_A=CONFIG["distances_A"],
        epsilon_in=phys["epsilon_in"],
        epsilon_out=phys["epsilon_out"],
        kappa_A_inverse=phys["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
        maximum_order=int(CONFIG["spectral_order_p"] if p is None else p),
        device="cpu",
        dtype="float64",
    )


def _null_basis_sum_zero(n: int) -> np.ndarray:
    """Orthonormal n x (n-1) Helmert basis for {dq in R^n : sum(dq) = 0}."""
    B = np.zeros((n, n - 1), dtype=np.float64)
    for j in range(n - 1):
        B[: j + 1, j] = 1.0
        B[j + 1, j] = -(j + 1.0)
        B[:, j] /= np.linalg.norm(B[:, j])
    return B


def pack_reduced_theta(
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    *,
    max_radius_A: float,
    charge_scale: float = 1.0,
    position_scale: float = 1.0,
    use_tanh_pos: bool = True,
) -> np.ndarray:
    """Pack (n,3) positions + (n,) charges with fixed Q_tot into unconstrained R^{4n-1}."""
    n = len(charges_e)
    H = _null_basis_sum_zero(n)
    if use_tanh_pos:
        u = positions_to_raw(positions_A, max_radius_A) / float(position_scale)
    else:
        u = np.asarray(positions_A, dtype=np.float64) / float(position_scale)
    q_mean = float(np.mean(charges_e))
    dq = (np.asarray(charges_e, dtype=np.float64) - q_mean) / float(charge_scale)
    z_q = H.T @ dq
    return np.concatenate((u.reshape(-1), z_q))


def unpack_reduced_theta_torch(
    theta: torch.Tensor,
    *,
    n: int,
    Q_tot: float,
    max_radius_A: float,
    H_t: torch.Tensor,
    charge_scale: float = 1.0,
    position_scale: float = 1.0,
    use_tanh_pos: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    u = theta[: 3 * n].reshape(n, 3) * float(position_scale)
    if use_tanh_pos:
        r2 = torch.sum(u * u, dim=1, keepdim=True)
        small = r2 < 1.0e-12
        norm = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
        ratio = torch.where(small, 1.0 - r2 / 3.0, torch.tanh(norm) / norm)
        pos = (float(max_radius_A) * ratio) * u
    else:
        pos = u
    z_q = theta[3 * n :]
    q = (float(Q_tot) / float(n)) + float(charge_scale) * (H_t @ z_q)
    return pos, q


def make_loss_fn_reduced(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target: torch.Tensor,
    *,
    n: int,
    Q_tot: float,
    charge_scale: float = 1.0,
    position_scale: float = 1.0,
    use_tanh_pos: bool = True,
    diag_scale_vec: torch.Tensor | None = None,
):
    w = boltzmann_weights(target, CONFIG["temperature_K"], CONFIG["weight_floor"])
    scale2 = torch.sum(w * target * target).clamp_min(1.0e-12)
    H_t = torch.as_tensor(_null_basis_sum_zero(n), dtype=torch.float64)
    r_max = float(CONFIG["position_radius_fraction"]) * engine.radius_A

    def loss_fn(theta: torch.Tensor) -> torch.Tensor:
        th = theta if diag_scale_vec is None else (theta * diag_scale_vec)
        pos, q = unpack_reduced_theta_torch(
            th, n=n, Q_tot=Q_tot, max_radius_A=r_max, H_t=H_t,
            charge_scale=charge_scale, position_scale=position_scale, use_tanh_pos=use_tanh_pos,
        )
        pred = engine.energies(pos, q, dataset)
        diff = pred - target
        return torch.sum(w * diff * diff) / scale2

    return loss_fn, w, torch.sqrt(scale2)


def scipy_lbfgsb_reduced(
    loss_fn,
    theta0: np.ndarray,
    *,
    maxiter: int = 160,
    bounds: list[tuple[float, float]] | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run SciPy L-BFGS-B with exact PyTorch autograd gradients on reduced R^{4n-1}."""
    t0 = time.perf_counter()
    evals = 0
    trace: list[dict[str, float]] = []

    def fun_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evals
        evals += 1
        x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        val = loss_fn(x_t)
        val.backward()
        f_val = float(val.detach().item())
        g_val = x_t.grad.detach().numpy().astype(np.float64)
        if not np.all(np.isfinite(g_val)):
            g_val = np.nan_to_num(g_val, nan=0.0, posinf=1e6, neginf=-1e6)
        if record_trace:
            trace.append({"eval": evals, "time_s": time.perf_counter() - t0, "rel_rmse": math.sqrt(max(f_val, 0.0)), "grad_norm": float(np.linalg.norm(g_val))})
        return f_val, g_val

    res = optimize.minimize(
        fun_and_grad,
        np.asarray(theta0, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1.0e-15, "gtol": 1.0e-11, "maxcor": 25},
    )
    return {
        "x": np.asarray(res.x, dtype=np.float64),
        "loss": float(res.fun),
        "rel_rmse": math.sqrt(max(float(res.fun), 0.0)),
        "evals": evals,
        "nit": int(res.nit),
        "runtime_s": time.perf_counter() - t0,
        "trace": trace,
    }


# =============================================================================
# Parallel worker functions (top-level for Windows spawn pickling!)
# =============================================================================
_WORKER_CACHE: dict[str, Any] = {}


def _get_worker_env(n_ori_per_d: int, seed_offset: int = 1) -> tuple[SingleSpherePairSpectralEngine, OrientationDataset, torch.Tensor, np.ndarray, np.ndarray]:
    torch.set_num_threads(1)
    key = f"{n_ori_per_d}_{seed_offset}"
    if key not in _WORKER_CACHE:
        eng = _build_engine()
        ds = make_orientation_dataset(CONFIG["distances_A"], n_ori_per_d, CONFIG["random_seed"] + seed_offset)
        pos, q = _ref_arrays()
        with torch.no_grad():
            tgt = eng.energies(pos, q, ds).detach()
        _WORKER_CACHE[key] = (eng, ds, tgt, pos, q)
    return _WORKER_CACHE[key]


def _worker_basin_task(args: tuple[int, float, int, float]) -> dict[str, Any]:
    n_ori_per_d, sigma, rep, charge_scale = args
    eng, ds, tgt, ref_pos, ref_q = _get_worker_env(n_ori_per_d, seed_offset=1)
    Q_tot = float(np.sum(ref_q))
    r_max = float(CONFIG["position_radius_fraction"]) * eng.radius_A
    rng = np.random.default_rng(CONFIG["random_seed"] + 50000 + n_ori_per_d * 1000 + int(round(sigma * 100000)) * 31 + rep)

    init_pos, init_q = perturb_exact_model(
        ref_pos, ref_q,
        position_sigma_A=sigma * eng.radius_A,
        charge_sigma_e=sigma,
        maximum_radius_A=0.98 * eng.radius_A,
        fixed_total_charge=True,
        rng=rng,
    )
    th_ref = pack_reduced_theta(ref_pos, ref_q, max_radius_A=r_max, charge_scale=charge_scale)
    th0 = pack_reduced_theta(init_pos, init_q, max_radius_A=r_max, charge_scale=charge_scale)
    init_dist_dimless = float(np.linalg.norm(th0 - th_ref))
    init_pos_rms = float(np.sqrt(np.mean(np.sum((init_pos - ref_pos) ** 2, axis=1))))

    loss_fn, _, _ = make_loss_fn_reduced(eng, ds, tgt, n=len(ref_q), Q_tot=Q_tot, charge_scale=charge_scale)
    res = scipy_lbfgsb_reduced(loss_fn, th0, maxiter=200)
    H_t = torch.as_tensor(_null_basis_sum_zero(len(ref_q)), dtype=torch.float64)
    p_fin, q_fin = unpack_reduced_theta_torch(
        torch.as_tensor(res["x"], dtype=torch.float64),
        n=len(ref_q), Q_tot=Q_tot, max_radius_A=r_max, H_t=H_t, charge_scale=charge_scale,
    )
    p_np, q_np = p_fin.numpy(), q_fin.numpy()
    m = assignment_metrics(p_np, q_np, ref_pos, ref_q, allow_global_sign_flip=False)
    ok = (
        float(m["position_rms_A"]) <= CONFIG["success_pos_rms_A"]
        and float(m["charge_rms_e"]) <= CONFIG["success_q_rms_e"]
        and res["rel_rmse"] <= CONFIG["success_rel_rmse"]
    )
    return {
        "S_orientations": int(ds.sample_count),
        "sigma": float(sigma),
        "rep": int(rep),
        "init_dist_dimless": init_dist_dimless,
        "init_pos_rms_A": init_pos_rms,
        "final_rel_rmse": float(res["rel_rmse"]),
        "position_rms_A": float(m["position_rms_A"]),
        "charge_rms_e": float(m["charge_rms_e"]),
        "success": bool(ok),
        "evals": int(res["evals"]),
        "runtime_s": float(res["runtime_s"]),
    }


def _worker_census_task(args: tuple[int, int, float]) -> dict[str, Any]:
    n_charges, start_idx, charge_scale = args
    eng, ds, tgt, ref_pos, ref_q = _get_worker_env(CONFIG["orientations_train_per_d"], seed_offset=1)
    Q_tot = float(np.sum(ref_q))
    r_max = float(CONFIG["position_radius_fraction"]) * eng.radius_A
    rng = np.random.default_rng(CONFIG["random_seed"] + 80000 + n_charges * 1000 + start_idx)
    init_pos, init_q = random_charge_model(n_charges, 0.94 * eng.radius_A, Q_tot, rng)
    th0 = pack_reduced_theta(init_pos, init_q, max_radius_A=r_max, charge_scale=charge_scale)

    loss_fn, _, _ = make_loss_fn_reduced(eng, ds, tgt, n=n_charges, Q_tot=Q_tot, charge_scale=charge_scale)
    res = scipy_lbfgsb_reduced(loss_fn, th0, maxiter=250)
    H_t = torch.as_tensor(_null_basis_sum_zero(n_charges), dtype=torch.float64)
    p_fin, q_fin = unpack_reduced_theta_torch(
        torch.as_tensor(res["x"], dtype=torch.float64),
        n=n_charges, Q_tot=Q_tot, max_radius_A=r_max, H_t=H_t, charge_scale=charge_scale,
    )
    p_np, q_np = p_fin.numpy(), q_fin.numpy()
    pos_rms_ref = float("nan")
    q_rms_ref = float("nan")
    if n_charges == len(ref_q):
        m = assignment_metrics(p_np, q_np, ref_pos, ref_q, allow_global_sign_flip=False)
        pos_rms_ref = float(m["position_rms_A"])
        q_rms_ref = float(m["charge_rms_e"])
    return {
        "n_charges": int(n_charges),
        "start_idx": int(start_idx),
        "rel_rmse": float(res["rel_rmse"]),
        "pos_rms_to_ref_A": pos_rms_ref,
        "q_rms_to_ref_e": q_rms_ref,
        "evals": int(res["evals"]),
        "runtime_s": float(res["runtime_s"]),
        "positions_A": p_np.tolist(),
        "charges_e": q_np.tolist(),
        "theta": res["x"].tolist(),
    }


def _worker_rescaling_task(args: tuple[str, float, float, bool, int, np.ndarray | None]) -> dict[str, Any]:
    name, q_scale, p_scale, use_tanh, rep, diag_vec = args
    eng, ds, tgt, ref_pos, ref_q = _get_worker_env(CONFIG["orientations_train_per_d"], seed_offset=1)
    Q_tot = float(np.sum(ref_q))
    r_max = float(CONFIG["position_radius_fraction"]) * eng.radius_A
    rng = np.random.default_rng(CONFIG["random_seed"] + 30000 + rep)
    init_pos, init_q = perturb_exact_model(
        ref_pos, ref_q,
        position_sigma_A=0.04 * eng.radius_A,
        charge_sigma_e=0.04,
        maximum_radius_A=0.96 * eng.radius_A,
        fixed_total_charge=True,
        rng=rng,
    )
    # Test BOTH Adam (160 steps) and L-BFGS-B (120 steps)
    th0 = pack_reduced_theta(init_pos, init_q, max_radius_A=r_max, charge_scale=q_scale, position_scale=p_scale, use_tanh_pos=use_tanh)
    diag_t = None if diag_vec is None else torch.as_tensor(diag_vec, dtype=torch.float64)
    if diag_vec is not None:
        th0 = th0 / diag_vec
    loss_fn, _, _ = make_loss_fn_reduced(
        eng, ds, tgt, n=len(ref_q), Q_tot=Q_tot,
        charge_scale=q_scale, position_scale=p_scale, use_tanh_pos=use_tanh, diag_scale_vec=diag_t,
    )

    # Adam benchmark
    x_adam = torch.tensor(th0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([x_adam], lr=0.03)
    t0 = time.perf_counter()
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        lv = loss_fn(x_adam)
        lv.backward()
        torch.nn.utils.clip_grad_norm_([x_adam], 10.0)
        opt.step()
    t_adam = time.perf_counter() - t0
    with torch.no_grad():
        adam_rel = math.sqrt(max(float(loss_fn(x_adam).item()), 0.0))

    # L-BFGS-B benchmark
    bounds = None
    if not use_tanh:
        bounds = [(-0.985 * eng.radius_A / p_scale, 0.985 * eng.radius_A / p_scale)] * (3 * len(ref_q)) + [(-10.0, 10.0)] * (len(ref_q) - 1)
    lbfgs_res = scipy_lbfgsb_reduced(loss_fn, th0, maxiter=140, bounds=bounds)

    return {
        "scaling_name": name,
        "rep": int(rep),
        "adam_160_rel_rmse": adam_rel,
        "adam_time_s": t_adam,
        "lbfgs_rel_rmse": float(lbfgs_res["rel_rmse"]),
        "lbfgs_evals": int(lbfgs_res["evals"]),
        "lbfgs_time_s": float(lbfgs_res["runtime_s"]),
    }


def _worker_compression_random_task(args: tuple[int, int, float]) -> dict[str, Any]:
    n_c, restart, q_scale = args
    eng, ds, tgt, ref_pos, ref_q = _get_worker_env(CONFIG["orientations_train_per_d"], seed_offset=1)
    Q_tot = float(np.sum(ref_q))
    rng = np.random.default_rng(CONFIG["random_seed"] + 91000 + n_c * 97 + restart)
    init_pos, init_q = random_charge_model(n_c, 0.95 * eng.radius_A, Q_tot, rng)
    res = fit_local_model(
        eng, ds, tgt, init_pos, init_q,
        fixed_total_charge_e=Q_tot,
        position_radius_fraction=CONFIG["position_radius_fraction"],
        temperature_K=CONFIG["temperature_K"],
        weight_floor=CONFIG["weight_floor"],
        adam_steps=160,
        adam_learning_rate=0.035,
        lbfgs_steps=80,
        lbfgs_history_size=25,
        gradient_clip_norm=10.0,
        charge_scale=q_scale,
    )
    return {
        "method": "random",
        "n_charges": int(n_c),
        "restart": int(restart),
        "train_rel_rmse": float(res.relative_rmse),
        "train_w_rmse": float(res.weighted_rmse_kJ_mol),
        "runtime_s": float(res.runtime_seconds),
        "positions_A": res.positions_A.tolist(),
        "charges_e": res.charges_e.tolist(),
    }


def cluster_distinct_minima(records: list[dict[str, Any]], pos_tol: float = 0.08, q_tol: float = 0.03) -> list[dict[str, Any]]:
    """Cluster converged stationary points modulo n! charge permutations."""
    sorted_rec = sorted(records, key=lambda r: r["rel_rmse"])
    clusters: list[dict[str, Any]] = []
    for rec in sorted_rec:
        p = np.asarray(rec["positions_A"], dtype=np.float64)
        q = np.asarray(rec["charges_e"], dtype=np.float64)
        placed = False
        for cl in clusters:
            m = assignment_metrics(p, q, cl["rep_pos"], cl["rep_q"], allow_global_sign_flip=False)
            if float(m["position_rms_A"]) <= pos_tol and float(m["charge_rms_e"]) <= q_tol:
                cl["count"] += 1
                cl["rel_rmses"].append(rec["rel_rmse"])
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "cluster_id": len(clusters),
                    "count": 1,
                    "best_rel_rmse": float(rec["rel_rmse"]),
                    "rel_rmses": [float(rec["rel_rmse"])],
                    "pos_rms_to_ref_A": float(rec["pos_rms_to_ref_A"]),
                    "q_rms_to_ref_e": float(rec["q_rms_to_ref_e"]),
                    "rep_pos": p,
                    "rep_q": q,
                    "rep_theta": np.asarray(rec["theta"], dtype=np.float64),
                }
            )
    return clusters


def main() -> None:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    ref_pos, ref_q = _ref_arrays()
    n_ref = len(ref_q)
    Q_tot = float(np.sum(ref_q))
    R = float(CONFIG["physical"]["sphere_radius_A"])
    r_max = float(CONFIG["position_radius_fraction"]) * R

    eng = _build_engine()
    ds_train = make_orientation_dataset(CONFIG["distances_A"], CONFIG["orientations_train_per_d"], CONFIG["random_seed"] + 1)
    ds_val = make_orientation_dataset(CONFIG["distances_A"], CONFIG["orientations_val_per_d"], CONFIG["random_seed"] + 2)
    with torch.no_grad():
        tgt_train = eng.energies(ref_pos, ref_q, ds_train).detach()
        tgt_val = eng.energies(ref_pos, ref_q, ds_val).detach()
        # Verify p=6 vs p=10 reference accuracy
        eng_p10 = _build_engine(p=10)
        tgt_p10 = eng_p10.energies(ref_pos, ref_q, ds_train).detach()
        p6_vs_p10_rel = float(torch.linalg.norm(tgt_train - tgt_p10) / torch.linalg.norm(tgt_p10))
    print(f"Engine ready: p=6 vs p=10 rel diff = {p6_vs_p10_rel:.2e}, S_train={ds_train.sample_count}, S_val={ds_val.sample_count}", flush=True)

    (out_dir / "parameters.json").write_text(
        json.dumps({"config": CONFIG, "p6_vs_p10_rel": p6_vs_p10_rel, "hostname": platform.node(), "timestamp": stamp}, indent=2),
        encoding="utf-8",
    )

    # =========================================================================
    # EXP 1: Exact Hessian spectrum & Coordinate Rescaling
    # =========================================================================
    print("\n=== Exp 1: Exact 23x23 Hessian Spectrum & Coordinate Rescaling ===", flush=True)
    scaling_specs: list[tuple[str, float, float, bool]] = [
        ("physical_unscaled_A_e", 1.0, 1.0, False),
        ("tanh_alpha_q=0.10", 0.10, 1.0, True),
        ("tanh_alpha_q=0.25", 0.25, 1.0, True),
        ("tanh_alpha_q=0.50", 0.50, 1.0, True),
        ("tanh_alpha_q=1.00", 1.00, 1.0, True),
        ("tanh_alpha_q=2.00", 2.00, 1.0, True),
        ("tanh_alpha_q=4.00", 4.00, 1.0, True),
    ]
    hessian_rows: list[dict[str, Any]] = []
    hessian_eigs_store: dict[str, list[float]] = {}
    default_H_eigvecs = None
    default_H_eigvals = None
    diag_equil_vec = None

    for name, qs, ps, ut in scaling_specs:
        th_star = torch.tensor(
            pack_reduced_theta(ref_pos, ref_q, max_radius_A=r_max, charge_scale=qs, position_scale=ps, use_tanh_pos=ut),
            dtype=torch.float64,
        )
        lf, _, _ = make_loss_fn_reduced(eng, ds_train, tgt_train, n=n_ref, Q_tot=Q_tot, charge_scale=qs, position_scale=ps, use_tanh_pos=ut)
        H_mat = torch.autograd.functional.hessian(lf, th_star).detach().numpy()
        H_mat = 0.5 * (H_mat + H_mat.T)
        eigs, vecs = np.linalg.eigh(H_mat)
        eigs = np.maximum(eigs, 1.0e-18)
        cond = float(eigs[-1] / eigs[0])
        diag_h = np.diag(H_mat)
        pos_diag_med = float(np.median(diag_h[: 3 * n_ref]))
        q_diag_med = float(np.median(diag_h[3 * n_ref :]))
        hessian_rows.append(
            {
                "scaling_name": name,
                "charge_scale": qs,
                "use_tanh": ut,
                "lambda_max": float(eigs[-1]),
                "lambda_min": float(eigs[0]),
                "condition_number": cond,
                "median_pos_curv": pos_diag_med,
                "median_q_curv": q_diag_med,
                "curv_ratio_q_over_pos": q_diag_med / max(pos_diag_med, 1e-30),
            }
        )
        hessian_eigs_store[name] = eigs.tolist()
        if name == "tanh_alpha_q=1.00":
            default_H_eigvals = eigs
            default_H_eigvecs = vecs
            # Diagonal Hessian equilibration vector: d_i = 1 / sqrt(H_ii)
            diag_equil_vec = 1.0 / np.sqrt(np.maximum(diag_h, 1.0e-10))
            H_eq = H_mat * np.outer(diag_equil_vec, diag_equil_vec)
            eigs_eq = np.maximum(np.linalg.eigvalsh(H_eq), 1.0e-18)
            hessian_rows.append(
                {
                    "scaling_name": "tanh_diag_hessian_equil",
                    "charge_scale": 1.0,
                    "use_tanh": True,
                    "lambda_max": float(eigs_eq[-1]),
                    "lambda_min": float(eigs_eq[0]),
                    "condition_number": float(eigs_eq[-1] / eigs_eq[0]),
                    "median_pos_curv": 1.0,
                    "median_q_curv": 1.0,
                    "curv_ratio_q_over_pos": 1.0,
                }
            )
            hessian_eigs_store["tanh_diag_hessian_equil"] = eigs_eq.tolist()

    # Pick optimal scalar charge_scale minimizing Hessian condition number (among tanh scalings)
    tanh_h = [r for r in hessian_rows if r["use_tanh"] and r["scaling_name"] != "tanh_diag_hessian_equil"]
    best_q_scale_row = min(tanh_h, key=lambda r: r["condition_number"])
    opt_q_scale = float(best_q_scale_row["charge_scale"])
    print(f"  Best scalar charge_scale = {opt_q_scale} (cond={best_q_scale_row['condition_number']:.2e} vs unscaled={hessian_rows[0]['condition_number']:.2e})", flush=True)

    # Benchmark Adam & L-BFGS across all scalings in parallel!
    rescale_tasks = []
    for name, qs, ps, ut in scaling_specs:
        for rep in range(8):
            rescale_tasks.append((name, qs, ps, ut, rep, None))
    for rep in range(8):
        rescale_tasks.append(("tanh_diag_hessian_equil", 1.0, 1.0, True, rep, diag_equil_vec))

    with ProcessPoolExecutor(max_workers=CONFIG["max_workers"]) as ex:
        rescale_runs = list(ex.map(_worker_rescaling_task, rescale_tasks))

    # Merge timing/accuracy medians into hessian_rows
    for row in hessian_rows:
        sub = [r for r in rescale_runs if r["scaling_name"] == row["scaling_name"]]
        row["adam160_med_rel_rmse"] = float(np.median([r["adam_160_rel_rmse"] for r in sub]))
        row["lbfgs_med_rel_rmse"] = float(np.median([r["lbfgs_rel_rmse"] for r in sub]))
        row["lbfgs_med_evals"] = float(np.median([r["lbfgs_evals"] for r in sub]))
        print(
            f"  {row['scaling_name']:24s}: cond={row['condition_number']:9.2e} | curv_q/pos={row['curv_ratio_q_over_pos']:6.2f} | "
            f"Adam160={row['adam160_med_rel_rmse']:.4f} | LBFGS={row['lbfgs_med_rel_rmse']:.5f} ({row['lbfgs_med_evals']:.0f} ev)",
            flush=True,
        )
    write_csv(out_dir / "rescaling_hessian.csv", hessian_rows)
    write_csv(out_dir / "rescaling_runs.csv", rescale_runs)

    # =========================================================================
    # EXP 2: Local Basin Stability & Radius r_50 (S=30 vs S=120) + Minima Census
    # =========================================================================
    print("\n=== Exp 2: Basin Radius Scan (S=30 vs S=120, 20 reps x 9 sigmas) & Multi-Start Minima Census ===", flush=True)
    basin_tasks = []
    for n_ori_d in (CONFIG["orientations_small_per_d"], CONFIG["orientations_train_per_d"]):
        for sig in CONFIG["basin_sigmas"]:
            for rep in range(CONFIG["basin_reps_per_sigma"]):
                basin_tasks.append((n_ori_d, float(sig), rep, opt_q_scale))

    census_tasks = (
        [(6, i, opt_q_scale) for i in range(CONFIG["census_starts_n6"])]
        + [(4, i, opt_q_scale) for i in range(CONFIG["census_starts_n4"])]
        + [(3, i, opt_q_scale) for i in range(CONFIG["census_starts_n3"])]
    )

    with ProcessPoolExecutor(max_workers=CONFIG["max_workers"]) as ex:
        basin_rows = []
        for idx_b, br in enumerate(ex.map(_worker_basin_task, basin_tasks), 1):
            basin_rows.append(br)
            if idx_b % 72 == 0 or idx_b == len(basin_tasks):
                print(f"    Basin progress: {idx_b}/{len(basin_tasks)}", flush=True)
        census_raw = []
        for idx_c, cr in enumerate(ex.map(_worker_census_task, census_tasks), 1):
            census_raw.append(cr)
            if idx_c % 32 == 0 or idx_c == len(census_tasks):
                print(f"    Census progress: {idx_c}/{len(census_tasks)}", flush=True)

    write_csv(out_dir / "basin_scan.csv", basin_rows)

    # Summarize basin r_50 for S=30 and S=120
    basin_summary: dict[str, Any] = {}
    for S_val in (3 * CONFIG["orientations_small_per_d"], 3 * CONFIG["orientations_train_per_d"]):
        sub_S = [r for r in basin_rows if r["S_orientations"] == S_val]
        sigs = sorted({r["sigma"] for r in sub_S})
        rates = []
        med_dists = []
        for sg in sigs:
            sr = [r for r in sub_S if r["sigma"] == sg]
            rate = float(np.mean([r["success"] for r in sr]))
            md = float(np.median([r["init_dist_dimless"] for r in sr]))
            rates.append(rate)
            med_dists.append(md)
        # Interpolate sigma_50 and r_50 where recovery drops through 50%
        sig_50 = float(sigs[0])
        r_50 = float(med_dists[0])
        for i in range(len(sigs) - 1):
            if rates[i] >= 0.5 and rates[i + 1] < 0.5:
                frac = (rates[i] - 0.5) / max(rates[i] - rates[i + 1], 1e-12)
                sig_50 = float(math.exp(math.log(sigs[i]) + frac * (math.log(sigs[i + 1]) - math.log(sigs[i]))))
                r_50 = float(math.exp(math.log(med_dists[i]) + frac * (math.log(med_dists[i + 1]) - math.log(med_dists[i]))))
                break
            elif rates[i] >= 0.5:
                sig_50 = float(sigs[i])
                r_50 = float(med_dists[i])
        basin_summary[f"S={S_val}"] = {
            "sigmas": sigs,
            "recovery_rates": rates,
            "median_init_dist_dimless": med_dists,
            "sigma_50": sig_50,
            "r_50_dimless": r_50,
        }
        print(f"  Basin S={S_val:3d}: sigma_50={sig_50:.4f}, r_50_dimless={r_50:.4f}, rates={[round(x, 2) for x in rates]}", flush=True)

    # Cluster distinct minima from empirical multi-start census!
    census_summary: dict[str, Any] = {}
    census_table_rows: list[dict[str, Any]] = []
    best_spurious_theta_n6 = None
    for n_c in (3, 4, 6):
        recs = [r for r in census_raw if r["n_charges"] == n_c]
        clusters = cluster_distinct_minima(recs, pos_tol=0.10, q_tol=0.04)
        M_tot = len(recs)
        K_obs = len(clusters)
        f1 = sum(1 for c in clusters if c["count"] == 1)
        f2 = sum(1 for c in clusters if c["count"] == 2)
        chao1 = K_obs + (f1 * f1) / (2.0 * f2) if f2 > 0 else float("inf")
        n_glob = sum(1 for r in recs if n_c == 6 and r["rel_rmse"] <= CONFIG["success_rel_rmse"] and r["pos_rms_to_ref_A"] <= CONFIG["success_pos_rms_A"])
        # Geometric 23D volume estimate for n=6 using r_50 from S=120
        log10_geom = float("nan")
        if n_c == 6:
            D = 4 * 6 - 1  # 23D
            # Typical distance from origin of a random feasible configuration in the same reduced coordinates
            rng_d = np.random.default_rng(777)
            r_dom_samples = []
            for _ in range(300):
                rp, rq = random_charge_model(6, 0.94 * R, Q_tot, rng_d)
                r_dom_samples.append(np.linalg.norm(pack_reduced_theta(rp, rq, max_radius_A=r_max, charge_scale=opt_q_scale)))
            R_dom = float(np.median(r_dom_samples))
            r50 = max(basin_summary[f"S={3 * CONFIG['orientations_train_per_d']}"]["r_50_dimless"], 1e-6)
            log10_geom = D * math.log10(R_dom / r50) - math.log10(math.factorial(6))
            # Pick lowest-energy SPURIOUS local minimum (pos_rms > 0.3 A from ref) for double-well landscape slice!
            for cl in clusters:
                if cl["pos_rms_to_ref_A"] > 0.30 and cl["best_rel_rmse"] < 0.15:
                    best_spurious_theta_n6 = cl["rep_theta"]
                    break
            if best_spurious_theta_n6 is None and len(clusters) > 1:
                best_spurious_theta_n6 = clusters[1]["rep_theta"]

        census_summary[f"n={n_c}"] = {
            "M_starts": M_tot,
            "K_distinct_observed": K_obs,
            "singletons_f1": f1,
            "doubletons_f2": f2,
            "chao1_lower_bound": chao1,
            "global_hits_n6": n_glob,
            "best_rel_rmse": float(clusters[0]["best_rel_rmse"]),
            "median_rel_rmse": float(np.median([r["rel_rmse"] for r in recs])),
            "top_cluster_counts": [c["count"] for c in clusters[:8]],
            "log10_geom_minima_bound": log10_geom,
        }
        print(
            f"  Census n={n_c} (M={M_tot}): K_distinct={K_obs}, f1={f1}, f2={f2}, top_counts={[c['count'] for c in clusters[:6]]}, "
            f"best_rel={clusters[0]['best_rel_rmse']:.4e}, med_rel={np.median([r['rel_rmse'] for r in recs]):.4f}",
            flush=True,
        )
        for r in recs:
            census_table_rows.append(
                {
                    "n_charges": r["n_charges"],
                    "start_idx": r["start_idx"],
                    "rel_rmse": r["rel_rmse"],
                    "pos_rms_to_ref_A": r["pos_rms_to_ref_A"],
                    "q_rms_to_ref_e": r["q_rms_to_ref_e"],
                    "evals": r["evals"],
                    "runtime_s": r["runtime_s"],
                }
            )
    write_csv(out_dir / "minima_census.csv", census_table_rows)

    # =========================================================================
    # EXP 3: 2D & 1D Landscape Slices
    # =========================================================================
    print("\n=== Exp 3: Computing 2D & 1D Optimization Landscape Slices ===", flush=True)
    lf_opt, _, _ = make_loss_fn_reduced(eng, ds_train, tgt_train, n=n_ref, Q_tot=Q_tot, charge_scale=opt_q_scale)
    th_star_opt = pack_reduced_theta(ref_pos, ref_q, max_radius_A=r_max, charge_scale=opt_q_scale)
    # Exact Hessian at opt_q_scale for stiffest/softest slice
    H_opt = torch.autograd.functional.hessian(lf_opt, torch.tensor(th_star_opt, dtype=torch.float64)).detach().numpy()
    H_opt = 0.5 * (H_opt + H_opt.T)
    eigs_opt, vecs_opt = np.linalg.eigh(H_opt)
    v_soft = vecs_opt[:, 0]
    v_stiff = vecs_opt[:, -1]

    ng = int(CONFIG["landscape_grid"])
    rng_sl = np.random.default_rng(CONFIG["random_seed"] + 4242)
    u_rand = rng_sl.normal(size=th_star_opt.size); u_rand /= np.linalg.norm(u_rand)
    v_rand = rng_sl.normal(size=th_star_opt.size); v_rand -= np.dot(u_rand, v_rand) * u_rand; v_rand /= np.linalg.norm(v_rand)

    def eval_2d_slice(origin: np.ndarray, d1: np.ndarray, d2: np.ndarray, a_vals: np.ndarray, b_vals: np.ndarray) -> np.ndarray:
        grid = np.empty((len(a_vals), len(b_vals)), dtype=np.float64)
        with torch.no_grad():
            for i, a in enumerate(a_vals):
                for j, b in enumerate(b_vals):
                    th = torch.as_tensor(origin + a * d1 + b * d2, dtype=torch.float64)
                    grid[i, j] = math.sqrt(max(float(lf_opt(th).item()), 0.0))
        return grid

    a_glob = np.linspace(-2.5, 2.5, ng)
    slice_random_wide = eval_2d_slice(th_star_opt, u_rand, v_rand, a_glob, a_glob)

    a_canyon = np.linspace(-0.25, 0.25, ng)
    slice_canyon = eval_2d_slice(th_star_opt, v_soft, v_stiff, a_canyon, a_canyon)

    # Double-well slice connecting exact global minimum -> best spurious local minimum!
    assert best_spurious_theta_n6 is not None
    diff_dw = best_spurious_theta_n6 - th_star_opt
    dw_dist = float(np.linalg.norm(diff_dw))
    d_dw1 = diff_dw / max(dw_dist, 1e-12)
    d_dw2 = rng_sl.normal(size=th_star_opt.size); d_dw2 -= np.dot(d_dw1, d_dw2) * d_dw1; d_dw2 /= np.linalg.norm(d_dw2)
    a_dw = np.linspace(-0.35 * dw_dist, 1.35 * dw_dist, ng)
    b_dw = np.linspace(-0.65 * dw_dist, 0.65 * dw_dist, ng)
    slice_double_well = eval_2d_slice(th_star_opt, d_dw1, d_dw2, a_dw, b_dw)

    # 1D radial profiles along 6 random directions + v_stiff + v_soft
    t_1d = np.linspace(-1.0, 1.0, 121)
    profiles_1d: dict[str, list[float]] = {}
    dirs_1d = {"stiffest": v_stiff, "softest": v_soft}
    for k in range(6):
        dk = rng_sl.normal(size=th_star_opt.size); dk /= np.linalg.norm(dk)
        dirs_1d[f"rand_{k}"] = dk
    with torch.no_grad():
        for dname, dvec in dirs_1d.items():
            profiles_1d[dname] = [math.sqrt(max(float(lf_opt(torch.as_tensor(th_star_opt + tv * dvec, dtype=torch.float64)).item()), 0.0)) for tv in t_1d]

    np.savez_compressed(
        out_dir / "landscape_slices.npz",
        a_glob=a_glob, slice_random_wide=slice_random_wide,
        a_canyon=a_canyon, slice_canyon=slice_canyon,
        a_dw=a_dw, b_dw=b_dw, dw_dist=dw_dist, slice_double_well=slice_double_well,
        t_1d=t_1d, **{f"prof_{k}": np.asarray(v) for k, v in profiles_1d.items()},
    )
    print(f"  Landscape slices computed (double-well dist={dw_dist:.3f}, canyon eigs=[{eigs_opt[0]:.2e}, {eigs_opt[-1]:.2e}])", flush=True)

    # =========================================================================
    # EXP 4: Fixed vs Free Total Charge (12 perturbed + 12 random starts)
    # =========================================================================
    print("\n=== Exp 4: Fixed vs Free Net Charge & Sign-Flip Symmetry ===", flush=True)
    fixed_rows: list[dict[str, Any]] = []
    rng_fx = np.random.default_rng(CONFIG["random_seed"] + 606)
    for start_type in ("perturbed_0.06", "random"):
        for fixed in (False, True):
            for rep in range(10):
                if start_type == "perturbed_0.06":
                    ip, iq = perturb_exact_model(ref_pos, ref_q, position_sigma_A=0.06 * R, charge_sigma_e=0.06, maximum_radius_A=0.97 * R, fixed_total_charge=fixed, rng=rng_fx)
                    adam_st = 0
                else:
                    ip, iq = random_charge_model(n_ref, 0.94 * R, Q_tot if fixed else None, rng_fx)
                    adam_st = 120
                res_f = fit_local_model(
                    eng, ds_train, tgt_train, ip, iq,
                    fixed_total_charge_e=Q_tot if fixed else None,
                    position_radius_fraction=CONFIG["position_radius_fraction"],
                    temperature_K=CONFIG["temperature_K"], weight_floor=CONFIG["weight_floor"],
                    adam_steps=adam_st, adam_learning_rate=0.035,
                    lbfgs_steps=100, lbfgs_history_size=25, gradient_clip_norm=10.0,
                    charge_scale=opt_q_scale,
                )
                m = assignment_metrics(res_f.positions_A, res_f.charges_e, ref_pos, ref_q, allow_global_sign_flip=not fixed)
                fixed_rows.append(
                    {
                        "start_type": start_type,
                        "fixed_total_charge": fixed,
                        "rep": rep,
                        "rel_rmse": res_f.relative_rmse,
                        "pos_rms_A": float(m["position_rms_A"]),
                        "q_rms_e": float(m["charge_rms_e"]),
                        "sign_flipped": bool(m["global_sign_flipped"]),
                        "final_net_charge": float(np.sum(res_f.charges_e)),
                    }
                )
    write_csv(out_dir / "fixed_vs_free_charge.csv", fixed_rows)
    for st in ("perturbed_0.06", "random"):
        for fx in (False, True):
            sub = [r for r in fixed_rows if r["start_type"] == st and r["fixed_total_charge"] == fx]
            flips = sum(1 for r in sub if r["sign_flipped"])
            print(f"  {st:14s} fixed={str(fx):5s}: med_rel={np.median([r['rel_rmse'] for r in sub]):.4e}, flips={flips}/{len(sub)}, med_|Q-Qref|={np.median([abs(r['final_net_charge']-Q_tot) for r in sub]):.4f}", flush=True)

    # =========================================================================
    # EXP 5: Single Trajectory Trace + 5 Global Optimizers Comparison (n=6)
    # =========================================================================
    print("\n=== Exp 5: Optimization Trajectory & Global Optimizers Head-to-Head (n=6) ===", flush=True)
    budget_s = float(CONFIG["global_time_budget_s"])
    D_red = 4 * n_ref - 1
    H_t = torch.as_tensor(_null_basis_sum_zero(n_ref), dtype=torch.float64)
    val_w = boltzmann_weights(tgt_val, CONFIG["temperature_K"], CONFIG["weight_floor"])

    def eval_val_rel(theta_np: np.ndarray) -> float:
        with torch.no_grad():
            p_t, q_t = unpack_reduced_theta_torch(torch.as_tensor(theta_np, dtype=torch.float64), n=n_ref, Q_tot=Q_tot, max_radius_A=r_max, H_t=H_t, charge_scale=opt_q_scale)
            pred = eng.energies(p_t, q_t, ds_val)
            _, rel, _ = energy_error_statistics(pred, tgt_val, val_w)
            return float(rel.item())

    # 5a. Detailed single Adam(150) -> L-BFGS-B(120) trajectory trace from a random start
    rng_tr = np.random.default_rng(CONFIG["random_seed"] + 12345)
    ip_tr, iq_tr = random_charge_model(n_ref, 0.94 * R, Q_tot, rng_tr)
    th_tr = torch.tensor(pack_reduced_theta(ip_tr, iq_tr, max_radius_A=r_max, charge_scale=opt_q_scale), dtype=torch.float64, requires_grad=True)
    opt_tr = torch.optim.Adam([th_tr], lr=0.04)
    traj_rows: list[dict[str, Any]] = []
    t_tr0 = time.perf_counter()
    for step in range(150):
        opt_tr.zero_grad(set_to_none=True)
        lv = lf_opt(th_tr)
        lv.backward()
        gn = float(torch.linalg.norm(th_tr.grad).item())
        torch.nn.utils.clip_grad_norm_([th_tr], 10.0)
        opt_tr.step()
        if step % 3 == 0 or step == 149:
            traj_rows.append({"stage": "Adam", "eval": step + 1, "time_s": time.perf_counter() - t_tr0, "rel_rmse": math.sqrt(max(float(lv.item()), 0.0)), "grad_norm": gn})
    lbfgs_tr = scipy_lbfgsb_reduced(lf_opt, th_tr.detach().numpy(), maxiter=120, record_trace=True)
    t_off = traj_rows[-1]["time_s"]
    e_off = traj_rows[-1]["eval"]
    for pt in lbfgs_tr["trace"]:
        traj_rows.append({"stage": "L-BFGS-B", "eval": e_off + pt["eval"], "time_s": t_off + pt["time_s"], "rel_rmse": pt["rel_rmse"], "grad_norm": pt["grad_norm"]})
    write_csv(out_dir / "single_trajectory_trace.csv", traj_rows)

    # 5b. 5 Global Optimizers with identical ~18 s time budget!
    bounds_red = [(-2.4, 2.4)] * (3 * n_ref) + [(-3.0 / opt_q_scale, 3.0 / opt_q_scale)] * (n_ref - 1)
    global_curves: list[dict[str, Any]] = []
    global_summary: list[dict[str, Any]] = []

    def log_global(method: str, best_x: np.ndarray, best_rel: float, evals: int, elapsed: float) -> None:
        global_curves.append({"method": method, "time_s": elapsed, "evals": evals, "best_train_rel_rmse": best_rel})

    # (1) Multi-start pure L-BFGS-B
    rng_g = np.random.default_rng(CONFIG["random_seed"] + 7001)
    t0 = time.perf_counter(); ev_tot = 0; best_rel = 1e9; best_x = th_star_opt.copy(); n_runs = 0
    while time.perf_counter() - t0 < budget_s:
        ip, iq = random_charge_model(n_ref, 0.94 * R, Q_tot, rng_g)
        r = scipy_lbfgsb_reduced(lf_opt, pack_reduced_theta(ip, iq, max_radius_A=r_max, charge_scale=opt_q_scale), maxiter=180)
        ev_tot += r["evals"]; n_runs += 1
        if r["rel_rmse"] < best_rel:
            best_rel = r["rel_rmse"]; best_x = r["x"]
        log_global("Multistart L-BFGS-B", best_x, best_rel, ev_tot, time.perf_counter() - t0)
    global_summary.append({"method": "Multistart L-BFGS-B", "restarts_or_iters": n_runs, "evals": ev_tot, "time_s": time.perf_counter() - t0, "train_rel_rmse": best_rel, "val_rel_rmse": eval_val_rel(best_x)})

    # (2) Multi-start Adam(100) + L-BFGS-B(150)
    rng_g = np.random.default_rng(CONFIG["random_seed"] + 7002)
    t0 = time.perf_counter(); ev_tot = 0; best_rel = 1e9; best_x = th_star_opt.copy(); n_runs = 0
    while time.perf_counter() - t0 < budget_s:
        ip, iq = random_charge_model(n_ref, 0.94 * R, Q_tot, rng_g)
        x_t = torch.tensor(pack_reduced_theta(ip, iq, max_radius_A=r_max, charge_scale=opt_q_scale), dtype=torch.float64, requires_grad=True)
        opt_a = torch.optim.Adam([x_t], lr=0.04)
        for _ in range(100):
            opt_a.zero_grad(set_to_none=True); lv = lf_opt(x_t); lv.backward(); torch.nn.utils.clip_grad_norm_([x_t], 10.0); opt_a.step()
            ev_tot += 1
        r = scipy_lbfgsb_reduced(lf_opt, x_t.detach().numpy(), maxiter=150)
        ev_tot += r["evals"]; n_runs += 1
        if r["rel_rmse"] < best_rel:
            best_rel = r["rel_rmse"]; best_x = r["x"]
        log_global("Multistart Adam+L-BFGS", best_x, best_rel, ev_tot, time.perf_counter() - t0)
    global_summary.append({"method": "Multistart Adam+L-BFGS", "restarts_or_iters": n_runs, "evals": ev_tot, "time_s": time.perf_counter() - t0, "train_rel_rmse": best_rel, "val_rel_rmse": eval_val_rel(best_x)})

    # (3) Basin-Hopping (with exact autograd L-BFGS-B local minimizer!)
    rng_g = np.random.default_rng(CONFIG["random_seed"] + 7003)
    t0 = time.perf_counter(); ev_bh = {"n": 0}; best_bh = {"rel": 1e9, "x": None}; bh_steps = {"k": 0}
    def bh_fun_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        ev_bh["n"] += 1
        x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        val = lf_opt(x_t); val.backward()
        return float(val.detach().item()), np.nan_to_num(x_t.grad.detach().numpy(), nan=0.0)
    def bh_cb(x, f, accept):
        bh_steps["k"] += 1
        rel = math.sqrt(max(float(f), 0.0))
        if rel < best_bh["rel"]:
            best_bh["rel"] = rel; best_bh["x"] = np.asarray(x, dtype=np.float64).copy()
        log_global("Basin-Hopping (grad)", best_bh["x"], best_bh["rel"], ev_bh["n"], time.perf_counter() - t0)
        return (time.perf_counter() - t0) >= budget_s
    ip0, iq0 = random_charge_model(n_ref, 0.94 * R, Q_tot, rng_g)
    x0_bh = pack_reduced_theta(ip0, iq0, max_radius_A=r_max, charge_scale=opt_q_scale)
    optimize.basinhopping(
        bh_fun_grad, x0_bh, niter=40, T=0.02, stepsize=0.35,
        minimizer_kwargs={"method": "L-BFGS-B", "jac": True, "options": {"maxiter": 60}},
        callback=bh_cb, seed=CONFIG["random_seed"] + 7003,
    )
    # Final polish on best Basin-Hopping solution
    r_bh_pol = scipy_lbfgsb_reduced(lf_opt, best_bh["x"], maxiter=150)
    ev_bh["n"] += r_bh_pol["evals"]
    if r_bh_pol["rel_rmse"] < best_bh["rel"]:
        best_bh["rel"] = r_bh_pol["rel_rmse"]; best_bh["x"] = r_bh_pol["x"]
    log_global("Basin-Hopping (grad)", best_bh["x"], best_bh["rel"], ev_bh["n"], time.perf_counter() - t0)
    global_summary.append({"method": "Basin-Hopping (grad)", "restarts_or_iters": bh_steps["k"], "evals": ev_bh["n"], "time_s": time.perf_counter() - t0, "train_rel_rmse": best_bh["rel"], "val_rel_rmse": eval_val_rel(best_bh["x"])})

    # (4) Differential Evolution (gradient-free) + L-BFGS-B polish
    t0 = time.perf_counter(); ev_de = {"n": 0}; best_de = {"rel": 1e9, "x": None}; de_gen = {"k": 0}
    def de_fun(x_np: np.ndarray) -> float:
        ev_de["n"] += 1
        with torch.no_grad():
            return float(lf_opt(torch.as_tensor(x_np, dtype=torch.float64)).item())
    def de_cb(xk, convergence=None):
        de_gen["k"] += 1
        rel = math.sqrt(max(de_fun(xk), 0.0))
        if rel < best_de["rel"]:
            best_de["rel"] = rel; best_de["x"] = np.asarray(xk, dtype=np.float64).copy()
        log_global("Diff. Evolution + L-BFGS", best_de["x"], best_de["rel"], ev_de["n"], time.perf_counter() - t0)
        return (time.perf_counter() - t0) >= (budget_s * 0.85)
    de_res = optimize.differential_evolution(
        de_fun, bounds=bounds_red, maxiter=200, popsize=5, tol=1e-4, polish=False,
        seed=CONFIG["random_seed"] + 7004, callback=de_cb,
    )
    x_de_best = best_de["x"] if best_de["x"] is not None else np.asarray(de_res.x, dtype=np.float64)
    r_de_pol = scipy_lbfgsb_reduced(lf_opt, x_de_best, maxiter=180)
    ev_de["n"] += r_de_pol["evals"]
    log_global("Diff. Evolution + L-BFGS", r_de_pol["x"], r_de_pol["rel_rmse"], ev_de["n"], time.perf_counter() - t0)
    global_summary.append({"method": "Diff. Evolution + L-BFGS", "restarts_or_iters": de_gen["k"], "evals": ev_de["n"], "time_s": time.perf_counter() - t0, "train_rel_rmse": r_de_pol["rel_rmse"], "val_rel_rmse": eval_val_rel(r_de_pol["x"])})

    # (5) Dual Annealing (gradient-free) + L-BFGS-B polish
    t0 = time.perf_counter(); ev_da = {"n": 0}; best_da = {"rel": 1e9, "x": None}; da_it = {"k": 0}
    def da_fun(x_np: np.ndarray) -> float:
        ev_da["n"] += 1
        with torch.no_grad():
            return float(lf_opt(torch.as_tensor(x_np, dtype=torch.float64)).item())
    def da_cb(x, f, context):
        da_it["k"] += 1
        rel = math.sqrt(max(float(f), 0.0))
        if rel < best_da["rel"]:
            best_da["rel"] = rel; best_da["x"] = np.asarray(x, dtype=np.float64).copy()
        log_global("Dual Annealing + L-BFGS", best_da["x"], best_da["rel"], ev_da["n"], time.perf_counter() - t0)
        return (time.perf_counter() - t0) >= (budget_s * 0.85)
    da_res = optimize.dual_annealing(
        da_fun, bounds=bounds_red, maxiter=150, no_local_search=True,
        seed=CONFIG["random_seed"] + 7005, callback=da_cb,
    )
    x_da_best = best_da["x"] if best_da["x"] is not None else np.asarray(da_res.x, dtype=np.float64)
    r_da_pol = scipy_lbfgsb_reduced(lf_opt, x_da_best, maxiter=180)
    ev_da["n"] += r_da_pol["evals"]
    log_global("Dual Annealing + L-BFGS", r_da_pol["x"], r_da_pol["rel_rmse"], ev_da["n"], time.perf_counter() - t0)
    global_summary.append({"method": "Dual Annealing + L-BFGS", "restarts_or_iters": da_it["k"], "evals": ev_da["n"], "time_s": time.perf_counter() - t0, "train_rel_rmse": r_da_pol["rel_rmse"], "val_rel_rmse": eval_val_rel(r_da_pol["x"])})

    write_csv(out_dir / "global_optimizers_curves.csv", global_curves)
    write_csv(out_dir / "global_optimizers_summary.csv", global_summary)
    for row in global_summary:
        print(f"  {row['method']:25s}: train_rel={row['train_rel_rmse']:.4e}, val_rel={row['val_rel_rmse']:.4e}, evals={row['evals']:5d}, t={row['time_s']:.1f}s", flush=True)

    # =========================================================================
    # EXP 6: Charge Compression n = 6 -> 1 (Backward Elim vs 10 Random Restarts) + PMF
    # =========================================================================
    print("\n=== Exp 6: Charge Compression n=6->1 (S=120 train, S=192 val) + PMF ===", flush=True)
    # 6a. Backward elimination
    cont: dict[int, tuple[np.ndarray, np.ndarray]] = {n_ref: (ref_pos.copy(), ref_q.copy())}
    comp_models: list[dict[str, Any]] = [
        {"method": "backward_elimination", "n_charges": n_ref, "restart": 0, "train_rel_rmse": 0.0, "train_w_rmse": 0.0, "runtime_s": 0.0, "positions_A": ref_pos.tolist(), "charges_e": ref_q.tolist()}
    ]
    w_tr = boltzmann_weights(tgt_train, CONFIG["temperature_K"], CONFIG["weight_floor"])
    for nc in range(n_ref - 1, 0, -1):
        pp, pq = cont[nc + 1]
        cands = []
        for rem in range(nc + 1):
            p_c = np.delete(pp, rem, axis=0)
            q_c = np.delete(pq, rem) + pq[rem] / nc
            with torch.no_grad():
                _, rel_c, _ = energy_error_statistics(eng.energies(p_c, q_c, ds_train), tgt_train, w_tr)
            cands.append((float(rel_c.item()), p_c, q_c))
        _, ip_c, iq_c = min(cands, key=lambda x: x[0])
        r_be = fit_local_model(
            eng, ds_train, tgt_train, ip_c, iq_c,
            fixed_total_charge_e=Q_tot,
            position_radius_fraction=CONFIG["position_radius_fraction"],
            temperature_K=CONFIG["temperature_K"], weight_floor=CONFIG["weight_floor"],
            adam_steps=160, adam_learning_rate=0.035,
            lbfgs_steps=80, lbfgs_history_size=25, gradient_clip_norm=10.0,
            charge_scale=opt_q_scale,
        )
        cont[nc] = (r_be.positions_A, r_be.charges_e)
        comp_models.append({"method": "backward_elimination", "n_charges": nc, "restart": 0, "train_rel_rmse": r_be.relative_rmse, "train_w_rmse": r_be.weighted_rmse_kJ_mol, "runtime_s": r_be.runtime_seconds, "positions_A": r_be.positions_A.tolist(), "charges_e": r_be.charges_e.tolist()})

    # 6b. 10 parallel random restarts per n in {1..6}
    rand_tasks = [(nc, rep, opt_q_scale) for nc in range(1, n_ref + 1) for rep in range(10)]
    with ProcessPoolExecutor(max_workers=CONFIG["max_workers"]) as ex:
        comp_models.extend(list(ex.map(_worker_compression_random_task, rand_tasks)))

    # Evaluate validation RMSE & PMF for best backward-elim and best random model at each n
    comp_rows: list[dict[str, Any]] = []
    pmf_d = CONFIG["pmf_distances_A"]
    pmf_ori = int(CONFIG["pmf_orientations_per_d"])
    pmf_ref = eng.pmf_curve(ref_pos, ref_q, pmf_d, orientations_per_distance=pmf_ori, temperature_K=CONFIG["temperature_K"], seed=CONFIG["random_seed"] + 505)
    pmf_best_by_n: dict[int, np.ndarray] = {}

    for nc in range(1, n_ref + 1):
        be_m = next(m for m in comp_models if m["method"] == "backward_elimination" and m["n_charges"] == nc)
        rn_all = [m for m in comp_models if m["method"] == "random" and m["n_charges"] == nc]
        rn_best = min(rn_all, key=lambda m: m["train_rel_rmse"])
        overall_best = be_m if be_m["train_rel_rmse"] <= rn_best["train_rel_rmse"] else rn_best
        for tag, m_obj in (("backward_elimination", be_m), ("random_best_of_10", rn_best)):
            with torch.no_grad():
                pred_v = eng.energies(np.asarray(m_obj["positions_A"]), np.asarray(m_obj["charges_e"]), ds_val)
                wv, relv, unwv = energy_error_statistics(pred_v, tgt_val, val_w)
            comp_rows.append(
                {
                    "n_charges": nc,
                    "method": tag,
                    "train_rel_rmse": float(m_obj["train_rel_rmse"]),
                    "val_rel_rmse": float(relv.item()),
                    "val_w_rmse_kJ_mol": float(wv.item()),
                    "val_unw_rmse_kJ_mol": float(unwv.item()),
                }
            )
        pmf_n = eng.pmf_curve(np.asarray(overall_best["positions_A"]), np.asarray(overall_best["charges_e"]), pmf_d, orientations_per_distance=pmf_ori, temperature_K=CONFIG["temperature_K"], seed=CONFIG["random_seed"] + 505)
        pmf_best_by_n[nc] = pmf_n["pmf_kJ_mol"]
        print(
            f"  n={nc}: BE(tr={be_m['train_rel_rmse']:.4f}, val={comp_rows[-2]['val_rel_rmse']:.4f}) | "
            f"Rand10(tr={rn_best['train_rel_rmse']:.4f}, val={comp_rows[-1]['val_rel_rmse']:.4f})",
            flush=True,
        )

    write_csv(out_dir / "compression_summary.csv", comp_rows)
    pmf_rows = []
    for i, d_val in enumerate(pmf_d):
        row = {"distance_A": float(d_val), "pmf_ref_kJ_mol": float(pmf_ref["pmf_kJ_mol"][i])}
        for nc in range(1, n_ref + 1):
            row[f"pmf_n{nc}_kJ_mol"] = float(pmf_best_by_n[nc][i])
        pmf_rows.append(row)
    write_csv(out_dir / "pmf_curves.csv", pmf_rows)

    summary = {
        "status": "completed",
        "total_runtime_seconds": time.perf_counter() - t_all,
        "output_directory": str(out_dir),
        "p6_vs_p10_rel": p6_vs_p10_rel,
        "opt_q_scale": opt_q_scale,
        "hessian_eigs": hessian_eigs_store,
        "basin_summary": basin_summary,
        "census_summary": census_summary,
        "global_optimizers_summary": global_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['total_runtime_seconds']:.1f} s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
