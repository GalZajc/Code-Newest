"""Complete Single-Sphere Charge Compression & Optimization Study (Code-Newest Spectral Engine).

Reproduces and accelerates all single-sphere studies from Code-New using the exact
differentiable analytical spectral solver ``SingleSpherePairSpectralEngine``:
  1. CPU/GPU energy & autograd gradient agreement + fixed-position quadratic K_s speedup.
  2. Free vs hard-fixed net total charge (homodimer sign-flip identifiability test).
  3. Perturb-and-recover local basin of attraction around the exact 6-charge solution.
  4. Charge compression hierarchy n = 6 -> 1: backward elimination vs random restarts.
  5. Out-of-sample validation orientation error + orientational PMF curve W(d).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.single_sphere_fit import (
    boltzmann_weights,
    energy_error_statistics,
    run_basin_experiment,
    run_fixed_total_experiment,
    run_initialization_experiment,
)
from src.single_sphere_pair import (
    OrientationDataset,
    SingleSpherePairSpectralEngine,
    make_orientation_dataset,
    synchronize_device,
)

LINE_THICKNESS = 1.15  # LINETHICKNESS
DOT_SIZE = 3.8  # DOT SIZE


def parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-sphere exact spectral charge-fitting study")
    p.add_argument("--config", default="config_single_sphere_fit.json")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def load_configuration(path: str | Path, quick: bool) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_quick_mode"] = bool(quick)
    if quick:
        cfg["sampling"]["orientations_per_distance"] = 6
        cfg["sampling"]["validation_orientations_per_distance"] = 10
        cfg["sampling"]["pmf_orientations_per_distance"] = 32
        cfg["optimization"]["adam_steps"] = 60
        cfg["optimization"]["lbfgs_steps"] = 25
        cfg["optimization"]["local_stability_lbfgs_steps"] = 40
        cfg["optimization"]["random_restarts_per_n"] = 2
        cfg["optimization"]["basin_repetitions"] = 2
        cfg["benchmark"]["timed_repetitions"] = 6
        cfg["benchmark"]["charge_batches"] = 256
    return cfg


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


def reference_arrays(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray([c["position_A"] for c in config["reference_charges"]], dtype=np.float64)
    q = np.asarray([c["q_e"] for c in config["reference_charges"]], dtype=np.float64)
    return pos, q


def build_engine(config: dict[str, Any], device: str) -> SingleSpherePairSpectralEngine:
    phys = config["physical"]
    spec = config["spectral"]
    return SingleSpherePairSpectralEngine(
        radius_A=phys["sphere_radius_A"],
        distances_A=config["sampling"]["center_distances_A"],
        epsilon_in=phys["epsilon_in"],
        epsilon_out=phys["epsilon_out"],
        kappa_A_inverse=phys["kappa_A_inverse"],
        coulomb_prefactor_kJ_mol_A_e2=phys["coulomb_prefactor_kJ_mol_A_e2"],
        maximum_order=spec["maximum_order"],
        device=device,
        dtype=spec["dtype"],
    )


def benchmark_engine_and_quadratic(
    config: dict[str, Any],
    dataset: OrientationDataset,
    positions: np.ndarray,
    charges: np.ndarray,
) -> dict[str, Any]:
    bench = config["benchmark"]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    timings: dict[str, Any] = {}
    vals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for dev in devices:
        eng = build_engine(config, dev)
        for _ in range(int(bench["warmup_repetitions"])):
            _ = eng.energies(positions, charges, dataset)
        synchronize_device(eng.device)
        t0 = time.perf_counter()
        for _ in range(int(bench["timed_repetitions"])):
            e = eng.energies(positions, charges, dataset)
        synchronize_device(eng.device)
        dt_eval = (time.perf_counter() - t0) / max(1, int(bench["timed_repetitions"]))

        p_t = torch.tensor(positions, device=eng.device, dtype=eng.dtype, requires_grad=True)
        q_t = torch.tensor(charges, device=eng.device, dtype=eng.dtype, requires_grad=True)
        e_t = eng.energies(p_t, q_t, dataset)
        w = torch.linspace(0.7, 1.3, e_t.numel(), device=eng.device, dtype=eng.dtype)
        torch.sum(w * e_t).backward()
        synchronize_device(eng.device)
        vals[dev] = (
            e_t.detach().cpu().numpy(),
            p_t.grad.detach().cpu().numpy(),
            q_t.grad.detach().cpu().numpy(),
        )

        # Quadratic K_s benchmark
        rng = np.random.default_rng(int(config["random_seed"]) + 707)
        B = int(bench["charge_batches"])
        q_b = rng.normal(size=(B, charges.size))
        q_b += (float(np.sum(charges)) - np.sum(q_b, axis=1))[:, None] / charges.size
        q_bt = torch.as_tensor(q_b, device=eng.device, dtype=eng.dtype)

        synchronize_device(eng.device)
        t0 = time.perf_counter()
        K_s = eng.quadratic_energy_matrices(positions, dataset)
        synchronize_device(eng.device)
        t_build_K = time.perf_counter() - t0

        synchronize_device(eng.device)
        t0 = time.perf_counter()
        e_q = eng.energies_from_quadratic(K_s, q_bt)
        synchronize_device(eng.device)
        t_quad = time.perf_counter() - t0

        e_dir0 = eng.energies(positions, q_bt[0], dataset)
        max_quad_err = float(torch.max(torch.abs(e_dir0 - e_q[0])).detach().cpu())

        timings[dev] = {
            "precompute_ms": eng.precompute_seconds * 1e3,
            "energy_batch_ms": dt_eval * 1e3,
            "samples_per_sec": dataset.sample_count / max(dt_eval, 1e-12),
            "build_K_s_ms": t_build_K * 1e3,
            "eval_quad_batch_ms": t_quad * 1e3,
            "charge_batches": B,
            "max_quad_abs_err": max_quad_err,
            "matrix_storage_KB": eng.matrix_storage_bytes / 1024.0,
        }

    agreement: dict[str, float] = {}
    if "cuda" in vals:
        for idx, name in enumerate(("energy", "position_grad", "charge_grad")):
            diff = np.abs(vals["cpu"][idx] - vals["cuda"][idx])
            agreement[f"{name}_max_abs"] = float(np.max(diff))
            agreement[f"{name}_max_rel"] = float(np.max(diff / np.maximum(np.abs(vals["cpu"][idx]), 1e-12)))

    return {"timings": timings, "cpu_gpu_agreement": agreement}


def make_summary_plot(
    out_dir: Path,
    basin_rows: list[dict[str, Any]],
    init_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    pmf_data: dict[str, Any],
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=210)

    # (a) Local basin recovery rate & median energy error
    ax = axes[0]
    levels = sorted({float(r["position_sigma_fraction"]) for r in basin_rows})
    rates = [100.0 * np.mean([r["success"] for r in basin_rows if float(r["position_sigma_fraction"]) == lv]) for lv in levels]
    ax.plot(
        [100.0 * lv for lv in levels], rates,
        color="#0E7490", linewidth=LINE_THICKNESS * 1.1, marker="o", markersize=DOT_SIZE,
    )
    ax.set_xscale("log")
    ax.set_ylim(-5, 108)
    ax.set_xlabel(r"Relativna začetna motnja $\sigma_r / R$ $[\%]$")
    ax.set_ylabel(r"Uspešnost obnove točne rešitve $[\%]$")
    ax.set_title(r"(a) Lokalni bazen privlačnosti ($n=6$)")
    ax.grid(True, alpha=0.25, linewidth=0.6)

    # (b) Backward elimination vs random starts + validation
    ax = axes[1]
    ns = sorted({int(r["n_charges"]) for r in init_rows})
    be = [min(float(r["final_relative_rmse"]) for r in init_rows if r["method"] == "backward_elimination" and int(r["n_charges"]) == n) for n in ns]
    rn = [min(float(r["final_relative_rmse"]) for r in init_rows if r["method"] == "random" and int(r["n_charges"]) == n) for n in ns]
    vl = [float(next(r["validation_relative_rmse"] for r in val_rows if int(r["n_charges"]) == n)) for n in ns]
    ax.plot(ns, [max(v, 1e-8) for v in rn], "--", color="#B45309", lw=LINE_THICKNESS, marker="s", ms=DOT_SIZE, label="Naključni zagoni (najboljši)")
    ax.plot(ns, [max(v, 1e-8) for v in be], "-", color="#0E7490", lw=LINE_THICKNESS * 1.15, marker="o", ms=DOT_SIZE, label="Vzvratna eliminacija (učna)")
    ax.plot(ns, [max(v, 1e-8) for v in vl], ":", color="#111827", lw=LINE_THICKNESS * 1.1, marker="^", ms=DOT_SIZE, label="Validacija (nevidene poze)")
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlabel(r"Število efektivnih nabojev $n$")
    ax.set_ylabel(r"Relativna utežena $\mathrm{RMSE}$")
    ax.set_title(r"(b) Kompresija nabojev ($n = 6 \to 1$)")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=7.5, loc="lower left")

    # (c) Orientational PMF curves W(d)
    ax = axes[2]
    d_grid = pmf_data["distances_A"]
    ax.plot(d_grid, pmf_data["reference_pmf_kJ_mol"], color="#111827", lw=LINE_THICKNESS * 1.4, label="Točna referenca ($n=6$)")
    palette = {1: "#DC2626", 2: "#D97706", 3: "#059669", 4: "#0E7490", 5: "#7C3AED"}
    for n_show in (1, 2, 3, 4, 5):
        if str(n_show) in pmf_data["by_n"]:
            ax.plot(
                d_grid, pmf_data["by_n"][str(n_show)],
                linestyle="--", color=palette[n_show], lw=LINE_THICKNESS * 0.95,
                label=f"$n = {n_show}$",
            )
    ax.set_xlabel(r"Razdalja med središčema $d$ $[\mathrm{\AA}]$")
    ax.set_ylabel(r"PMF $W(d)$ $[\mathrm{kJ/mol}]$")
    ax.set_title(r"(c) Orientacijski PMF po kompresiji")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    out_png = out_dir / "single_sphere_fit_summary.png"
    fig.savefig(out_png, dpi=210)
    plt.close(fig)
    return out_png


def main() -> int:
    args = parse_arguments()
    cfg = load_configuration(args.config, args.quick)
    if args.device is not None:
        cfg["runtime"]["device"] = args.device
    req_dev = str(cfg["runtime"]["device"]).lower()
    # Note: for tiny 1-sphere spectral tensors (2L = 162), CPU float64 has lower launch overhead
    # per tiny L-BFGS closure step, while CUDA also works seamlessly when explicitly requested!
    if req_dev == "auto":
        selected_dev = "cpu"
    else:
        selected_dev = req_dev

    seed = int(cfg["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{cfg['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    positions, charges = reference_arrays(cfg)
    dataset = make_orientation_dataset(
        cfg["sampling"]["center_distances_A"],
        cfg["sampling"]["orientations_per_distance"],
        seed + 1,
    )
    val_dataset = make_orientation_dataset(
        cfg["sampling"]["center_distances_A"],
        cfg["sampling"]["validation_orientations_per_distance"],
        seed + 2,
    )

    params = copy.deepcopy(cfg)
    params["run"] = {
        "timestamp": stamp,
        "selected_device": selected_dev,
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    (out_dir / "parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    t_all = time.perf_counter()
    bench_summary = benchmark_engine_and_quadratic(cfg, dataset, positions, charges)
    engine = build_engine(cfg, selected_dev)
    with torch.no_grad():
        target = engine.energies(positions, charges, dataset).detach()
        val_target = engine.energies(positions, charges, val_dataset).detach()

    fixed_rows, fixed_models = run_fixed_total_experiment(engine, dataset, target, positions, charges, cfg)
    basin_rows, basin_models = run_basin_experiment(engine, dataset, target, positions, charges, cfg)
    init_rows, init_models = run_initialization_experiment(engine, dataset, target, positions, charges, cfg)

    best_by_n: dict[int, dict[str, Any]] = {}
    for m in init_models:
        nc = int(m["n_charges"])
        if nc not in best_by_n or m["fit"]["relative_rmse"] < best_by_n[nc]["fit"]["relative_rmse"]:
            best_by_n[nc] = m

    val_w = boltzmann_weights(
        val_target,
        cfg["sampling"]["boltzmann_temperature_K"],
        cfg["sampling"]["boltzmann_weight_floor"],
    )
    val_rows: list[dict[str, Any]] = []
    for nc, m in sorted(best_by_n.items()):
        with torch.no_grad():
            pred = engine.energies(np.asarray(m["fit"]["positions_A"]), np.asarray(m["fit"]["charges_e"]), val_dataset)
            w_rmse, rel_rmse, unw_rmse = energy_error_statistics(pred, val_target, val_w)
        val_rows.append(
            {
                "n_charges": nc,
                "source_method": m["method"],
                "train_relative_rmse": float(m["fit"]["relative_rmse"]),
                "validation_weighted_rmse_kJ_mol": float(w_rmse.detach().cpu()),
                "validation_relative_rmse": float(rel_rmse.detach().cpu()),
                "validation_unweighted_rmse_kJ_mol": float(unw_rmse.detach().cpu()),
            }
        )

    # Orientational PMF curves
    pmf_d = cfg["sampling"]["pmf_distances_A"]
    pmf_n_ori = int(cfg["sampling"]["pmf_orientations_per_distance"])
    pmf_ref = engine.pmf_curve(positions, charges, pmf_d, orientations_per_distance=pmf_n_ori, temperature_K=cfg["sampling"]["boltzmann_temperature_K"], seed=seed + 505)
    pmf_by_n: dict[str, list[float]] = {}
    pmf_rows: list[dict[str, Any]] = []
    for nc, m in sorted(best_by_n.items()):
        cur = engine.pmf_curve(np.asarray(m["fit"]["positions_A"]), np.asarray(m["fit"]["charges_e"]), pmf_d, orientations_per_distance=pmf_n_ori, temperature_K=cfg["sampling"]["boltzmann_temperature_K"], seed=seed + 505)
        pmf_by_n[str(nc)] = cur["pmf_kJ_mol"].tolist()
    for i, d_val in enumerate(pmf_d):
        row = {"distance_A": float(d_val), "pmf_ref_kJ_mol": float(pmf_ref["pmf_kJ_mol"][i])}
        for nc_s, vals_pmf in pmf_by_n.items():
            row[f"pmf_n{nc_s}_kJ_mol"] = float(vals_pmf[i])
        pmf_rows.append(row)

    write_csv(out_dir / "fixed_total_charge.csv", fixed_rows)
    write_csv(out_dir / "local_basin.csv", basin_rows)
    write_csv(out_dir / "initialization.csv", init_rows)
    write_csv(out_dir / "validation.csv", val_rows)
    write_csv(out_dir / "pmf_curves.csv", pmf_rows)

    pmf_payload = {
        "distances_A": [float(x) for x in pmf_d],
        "reference_pmf_kJ_mol": pmf_ref["pmf_kJ_mol"].tolist(),
        "by_n": pmf_by_n,
    }
    png_path = make_summary_plot(out_dir, basin_rows, init_rows, val_rows, pmf_payload)

    summary = {
        "status": "completed",
        "output_directory": str(out_dir),
        "total_runtime_seconds": time.perf_counter() - t_all,
        "selected_device": selected_dev,
        "benchmark": bench_summary,
        "validation": val_rows,
        "plot_path": str(png_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "fitted_models.json").write_text(
        json.dumps({"models": fixed_models + basin_models + init_models}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
