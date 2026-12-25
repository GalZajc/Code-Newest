from __future__ import annotations

import csv
import gc
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from run_bem_quad_and_cache_study import MS_PARAMS, build_six_sphere_scene
from src.bem_dh import DirectBEMSolver
from src.multisphere_dh import MultiSphereDHSolver
from src.sphere_mesh import build_multisphere_mesh


CONFIG: dict[str, Any] = {
    "experiment_name": "bem_memory_and_convergence_limit",
    "random_seed": MS_PARAMS["random_seed"],
    "frequencies_fp64": [1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13],         # N_tri = 120 .. 20280 (up to 12.26 GB dense matrix)
    "frequencies_fp32": [1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 15, 16], # N_tri = 120 .. 30720 (up to 14.06 GB dense matrix)
    "modes": ["none", "volume"],
    "near_factor": 3.0,
    "med_factor": 20.0,
    "med_order": 2,
    "near_outer_order": 5,
    "spectral_p_ref": 16,
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required on GAREY")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = PROJECT_ROOT / "OUTPUT" / f"{CONFIG['experiment_name']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    gpu_props = torch.cuda.get_device_properties(0)
    vram_total_gb = gpu_props.total_memory / (1024 ** 3)
    meta = {
        "config": CONFIG,
        "hostname": platform.node(),
        "gpu": gpu_props.name,
        "vram_total_gb": round(vram_total_gb, 2),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "timestamp": stamp,
    }
    (out_dir / "parameters.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"GPU: {gpu_props.name} ({vram_total_gb:.2f} GB VRAM)", flush=True)

    spheres, pos, q, lab = build_six_sphere_scene()
    eps_in = float(MS_PARAMS["epsilon_in"])
    eps_out = float(MS_PARAMS["epsilon_out"])
    kappa = float(MS_PARAMS["kappa_A_inverse"])
    coul = float(MS_PARAMS["coulomb_prefactor_kJ_mol_A_e2"])

    ms = MultiSphereDHSolver(
        spheres,
        maximum_order=int(CONFIG["spectral_p_ref"]),
        epsilon_out=eps_out,
        kappa_A_inverse=kappa,
        coulomb_prefactor_kJ_mol_A_e2=coul,
        device="cuda",
        dtype="float64",
        solver="gmres",
        gmres_rtol=1.0e-12,
    )
    maskA = np.array([True, True, True, False, False, False], dtype=bool)
    e_reac_ref = float(ms.solve_charges(pos, q, lab).reaction_energy_kJ_mol)
    e_bind_ref = float(ms.solve_two_cluster_binding(pos, q, lab, maskA).binding_energy_kJ_mol)
    del ms
    gc.collect()
    torch.cuda.empty_cache()
    print(f"MultiSphere p=16 ref: E_reac={e_reac_ref:.6f}, DeltaE={e_bind_ref:.6f} kJ/mol", flush=True)

    rows: list[dict[str, Any]] = []

    for dt, freqs in (("float32", CONFIG["frequencies_fp32"]), ("float64", CONFIG["frequencies_fp64"])):
        bytes_per_elem = 4 if dt == "float32" else 8
        for mode in CONFIG["modes"]:
            # For fp64 we only need `volume` at large k>=8 (and both at k<=6) to keep run crisp while getting full scaling!
            for k in freqs:
                if dt == "float64" and mode == "none" and k > 8:
                    continue
                mesh = build_multisphere_mesh(spheres, frequency=k, radius_correction=mode)
                ntri = int(mesh.triangles.shape[0])
                mat_gb = (4.0 * ntri * ntri * bytes_per_elem) / (1024 ** 3)

                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                status = "ok"
                t_asm = float("nan")
                t_solve = float("nan")
                err_reac = float("nan")
                err_bind = float("nan")
                iters_r = -1
                iters_b = -1
                peak_vram_gb = float("nan")
                peak_rss_gb = float("nan")

                try:
                    solver_mode = "lu" if ntri <= 1200 else "gmres"
                    b = DirectBEMSolver(
                        mesh.triangles,
                        mesh.component_labels,
                        epsilon_in=eps_in,
                        epsilon_out=eps_out,
                        kappa_A_inverse=kappa,
                        coulomb_prefactor_kJ_mol_A_e2=coul,
                        device="cuda",
                        dtype=dt,
                        solver=solver_mode,
                        near_factor=float(CONFIG["near_factor"]),
                        med_factor=float(CONFIG["med_factor"]),
                        med_order=int(CONFIG["med_order"]),
                        near_outer_order=int(CONFIG["near_outer_order"]),
                        use_adjacency_guard=True,
                    )
                    t_asm = float(b.assembly_time_s)
                    ts = time.perf_counter()
                    rr = b.solve_charges(pos, q, lab)
                    rb = b.solve_two_cluster_binding(pos, q, lab, [0, 1, 2])
                    t_solve = time.perf_counter() - ts
                    err_reac = abs(rr.reaction_energy_kJ_mol - e_reac_ref) / abs(e_reac_ref)
                    err_bind = abs(rb.binding_energy_kJ_mol - e_bind_ref) / abs(e_bind_ref)
                    iters_r = int(rr.iterations)
                    iters_b = int(rb.iterations)
                    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    peak_rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
                    del b
                except torch.cuda.OutOfMemoryError:
                    status = "oom_vram"
                    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    peak_rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()

                rows.append({
                    "dtype": dt,
                    "mode": mode,
                    "k": k,
                    "N_tri": ntri,
                    "system_2N": 2 * ntri,
                    "matrix_gb": mat_gb,
                    "peak_vram_gb": peak_vram_gb,
                    "peak_rss_gb": peak_rss_gb,
                    "t_asm_s": t_asm,
                    "t_solve_s": t_solve,
                    "err_reac": err_reac,
                    "err_bind": err_bind,
                    "iters_reac": iters_r,
                    "iters_bind": iters_b,
                    "status": status,
                })
                print(
                    f"  {dt:7s} {mode:6s} k={k:2d} N={ntri:5d} | mat={mat_gb:4.2f} GB peak_vram={peak_vram_gb:5.2f} GB | "
                    f"asm={t_asm:6.2f}s solve={t_solve:5.2f}s (it={iters_r}/{iters_b}) | "
                    f"err_reac={err_reac:.2e} err_bind={err_bind:.2e} [{status}]",
                    flush=True,
                )
                if status != "ok":
                    break

    write_csv(out_dir / "scaling_limit.csv", rows)
    print(f"\nDONE! Saved {len(rows)} rows to {out_dir / 'scaling_limit.csv'}", flush=True)


if __name__ == "__main__":
    main()
