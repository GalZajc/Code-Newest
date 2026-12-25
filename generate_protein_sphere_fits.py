"""Generate all 4 BSA (4F5S) dielectric-sphere approximations across K = 1..50 spheres.

Saves compact .npz sphere bundles + geometric diagnostics into Code-Newest/INPUT/protein_spheres_4F5S/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.protein_spheres import build_protein_sdf_grid_from_mesh, fit_protein_spheres

CONFIG: dict[str, Any] = {
    "atoms_npz": "INPUT/protein_meshes_4F5S/bsa_4f5s_atoms.npz",
    "ses_mesh_npz": "INPUT/protein_meshes_4F5S/ref_unbiased_qem_14000.npz",
    "out_dir": "INPUT/protein_spheres_4F5S",
    "voxel_spacing_A": 0.90,
    "min_gap_A": 0.25,
    "random_seed": 42,
    "K_values": [1, 3, 6, 12, 20, 35, 50],
    "methods": [
        "greedy_inscribed",
        "greedy_charge_weighted",
        "kmeans_inscribed_opt",
        "protruding_volume_fit",
    ],
}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = PROJECT_ROOT / CONFIG["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    atoms = np.load(PROJECT_ROOT / CONFIG["atoms_npz"])
    pos = np.asarray(atoms["positions_A"], dtype=np.float64)
    q = np.asarray(atoms["charges_e"], dtype=np.float64)
    mesh = np.load(PROJECT_ROOT / CONFIG["ses_mesh_npz"])

    print("Building exact SES SDF grid (h = 0.90 A) from 14k BSA SES mesh...", flush=True)
    grid = build_protein_sdf_grid_from_mesh(
        mesh["vertices"], mesh["faces"],
        voxel_spacing_A=float(CONFIG["voxel_spacing_A"]),
    )
    print(
        f"  Grid shape={grid.phi_ses.shape}, interior pts={grid.interior_pts_A.shape[0]}, "
        f"V_SES={grid.volume_A3:.1f} A^3 ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for method in CONFIG["methods"]:
        print(f"\n=== Method: {method} ===", flush=True)
        for K in CONFIG["K_values"]:
            c, r, meta = fit_protein_spheres(
                grid, int(K),
                method=method,
                charge_positions_A=pos,
                charges_e=q,
                min_gap_A=float(CONFIG["min_gap_A"]),
                seed=int(CONFIG["random_seed"]),
            )
            fname = f"{method}_K{K:02d}.npz"
            np.savez_compressed(out_dir / fname, centers_A=c, radii_A=r)
            rows.append({"file": fname, **meta})
            print(
                f"  K={meta['K_actual']:2d} | V/V_SES={meta['volume_ratio']:5.2f} | IoU={meta['iou']:.3f} "
                f"(under={meta['underfill_frac']:5.1%}, over={meta['overfill_frac']:4.1%}) | "
                f"q_in={meta['abs_q_inside_frac']:5.1%} (net_in={meta['net_q_in']:+6.2f}e, ext={meta['net_q_ext']:+6.2f}e) | "
                f"gap={meta['min_sphere_gap_A']:5.2f}A ({meta['fit_time_s']:.1f}s)",
                flush=True,
            )

    csv_path = out_dir / "sphere_fits_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s! Saved {len(rows)} sphere fits to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
