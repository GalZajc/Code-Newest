"""Unit tests for exact PQR atom-atom and BEM triangle-mesh collision detection."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.protein_collision import (
    ProteinHomodimerCollisionChecker,
    quaternion_to_rotation_matrix,
    random_unit_quaternions,
    random_unit_vectors,
    triangles_intersect_exact_3d,
)


def _sat_pair(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(
        triangles_intersect_exact_3d(
            a[0, 0], a[0, 1], a[0, 2],
            a[1, 0], a[1, 1], a[1, 2],
            a[2, 0], a[2, 1], a[2, 2],
            b[0, 0], b[0, 1], b[0, 2],
            b[1, 0], b[1, 1], b[1, 2],
            b[2, 0], b[2, 1], b[2, 2],
        )
    )


def test_sat_triangle_edge_cases() -> None:
    t0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    # 1. Piercing interior
    t_pierce = np.array([[0.25, 0.25, -1.0], [0.25, 0.25, 1.0], [2.0, 2.0, 0.0]])
    assert _sat_pair(t0, t_pierce) is True

    # 2. Skew edge crossing (all vertices far from the other triangle!)
    t_skew = np.array([[0.4, -0.5, -0.5], [0.4, 0.5, 0.5], [0.4, 1.0, -2.0]])
    assert _sat_pair(t0, t_skew) is True

    # 3. Near miss separated by 1e-4 along z
    t_near = t0 + np.array([0.0, 0.0, 1.0e-4])
    assert _sat_pair(t0, t_near) is False

    # 4. Coplanar overlapping
    t_cop_ov = np.array([[0.2, 0.2, 0.0], [1.2, 0.2, 0.0], [0.2, 1.2, 0.0]])
    assert _sat_pair(t0, t_cop_ov) is True

    # 5. Coplanar disjoint
    t_cop_dis = np.array([[0.6, 0.6, 0.0], [1.6, 0.6, 0.0], [0.6, 1.6, 0.0]])
    assert _sat_pair(t0, t_cop_dis) is False

    # 6. Shared single vertex touching
    t_touch = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    assert _sat_pair(t0, t_touch) is True

    # 7. Identical triangle
    assert _sat_pair(t0, t0.copy()) is True


def test_quaternion_orthogonality() -> None:
    rng = np.random.default_rng(123)
    qs = random_unit_quaternions(50, rng)
    for q in qs:
        assert q[0] >= 0.0
        R = quaternion_to_rotation_matrix(q)
        assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-13
        assert abs(np.linalg.det(R) - 1.0) < 1e-13


def test_exact_parity_against_bruteforce_bsa() -> None:
    atoms = np.load(PROJECT_ROOT / "INPUT/protein_meshes_4F5S/bsa_4f5s_atoms.npz")
    mesh = np.load(PROJECT_ROOT / "INPUT/protein_meshes_4F5S/ses_qem_flip_vol_8000.npz")
    pos = atoms["positions_A"].astype(np.float64)
    rad = atoms["radii_A"].astype(np.float64)
    verts = mesh["vertices"].astype(np.float64)
    faces = mesh["faces"].astype(np.int64)
    tris = verts[faces]

    checker = ProteinHomodimerCollisionChecker(pos, rad, verts, faces)
    rng = np.random.default_rng(2026)

    # Check 25 challenging close-contact poses (d in 50..85 A) against exact brute force for atoms!
    us = random_unit_vectors(25, rng)
    qs = random_unit_quaternions(25, rng)
    ds = rng.uniform(50.0, 88.0, size=25)

    for i in range(25):
        R = quaternion_to_rotation_matrix(qs[i])
        t = ds[i] * us[i]
        res = checker.check_pose(R, t, compute_min_atom_gap=True)

        # Brute-force exact atom check (using scipy cKDTree with max radius 4.0 A — exact!)
        from scipy.spatial import cKDTree
        pos_B = pos @ R.T + t[None, :]
        tree_A = cKDTree(pos)
        tree_B = cKDTree(pos_B)
        pairs = tree_A.query_ball_tree(tree_B, r=4.01)
        bf_ov = False
        for ia, jlist in enumerate(pairs):
            if not jlist:
                continue
            js = np.asarray(jlist, dtype=np.int64)
            rsum = rad[ia] + rad[js]
            d2 = np.sum((pos_B[js] - pos[ia][None, :]) ** 2, axis=1)
            if np.any((rsum > 0.0) & (d2 < rsum * rsum)):
                bf_ov = True
                break
        assert res.atoms_overlap == bf_ov, f"Atom mismatch on pose {i}: {res.atoms_overlap} vs {bf_ov}"

    # Verify early-exit at d > 2 * R_max
    R0 = quaternion_to_rotation_matrix(qs[0])
    res_far = checker.check_pose(R0, np.array([105.0, 0.0, 0.0]))
    assert res_far.status == "none" and not res_far.mesh_overlap and not res_far.atoms_overlap

    # Verify d = 0 catches both
    res_zero = checker.check_pose(np.eye(3), np.zeros(3))
    assert res_zero.status == "both"

    # Benchmark speed on 500 random close poses (d = 65 A)
    us_b = random_unit_vectors(500, rng)
    qs_b = random_unit_quaternions(500, rng)
    t0 = time.perf_counter()
    counts = {"none": 0, "mesh_only": 0, "atoms_only": 0, "both": 0}
    for i in range(500):
        r = checker.check_pose(quaternion_to_rotation_matrix(qs_b[i]), 65.0 * us_b[i])
        counts[r.status] += 1
    dt = time.perf_counter() - t0
    print(f"500 close BSA poses (d=65 A): {dt*1000:.1f} ms ({dt/500*1000:.3f} ms/pose), counts={counts}")


if __name__ == "__main__":
    test_sat_triangle_edge_cases()
    test_quaternion_orthogonality()
    test_exact_parity_against_bruteforce_bsa()
    print("ALL COLLISION TESTS PASSED!")
