from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from src.bem_dh import DirectBEMSolver
from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver
from src.sphere_mesh import build_multisphere_mesh, geodesic_icosphere


class TestDirectBEMSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.eps_in = 4.0
        self.eps_out = 78.54
        self.kappa = 0.125
        self.coulomb = 1389.35457644382

    def test_geodesic_icosphere_counts_and_volume_preservation(self) -> None:
        for k in (1, 2, 3, 4):
            R = 3.2
            v, f, r_eff, area, vol = geodesic_icosphere(k, R, radius_correction="volume")
            self.assertEqual(f.shape[0], 20 * k * k)
            self.assertEqual(v.shape[0], 10 * k * k + 2)
            self.assertAlmostEqual(vol, (4.0 * math.pi / 3.0) * (R ** 3), places=10)
            self.assertGreater(r_eff, R)

    def test_single_sphere_converges_to_exact_kirkwood(self) -> None:
        R = 3.5
        sp = [DielectricSphere((0.0, 0.0, 0.0), R, self.eps_in)]
        pos = np.array([[0.8, -0.5, 0.4], [-0.9, 0.7, -0.3]], dtype=np.float64)
        q = np.array([1.2, -0.7], dtype=np.float64)
        lab = np.array([0, 0], dtype=np.int64)

        s_ref = MultiSphereDHSolver(
            sp,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=12,
            device="cpu",
        )
        E_ref = float(s_ref.solve_charges(pos, q, lab).reaction_energy_kJ_mol)

        errs = []
        for freq in (2, 4):
            mesh = build_multisphere_mesh(sp, freq, radius_correction="volume")
            bem = DirectBEMSolver(
                mesh.triangles,
                mesh.component_labels,
                epsilon_in=self.eps_in,
                epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device="cpu",
                dtype="float64",
                solver="lu",
            )
            E_bem = bem.solve_charges(pos, q, lab).reaction_energy_kJ_mol
            errs.append(abs(E_bem - E_ref) / abs(E_ref))

        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[1], 1.0e-4)

    def test_two_cluster_binding_lu_gmres_and_fp32_agree(self) -> None:
        spheres = [
            DielectricSphere((-5.5, 0.0, 0.0), 2.5, self.eps_in),
            DielectricSphere((-2.5, 4.6, 0.0), 2.2, self.eps_in),
            DielectricSphere((5.5, 0.3, 0.0), 2.6, self.eps_in),
            DielectricSphere((2.5, -4.6, 0.0), 2.0, self.eps_in),
        ]
        pos = np.array(
            [
                [-5.0, 0.4, 0.2],
                [-2.7, 4.2, -0.3],
                [5.1, 0.5, 0.1],
                [2.3, -4.2, 0.4],
            ],
            dtype=np.float64,
        )
        q = np.array([1.2, -0.8, -1.1, 0.7], dtype=np.float64)
        lab = np.array([0, 1, 2, 3], dtype=np.int64)
        mesh = build_multisphere_mesh(spheres, 2, radius_correction="volume")

        bem_lu = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
        )
        bem_gm = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="gmres",
        )
        bem_32 = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float32", solver="gmres",
        )

        # Direct subtraction E_AB - E_A - E_B
        E_AB = bem_lu.solve_charges(pos, q, lab).reaction_energy_kJ_mol
        mA = build_multisphere_mesh(spheres[:2], 2, radius_correction="volume")
        mB = build_multisphere_mesh(spheres[2:], 2, radius_correction="volume")
        E_A = DirectBEMSolver(
            mA.triangles, mA.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
        ).solve_charges(pos[:2], q[:2], np.array([0, 1])).reaction_energy_kJ_mol
        E_B = DirectBEMSolver(
            mB.triangles, mB.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
        ).solve_charges(pos[2:], q[2:], np.array([0, 1])).reaction_energy_kJ_mol
        dE_sub = E_AB - E_A - E_B

        dE_lu = bem_lu.solve_two_cluster_binding(pos, q, lab, [0, 1]).binding_energy_kJ_mol
        dE_gm = bem_gm.solve_two_cluster_binding(pos, q, lab, [0, 1]).binding_energy_kJ_mol
        dE_32 = bem_32.solve_two_cluster_binding(pos, q, lab, [0, 1]).binding_energy_kJ_mol

        self.assertAlmostEqual(dE_lu, dE_sub, places=10)
        self.assertLess(abs(dE_gm - dE_lu) / abs(dE_lu), 1.0e-8)
        self.assertLess(abs(dE_32 - dE_lu) / abs(dE_lu), 2.0e-5)

    def test_cuda_matches_cpu_if_available(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available locally")
        spheres = [
            DielectricSphere((-3.5, 0.0, 0.0), 2.4, self.eps_in),
            DielectricSphere((3.5, 0.0, 0.0), 2.6, self.eps_in),
        ]
        pos = np.array([[-3.0, 0.5, 0.2], [3.1, -0.4, 0.3]], dtype=np.float64)
        q = np.array([1.1, -0.9], dtype=np.float64)
        lab = np.array([0, 1], dtype=np.int64)
        mesh = build_multisphere_mesh(spheres, 2, radius_correction="volume")

        b_cpu = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
        )
        b_g64 = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cuda", dtype="float64", solver="gmres",
        )
        b_g32 = DirectBEMSolver(
            mesh.triangles, mesh.component_labels,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cuda", dtype="float32", solver="gmres",
        )
        e_cpu = b_cpu.solve_two_cluster_binding(pos, q, lab, [0]).binding_energy_kJ_mol
        e_g64 = b_g64.solve_two_cluster_binding(pos, q, lab, [0]).binding_energy_kJ_mol
        e_g32 = b_g32.solve_two_cluster_binding(pos, q, lab, [0]).binding_energy_kJ_mol
        self.assertLess(abs(e_g64 - e_cpu) / abs(e_cpu), 1.0e-8)
        self.assertLess(abs(e_g32 - e_cpu) / abs(e_cpu), 2.0e-5)

    def test_topological_adjacency_safeguard(self) -> None:
        """Verify adjacency guard catches all self, edge, and vertex neighbors even on a stretched mesh."""
        from src.bem_dh import _triangle_geometry_np, find_topological_adjacent_pairs

        # Create an anisotropically stretched ellipsoid mesh (aspect ratio 4:1:0.5)
        v_s, f_s, _, _, _ = geodesic_icosphere(2, 4.0, radius_correction="volume")
        tris = v_s[f_s]
        tris_stretched = tris.copy()
        tris_stretched[:, :, 0] *= 4.0
        tris_stretched[:, :, 2] *= 0.5
        geom = _triangle_geometry_np(tris_stretched)
        adj_i, adj_j = find_topological_adjacent_pairs(geom)
        N = tris_stretched.shape[0]
        # On a closed icosphere (N=80), every triangle has 1 self + 3 edge + 8..9 vertex = 12..13 adjacent pairs
        self.assertGreaterEqual(adj_i.size, 11 * N)
        # Solve with near_factor=0.0 but use_adjacency_guard=True must stay finite & accurate
        b_guard = DirectBEMSolver(
            tris_stretched, np.zeros(N, dtype=np.int64),
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
            near_factor=0.0, near_gap_factor=0.0, med_factor=10.0, use_adjacency_guard=True,
        )
        b_ref = DirectBEMSolver(
            tris_stretched, np.zeros(N, dtype=np.int64),
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
            near_factor=3.5, med_factor=20.0, use_adjacency_guard=True,
        )
        pos = np.array([[2.0, 0.4, 0.2], [-3.0, -0.5, -0.3]])
        q = np.array([1.0, -0.7])
        e_g = b_guard.solve_charges(pos, q).reaction_energy_kJ_mol
        e_r = b_ref.solve_charges(pos, q).reaction_energy_kJ_mol
        self.assertLess(abs(e_g - e_r) / abs(e_r), 2.0e-3)

    def test_four_precomputation_modes_match_direct_bem(self) -> None:
        """All 4 precomputation/reuse modes (including homodimer & GPU if available) must match DirectBEMSolver."""
        from src.bem_cache import (
            BEMFixedGeometryChargeSweep,
            BEMFixedPositionsMagnitudeSweep,
            BEMPoseAndChargeSweep,
            BEMRigidPoseSweep,
            rigid_transform_points,
        )

        # Build two distinct bodies (A: 2-sphere cluster, B: 1 sphere) to test general cluster + 2-body support
        vA1, fA1, _, _, _ = geodesic_icosphere(2, 2.2, center_A=(-1.8, 0.0, 0.0), radius_correction="volume")
        vA2, fA2, _, _, _ = geodesic_icosphere(2, 1.9, center_A=(2.6, 0.3, 0.0), radius_correction="volume")
        tri_A1, tri_A2 = vA1[fA1], vA2[fA2]
        tri_A = np.concatenate((tri_A1, tri_A2), axis=0)
        lab_A = np.concatenate((np.zeros(tri_A1.shape[0], dtype=np.int64), np.ones(tri_A2.shape[0], dtype=np.int64)))
        pos_A = np.array([[-1.9, 0.4, 0.2], [-1.3, -0.5, -0.3], [2.4, 0.5, 0.1]])
        q_A = np.array([1.2, -0.7, 0.8])
        clab_A = np.array([0, 0, 1], dtype=np.int64)

        vB, fB, _, _, _ = geodesic_icosphere(2, 2.4, radius_correction="volume")
        tri_B_loc = vB[fB]
        lab_B = np.zeros(tri_B_loc.shape[0], dtype=np.int64)
        pos_B_loc = np.array([[0.6, 0.3, -0.4], [-0.5, -0.4, 0.5]])
        q_B = np.array([-1.1, 0.6])
        clab_B = np.array([0, 0], dtype=np.int64)

        # Arbitrary 3D rotation & translation for pose B
        th = 0.73
        R_B = np.array([
            [np.cos(th), -np.sin(th), 0.0],
            [np.sin(th),  np.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ])
        t_B = np.array([1.2, 6.8, 0.9])

        tri_B_world = rigid_transform_points(tri_B_loc, R_B, t_B)
        pos_B_world = rigid_transform_points(pos_B_loc, R_B, t_B)

        tri_full = np.concatenate((tri_A, tri_B_world), axis=0)
        lab_full = np.concatenate((lab_A, np.full(tri_B_world.shape[0], 2, dtype=np.int64)))
        pos_full = np.concatenate((pos_A, pos_B_world), axis=0)
        q_full = np.concatenate((q_A, q_B))
        clab_full = np.concatenate((clab_A, np.full(q_B.shape[0], 2, dtype=np.int64)))

        devices = ["cpu"]
        if torch is not None and torch.cuda.is_available():
            devices.append("cuda")

        for dev in devices:
            direct = DirectBEMSolver(
                tri_full, lab_full,
                epsilon_in=self.eps_in, epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device=dev, dtype="float64", solver="lu",
                near_factor=3.0, med_factor=20.0, med_order=2, near_outer_order=5,
            )
            ref_tot = direct.solve_charges(pos_full, q_full, clab_full).reaction_energy_kJ_mol
            ref_bind = direct.solve_two_cluster_binding(pos_full, q_full, clab_full, [0, 1]).binding_energy_kJ_mol

            # Mode 1: RigidPoseSweep (use matching quadrature orders so we test exact algebraic equivalence!)
            m1 = BEMRigidPoseSweep(
                tri_A, pos_A, q_A, tri_B_loc, pos_B_loc, q_B,
                labels_A=lab_A, charge_labels_A=clab_A, labels_B=lab_B, charge_labels_B=clab_B,
                epsilon_in=self.eps_in, epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device=dev, dtype="float64",
                intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
                cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
            )
            r1 = m1.evaluate_pose(R_B, t_B)
            self.assertLess(abs(r1.binding_reaction_energy_kJ_mol - ref_bind) / abs(ref_bind), 1.0e-7)
            self.assertLess(abs(r1.total_reaction_energy_kJ_mol - ref_tot) / abs(ref_tot), 1.0e-8)

            # Mode 2: PoseAndChargeSweep
            m2 = BEMPoseAndChargeSweep(
                tri_A, tri_B_loc, labels_A=lab_A, labels_B=lab_B,
                epsilon_in=self.eps_in, epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device=dev, dtype="float64",
                intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
                cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
            )
            r2 = m2.evaluate(pos_A, q_A, pos_B_loc, q_B, rotation_B=R_B, translation_B=t_B, charge_labels_A=clab_A, charge_labels_B=clab_B)
            self.assertLess(abs(r2.binding_reaction_energy_kJ_mol - ref_bind) / abs(ref_bind), 1.0e-7)
            self.assertLess(abs(r2.total_reaction_energy_kJ_mol - ref_tot) / abs(ref_tot), 1.0e-8)

            # Mode 3: FixedGeometryChargeSweep
            m3 = BEMFixedGeometryChargeSweep(
                tri_full, lab_full, cluster_A_components=[0, 1],
                epsilon_in=self.eps_in, epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device=dev, dtype="float64",
            )
            self.assertLess(abs(m3.evaluate_reaction_energy(pos_full, q_full, clab_full) - ref_tot) / abs(ref_tot), 1.0e-11)
            self.assertLess(abs(m3.evaluate_binding_energy(pos_full, q_full, clab_full) - ref_bind) / abs(ref_bind), 1.0e-10)

            # Mode 4: FixedPositionsMagnitudeSweep (single & batched!)
            m4 = BEMFixedPositionsMagnitudeSweep(
                tri_full, pos_full, lab_full, clab_full, cluster_A_components=[0, 1],
                epsilon_in=self.eps_in, epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                device=dev, dtype="float64",
            )
            self.assertLess(abs(float(m4.evaluate_reaction_energy(q_full)) - ref_tot) / abs(ref_tot), 1.0e-10)
            self.assertLess(abs(float(m4.evaluate_binding_energy(q_full)) - ref_bind) / abs(ref_bind), 1.0e-9)
            q_batch = np.stack([q_full, -q_full, 2.0 * q_full], axis=0)
            e_batch = m4.evaluate_binding_energy(q_batch)
            self.assertAlmostEqual(float(e_batch[0]), ref_bind, places=8)
            self.assertAlmostEqual(float(e_batch[1]), ref_bind, places=8)
            self.assertAlmostEqual(float(e_batch[2]), 4.0 * ref_bind, places=7)

        # Also test homodimer reuse (identical_bodies=True)
        m1_homo = BEMRigidPoseSweep(
            tri_B_loc, pos_B_loc, q_B, identical_bodies=True,
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64",
            intra_near_factor=3.0, intra_med_factor=20.0, intra_med_order=2, intra_near_outer_order=5,
            cross_near_factor=3.0, cross_med_factor=20.0, cross_med_order=2, cross_near_outer_order=5,
        )
        t_h = np.array([0.0, 0.0, 6.2])
        tri_h2 = rigid_transform_points(tri_B_loc, R_B, t_h)
        pos_h2 = rigid_transform_points(pos_B_loc, R_B, t_h)
        d_homo = DirectBEMSolver(
            np.concatenate((tri_B_loc, tri_h2), axis=0),
            np.concatenate((np.zeros(tri_B_loc.shape[0], dtype=np.int64), np.ones(tri_h2.shape[0], dtype=np.int64))),
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            device="cpu", dtype="float64", solver="lu",
        )
        ref_h = d_homo.solve_two_cluster_binding(
            np.concatenate((pos_B_loc, pos_h2), axis=0),
            np.concatenate((q_B, q_B)),
            np.array([0, 0, 1, 1], dtype=np.int64),
            [0],
        ).binding_energy_kJ_mol
        got_h = m1_homo.evaluate_pose(R_B, t_h).binding_reaction_energy_kJ_mol
        self.assertLess(abs(got_h - ref_h) / abs(ref_h), 1.0e-7)

    def test_autotune_quadrature_profile(self) -> None:
        """Verify autotune_bem_quadrature produces valid profile & works in DirectBEMSolver."""
        from src.bem_autotune import autotune_bem_quadrature

        prof = autotune_bem_quadrature(n_triangles=1000, budget_fraction=0.10, device="cpu", dtype="float64", kappa_A_inverse=self.kappa)
        self.assertTrue(prof.use_adjacency_guard)
        self.assertGreater(prof.near_factor, 0.0)
        self.assertGreaterEqual(prof.med_factor, prof.near_factor)
        self.assertIn(prof.med_order, (1, 2, 4, 5))
        self.assertIn(prof.near_outer_order, (2, 5, 6))
        v_t, f_t, _, _, _ = geodesic_icosphere(2, 4.0, radius_correction="volume")
        tris = v_t[f_t]
        sol = DirectBEMSolver(
            tris, np.zeros(tris.shape[0], dtype=np.int64),
            epsilon_in=self.eps_in, epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa, device="cpu", dtype="float64",
            quadrature_profile=prof,
        )
        e = sol.solve_charges(np.array([[0.0, 0.0, 0.0]]), np.array([1.0])).reaction_energy_kJ_mol
        self.assertLess(e, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
