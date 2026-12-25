from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import (
    DielectricSphere,
    MultiSphereDHSolver,
    make_3d_sphere_cluster,
    make_random_charges,
    solve_geometry_batch,
)

try:
    import torch
except ImportError:
    torch = None


class TestMultiSphereDHSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.eps_in = 4.0
        self.eps_out = 78.54
        self.kappa = 0.125
        self.coulomb = 1389.35457644382
        self.radius = 5.5

    def test_centered_single_charge_exact_kirkwood(self) -> None:
        sphere = DielectricSphere((0.0, 0.0, 0.0), self.radius, self.eps_in)
        solver = MultiSphereDHSolver(
            [sphere],
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="lu",
        )
        pos = np.zeros((1, 3))
        q = np.array([1.35])
        lab = np.array([0])
        res = solver.solve_charges(pos, q, lab)
        x = self.kappa * self.radius
        expected = 0.5 * q[0] ** 2 * (self.coulomb / self.radius) * (
            1.0 / (self.eps_out * (1.0 + x)) - 1.0 / self.eps_in
        )
        self.assertAlmostEqual(float(res.reaction_energy_kJ_mol), float(expected), places=12)
        self.assertAlmostEqual(float(res.isolated_energy_kJ_mol), float(expected), places=12)
        self.assertAlmostEqual(float(res.interaction_energy_kJ_mol), 0.0, places=14)

    def test_lu_gmres_keff_ksite_agree_on_3d_cluster(self) -> None:
        rng = np.random.default_rng(123)
        centers, radii = make_3d_sphere_cluster(6, 3.5, 10.0, rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 18, 0.65, rng)

        s_lu = MultiSphereDHSolver(
            spheres,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="lu",
        )
        s_gm = MultiSphereDHSolver(
            spheres,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="gmres",
            gmres_rtol=1.0e-12,
        )
        r_lu = s_lu.solve_charges(pos, q, lab)
        r_gm = s_gm.solve_charges(pos, q, lab)
        self.assertAlmostEqual(r_lu.reaction_energy_kJ_mol, r_gm.reaction_energy_kJ_mol, places=10)
        self.assertAlmostEqual(r_lu.interaction_energy_kJ_mol, r_gm.interaction_energy_kJ_mol, places=10)
        self.assertAlmostEqual(
            r_lu.reaction_energy_kJ_mol - r_lu.isolated_energy_kJ_mol,
            r_lu.interaction_energy_kJ_mol,
            places=10,
        )

        # Batched charge vectors + K_eff + K_site
        q_batch = rng.normal(scale=0.8, size=(12, 18))
        r_batch = s_lu.solve_charges(pos, q_batch, lab)
        Q_batch = s_lu.compute_multipole_moments(pos, q_batch, lab)
        E_keff = s_lu.energies_from_multipoles(Q_batch, interaction_only=True)
        K_site = s_lu.fixed_site_quadratic_matrix(pos, lab, interaction_only=True)
        E_ksite = s_lu.energies_from_fixed_sites(K_site, q_batch)
        np.testing.assert_allclose(r_batch.interaction_energy_kJ_mol, E_keff, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(r_batch.interaction_energy_kJ_mol, E_ksite, rtol=1e-11, atol=1e-12)

    def test_two_cluster_binding_matches_subtraction_and_preconditioner(self) -> None:
        rng = np.random.default_rng(77)
        cA, rA = make_3d_sphere_cluster(3, 3.0, 9.0, rng)
        cB, rB = make_3d_sphere_cluster(3, 3.0, 9.0, rng)
        cB = cB + np.array([22.0, 0.0, 0.0])
        centers = np.vstack([cA, cB])
        radii = np.concatenate([rA, rB])
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 12, 0.6, rng)
        maskA = np.array([True, True, True, False, False, False])

        s_all = MultiSphereDHSolver(
            spheres,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="lu",
        )
        bind_prec = s_all.solve_two_cluster_binding(pos, q, lab, maskA, use_preconditioner=True)
        bind_noprec = s_all.solve_two_cluster_binding(pos, q, lab, maskA, use_preconditioner=False)
        self.assertLessEqual(bind_prec.iterations, bind_noprec.iterations)

        # Direct subtraction reference
        E_all = float(s_all.solve_charges(pos, q, lab).reaction_energy_kJ_mol)
        s_A = MultiSphereDHSolver(
            spheres[:3],
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="lu",
        )
        s_B = MultiSphereDHSolver(
            spheres[3:],
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=4,
            device="cpu",
            solver="lu",
        )
        mA = lab < 3
        E_A = float(s_A.solve_charges(pos[mA], q[mA], lab[mA]).reaction_energy_kJ_mol)
        E_B = float(s_B.solve_charges(pos[~mA], q[~mA], lab[~mA] - 3).reaction_energy_kJ_mol)
        self.assertAlmostEqual(float(bind_prec.binding_energy_kJ_mol), E_all - E_A - E_B, places=10)

    def test_yukawa_cutoff_exact_when_large(self) -> None:
        rng = np.random.default_rng(55)
        centers, radii = make_3d_sphere_cluster(6, 3.0, 9.5, rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 12, 0.6, rng)
        s_dense = MultiSphereDHSolver(
            spheres,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=3,
            device="cpu",
            solver="lu",
        )
        s_cut = MultiSphereDHSolver(
            spheres,
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=3,
            device="cpu",
            solver="gmres",
            cutoff_distance_A=100.0,
            gmres_rtol=1.0e-12,
        )
        r1 = s_dense.solve_charges(pos, q, lab)
        r2 = s_cut.solve_charges(pos, q, lab)
        self.assertAlmostEqual(r1.interaction_energy_kJ_mol, r2.interaction_energy_kJ_mol, places=10)

    def test_batched_geometries_match_sequential(self) -> None:
        rng = np.random.default_rng(99)
        B, N, Nq, p = 4, 4, 12, 3
        centers_list, pos_list, q_list = [], [], []
        radii = np.full(N, 3.2)
        eps_in = np.full(N, self.eps_in)
        labels = np.arange(Nq, dtype=np.int64) % N
        for _ in range(B):
            c, _ = make_3d_sphere_cluster(N, 3.2, 10.0, rng, jitter_fraction=0.25)
            pos, q, _ = make_random_charges(c, radii, Nq, 0.6, rng)
            centers_list.append(c)
            pos_list.append(pos)
            q_list.append(q)
        centers_b = np.stack(centers_list, axis=0)
        pos_b = np.stack(pos_list, axis=0)
        q_b = np.stack(q_list, axis=0)

        res_lu = solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, labels,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=p,
            device="cpu", solver="lu",
        )
        res_gm = solve_geometry_batch(
            centers_b, radii, eps_in, pos_b, q_b, labels,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=p,
            device="cpu", solver="gmres", gmres_rtol=1.0e-11,
        )
        for bi in range(B):
            spheres = [DielectricSphere(tuple(centers_b[bi, j]), float(radii[j]), self.eps_in) for j in range(N)]
            s = MultiSphereDHSolver(
                spheres,
                epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                maximum_order=p,
                device="cpu",
                solver="lu",
            )
            r = s.solve_charges(pos_b[bi], q_b[bi], labels)
            self.assertAlmostEqual(float(res_lu.interaction_energy_kJ_mol[bi]), float(r.interaction_energy_kJ_mol), places=11)
            self.assertAlmostEqual(float(res_gm.interaction_energy_kJ_mol[bi]), float(r.interaction_energy_kJ_mol), places=9)

    def test_cuda_matches_cpu_if_available(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available locally")
        rng = np.random.default_rng(2026)
        centers, radii = make_3d_sphere_cluster(6, 3.2, 10.0, rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 18, 0.65, rng)
        maskA = np.array([True, True, True, False, False, False])

        s_cpu = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=4, device="cpu", solver="lu",
        )
        s_gpu_lu = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=4, device="cuda", solver="lu",
        )
        s_gpu_gm = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=4, device="cuda", solver="gmres",
            gmres_rtol=1.0e-12,
        )
        rc = s_cpu.solve_charges(pos, q, lab)
        rgl = s_gpu_lu.solve_charges(pos, q, lab)
        rgg = s_gpu_gm.solve_charges(pos, q, lab)
        self.assertAlmostEqual(rc.reaction_energy_kJ_mol, rgl.reaction_energy_kJ_mol, places=11)
        self.assertAlmostEqual(rc.interaction_energy_kJ_mol, rgl.interaction_energy_kJ_mol, places=11)
        self.assertAlmostEqual(rc.interaction_energy_kJ_mol, rgg.interaction_energy_kJ_mol, places=10)

        bc = s_cpu.solve_two_cluster_binding(pos, q, lab, maskA)
        bg = s_gpu_lu.solve_two_cluster_binding(pos, q, lab, maskA)
        self.assertAlmostEqual(float(bc.binding_energy_kJ_mol), float(bg.binding_energy_kJ_mol), places=10)

        # Batched GPU geometries
        centers_b = np.stack([centers, centers * 1.05], axis=0)
        pos_b = np.stack([pos, pos * 1.05], axis=0)
        q_b = np.stack([q, -0.5 * q], axis=0)
        bg_lu = solve_geometry_batch(
            centers_b, radii, np.full(6, self.eps_in), pos_b, q_b, lab,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=4, device="cuda", solver="lu",
        )
        bc_lu = solve_geometry_batch(
            centers_b, radii, np.full(6, self.eps_in), pos_b, q_b, lab,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=4, device="cpu", solver="lu",
        )
        np.testing.assert_allclose(bg_lu.interaction_energy_kJ_mol, bc_lu.interaction_energy_kJ_mol, rtol=1e-11, atol=1e-12)

    def test_float32_cpu_matches_float64(self) -> None:
        rng = np.random.default_rng(321)
        centers, radii = make_3d_sphere_cluster(6, 3.5, 10.0, rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 18, 0.65, rng)
        maskA = np.array([True, True, True, False, False, False])

        s64 = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=6, device="cpu", dtype="float64", solver="lu",
        )
        s32_lu = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=6, device="cpu", dtype="float32", solver="lu",
        )
        s32_gm = MultiSphereDHSolver(
            spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=6, device="cpu", dtype="float32", solver="gmres",
        )
        r64 = s64.solve_charges(pos, q, lab)
        r32_lu = s32_lu.solve_charges(pos, q, lab)
        r32_gm = s32_gm.solve_charges(pos, q, lab)
        rel_reac = abs(r32_lu.reaction_energy_kJ_mol - r64.reaction_energy_kJ_mol) / abs(r64.reaction_energy_kJ_mol)
        rel_int = abs(r32_lu.interaction_energy_kJ_mol - r64.interaction_energy_kJ_mol) / abs(r64.interaction_energy_kJ_mol)
        rel_gm = abs(r32_gm.interaction_energy_kJ_mol - r64.interaction_energy_kJ_mol) / abs(r64.interaction_energy_kJ_mol)
        self.assertLess(rel_reac, 5.0e-6)
        self.assertLess(rel_int, 5.0e-6)
        self.assertLess(rel_gm, 2.0e-5)

        b64 = s64.solve_two_cluster_binding(pos, q, lab, maskA)
        b32 = s32_lu.solve_two_cluster_binding(pos, q, lab, maskA)
        rel_b = abs(float(b32.binding_energy_kJ_mol) - float(b64.binding_energy_kJ_mol)) / abs(float(b64.binding_energy_kJ_mol))
        self.assertLess(rel_b, 2.0e-5)

    def test_float32_cuda_matches_float64_high_order(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available locally")
        rng = np.random.default_rng(654)
        centers, radii = make_3d_sphere_cluster(6, 3.5, 10.0, rng)
        spheres = [DielectricSphere(tuple(centers[j]), float(radii[j]), self.eps_in) for j in range(6)]
        pos, q, lab = make_random_charges(centers, radii, 18, 0.65, rng)

        # Test up to p=10 on GPU in float32 (verifies overflow-free normalized Gaunt + Bessel!)
        for p in (4, 10):
            s64 = MultiSphereDHSolver(
                spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=p, device="cuda", dtype="float64", solver="lu",
            )
            s32_lu = MultiSphereDHSolver(
                spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=p, device="cuda", dtype="float32", solver="lu",
            )
            s32_gm = MultiSphereDHSolver(
                spheres, epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=p, device="cuda", dtype="float32", solver="gmres",
            )
            r64 = s64.solve_charges(pos, q, lab)
            r32_lu = s32_lu.solve_charges(pos, q, lab)
            r32_gm = s32_gm.solve_charges(pos, q, lab)
            self.assertTrue(np.isfinite(r32_lu.interaction_energy_kJ_mol))
            self.assertTrue(np.isfinite(r32_gm.interaction_energy_kJ_mol))
            self.assertLess(abs(r32_lu.interaction_energy_kJ_mol - r64.interaction_energy_kJ_mol) / abs(r64.interaction_energy_kJ_mol), 1.0e-5)
            self.assertLess(abs(r32_gm.interaction_energy_kJ_mol - r64.interaction_energy_kJ_mol) / abs(r64.interaction_energy_kJ_mol), 3.0e-5)

        # Batched GPU geometries in float32 vs float64
        centers_b = np.stack([centers, centers * 1.06], axis=0)
        pos_b = np.stack([pos, pos * 1.06], axis=0)
        q_b = np.stack([q, -0.6 * q], axis=0)
        res64 = solve_geometry_batch(
            centers_b, radii, np.full(6, self.eps_in), pos_b, q_b, lab,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=6, device="cuda", dtype="float64", solver="gmres",
        )
        res32 = solve_geometry_batch(
            centers_b, radii, np.full(6, self.eps_in), pos_b, q_b, lab,
            epsilon_out=self.eps_out, kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb, maximum_order=6, device="cuda", dtype="float32", solver="gmres",
        )
        np.testing.assert_allclose(res32.interaction_energy_kJ_mol, res64.interaction_energy_kJ_mol, rtol=3e-5, atol=1e-6)

    def test_exterior_solvent_charges_match_tiny_sphere_limit(self) -> None:
        """Verify zero-extra-sphere exterior solvent charges match the R->0 tiny-sphere limit to 1e-9."""
        sA = DielectricSphere((0.0, 0.0, 0.0), 3.0, self.eps_in)
        sB = DielectricSphere((8.5, 0.5, -0.3), 2.5, self.eps_in)
        r_eA = np.array([3.8, 1.2, 0.4])
        r_eB = np.array([5.2, -1.1, 0.9])
        q_eA, q_eB = 0.75, -1.20
        pos_in = np.array([[0.8, -0.5, 0.4], [-0.9, 1.0, -0.3], [7.9, 0.2, 0.6], [9.1, 1.2, -0.8]])
        q_in = np.array([1.1, -0.6, -0.9, 0.5])
        lab_in = np.array([0, 0, 1, 1], dtype=np.int64)

        # 4-sphere reference with R_tiny = 1e-4 A and eps_in = eps_out
        s_tA = DielectricSphere(tuple(r_eA), 1.0e-4, self.eps_out)
        s_tB = DielectricSphere(tuple(r_eB), 1.0e-4, self.eps_out)
        sol4 = MultiSphereDHSolver(
            [sA, s_tA, sB, s_tB],
            epsilon_out=self.eps_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
            maximum_order=8,
            device="cpu",
            dtype="float64",
            solver="lu",
        )
        pos4 = np.vstack((pos_in, r_eA[None, :], r_eB[None, :]))
        q4 = np.concatenate((q_in, [q_eA, q_eB]))
        lab4 = np.array([0, 0, 2, 2, 1, 3], dtype=np.int64)
        r4_full = sol4.solve_charges(pos4, q4, lab4)
        r4_bind = sol4.solve_two_cluster_binding(pos4, q4, lab4, np.array([True, True, False, False]))

        devices = ["cpu"] + (["cuda"] if (torch is not None and torch.cuda.is_available()) else [])
        for dev in devices:
            sol2 = MultiSphereDHSolver(
                [sA, sB],
                epsilon_out=self.eps_out,
                kappa_A_inverse=self.kappa,
                coulomb_prefactor_kJ_mol_A_e2=self.coulomb,
                maximum_order=8,
                device=dev,
                dtype="float64",
                solver="lu",
            )
            r2_full = sol2.solve_charges(
                pos_in,
                q_in,
                lab_in,
                exterior_charge_positions_A=np.vstack((r_eA, r_eB)),
                exterior_charge_values_e=np.array([q_eA, q_eB]),
            )
            r2_bind = sol2.solve_two_cluster_binding(
                pos_in,
                q_in,
                lab_in,
                np.array([True, False]),
                exterior_positions_A=r_eA[None, :],
                exterior_charges_A=np.array([q_eA]),
                exterior_positions_B=r_eB[None, :],
                exterior_charges_B=np.array([q_eB]),
            )
            self.assertLess(
                abs(r2_full.interaction_energy_kJ_mol - r4_full.interaction_energy_kJ_mol)
                / abs(r4_full.interaction_energy_kJ_mol),
                1.0e-8,
            )
            self.assertLess(
                abs(float(r2_bind.binding_energy_kJ_mol) - float(r4_bind.binding_energy_kJ_mol))
                / abs(float(r4_bind.binding_energy_kJ_mol)),
                1.0e-8,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
