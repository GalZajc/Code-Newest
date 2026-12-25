from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bem_dh import DirectBEMSolver
from src.gaunt import real_solid_harmonics_torch, real_spherical_harmonics_np
from src.geometry import DielectricSphere
from src.multisphere_dh import MultiSphereDHSolver
from src.single_sphere_fit import (
    ChargeModel,
    assignment_metrics,
    fit_local_model,
    perturb_exact_model,
)
from src.single_sphere_pair import (
    SingleSpherePairSpectralEngine,
    make_orientation_dataset,
)
from src.sphere_mesh import build_multisphere_mesh


class SingleSphereFitTests(unittest.TestCase):
    def test_real_solid_harmonics_values_and_autograd_everywhere(self) -> None:
        rng = np.random.default_rng(123)
        # Include origin (0,0,0), +/- z-axis poles, x/y axes, and general points!
        pts_np = np.vstack(
            [
                np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.65], [0.0, 0.0, -0.45], [0.5, 0.0, 0.0], [0.0, -0.7, 0.0]]),
                rng.uniform(-0.8, 0.8, size=(12, 3)),
            ]
        )
        p = 6
        pts_t = torch.tensor(pts_np, dtype=torch.float64, requires_grad=True)
        out_t = real_solid_harmonics_torch(pts_t, p)

        # Reference via real_spherical_harmonics_np * r^l
        r = np.linalg.norm(pts_np, axis=1)
        Y_np = real_spherical_harmonics_np(pts_np, p)
        deg = np.array([l for l in range(p + 1) for _ in range(2 * l + 1)], dtype=np.float64)
        ref_np = Y_np * (r[:, None] ** deg[None, :])
        np.testing.assert_allclose(out_t.detach().numpy(), ref_np, rtol=1.0e-13, atol=1.0e-14)

        # Exact autograd check including at origin and poles (ZERO NaNs!)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: real_solid_harmonics_torch(x, 4),
                (pts_t[:8],),
                eps=1.0e-6,
                atol=1.0e-8,
                rtol=1.0e-6,
            )
        )

    def test_spectral_pair_engine_matches_two_cluster_binding_exact(self) -> None:
        R = 5.5
        d_list = [12.0, 16.0]
        ds = make_orientation_dataset(d_list, orientations_per_distance=3, seed=77)
        engine = SingleSpherePairSpectralEngine(
            radius_A=R,
            distances_A=d_list,
            epsilon_in=4.0,
            epsilon_out=78.54,
            kappa_A_inverse=0.125,
            coulomb_prefactor_kJ_mol_A_e2=1389.35457644382,
            maximum_order=6,
            device="cpu",
            dtype="float64",
        )
        pos = np.array([[1.2, -2.1, 0.9], [-2.5, 1.4, -1.8], [0.4, 0.8, 3.1]], dtype=np.float64)
        q = np.array([0.9, -0.65, 0.4], dtype=np.float64)
        e_eng = engine.energies(pos, q, ds).detach().numpy()

        for s in range(ds.sample_count):
            d = float(ds.distances_A[s])
            pos_a = pos @ ds.rotation_a[s].T
            pos_b = pos @ ds.rotation_b[s].T + np.array([d, 0.0, 0.0])
            spheres = [
                DielectricSphere((0.0, 0.0, 0.0), R, 4.0, "A"),
                DielectricSphere((d, 0.0, 0.0), R, 4.0, "B"),
            ]
            sol = MultiSphereDHSolver(
                spheres,
                epsilon_out=78.54,
                kappa_A_inverse=0.125,
                coulomb_prefactor_kJ_mol_A_e2=1389.35457644382,
                maximum_order=6,
                device="cpu",
                dtype="float64",
                solver="lu",
            )
            res = sol.solve_two_cluster_binding(
                np.vstack((pos_a, pos_b)),
                np.concatenate((q, q)),
                np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
                np.array([True, False], dtype=bool),
            )
            self.assertAlmostEqual(float(e_eng[s]), float(res.binding_energy_kJ_mol), places=11)

    def test_quadratic_charge_cache_matches_direct_energies(self) -> None:
        ds = make_orientation_dataset([12.5, 17.0], orientations_per_distance=4, seed=18)
        engine = SingleSpherePairSpectralEngine(
            radius_A=5.0,
            distances_A=[12.5, 17.0],
            maximum_order=5,
            device="cpu",
            dtype="float64",
        )
        pos = np.array([[0.8, -1.5, 2.0], [-2.0, 1.1, -0.5], [0.1, 0.2, -2.5]], dtype=np.float64)
        K_s = engine.quadratic_energy_matrices(pos, ds)
        rng = np.random.default_rng(19)
        q_batch = rng.normal(size=(10, 3))
        e_quad = engine.energies_from_quadratic(K_s, q_batch)
        for bi in range(10):
            e_dir = engine.energies(pos, q_batch[bi], ds)
            torch.testing.assert_close(e_dir, e_quad[bi], rtol=1.0e-12, atol=1.0e-12)

    def test_spectral_pair_engine_consistent_with_bem_icosphere(self) -> None:
        R = 4.0
        d = 10.0
        ds = make_orientation_dataset([d], orientations_per_distance=1, seed=5)
        ds.rotation_a[:] = np.eye(3)
        ds.rotation_b[:] = np.eye(3)
        pos = np.array([[1.2, -0.6, 0.5], [-0.9, 1.1, -0.4]], dtype=np.float64)
        q = np.array([1.0, -0.6], dtype=np.float64)

        engine = SingleSpherePairSpectralEngine(
            radius_A=R,
            distances_A=[d],
            epsilon_in=4.0,
            epsilon_out=78.54,
            kappa_A_inverse=0.125,
            maximum_order=7,
            device="cpu",
            dtype="float64",
        )
        e_spec = float(engine.energies(pos, q, ds).item())

        sp = [
            DielectricSphere((0.0, 0.0, 0.0), R, 4.0, "A"),
            DielectricSphere((d, 0.0, 0.0), R, 4.0, "B"),
        ]
        errs = []
        for freq in (2, 4):
            mesh = build_multisphere_mesh(sp, frequency=freq, radius_correction="volume")
            bem = DirectBEMSolver(
                mesh.triangles,
                mesh.component_labels,
                epsilon_in=4.0,
                epsilon_out=78.54,
                kappa_A_inverse=0.125,
                coulomb_prefactor_kJ_mol_A_e2=1389.35457644382,
                device="cpu",
                dtype="float64",
                solver="lu",
            )
            res_bem = bem.solve_two_cluster_binding(
                np.vstack((pos, pos + np.array([d, 0.0, 0.0]))),
                np.concatenate((q, q)),
                np.array([0, 0, 1, 1], dtype=np.int64),
                cluster_A_components=[0],
            )
            errs.append(abs(e_spec - float(res_bem.binding_energy_kJ_mol)) / max(abs(e_spec), 1.0e-12))
        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[1], 0.05)

    def test_charge_model_constraints_and_local_recovery(self) -> None:
        R = 5.5
        ds = make_orientation_dataset([12.0, 15.0, 19.0], orientations_per_distance=8, seed=31)
        engine = SingleSpherePairSpectralEngine(
            radius_A=R,
            distances_A=[12.0, 15.0, 19.0],
            maximum_order=6,
            device="cpu",
            dtype="float64",
        )
        ref_pos = np.array([[2.0, 1.5, -1.0], [-1.8, 2.2, 1.1], [0.5, -2.6, 0.8]], dtype=np.float64)
        ref_q = np.array([0.85, -0.55, 0.40], dtype=np.float64)
        Q_tot = float(np.sum(ref_q))
        with torch.no_grad():
            target = engine.energies(ref_pos, ref_q, ds).detach()

        # Verify ChargeModel hard constraints including origin point
        cm = ChargeModel(
            np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [-1.0, 2.0, 1.0]]),
            np.array([1.0, -2.0, 3.0]),
            maximum_radius_A=0.98 * R,
            fixed_total_charge_e=Q_tot,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )
        p_out = cm.positions()
        q_out = cm.charges()
        self.assertTrue(bool(torch.all(torch.linalg.vector_norm(p_out, dim=1) < 0.98 * R).item()))
        self.assertAlmostEqual(float(torch.sum(q_out).item()), Q_tot, places=12)

        # Verify local recovery from small perturbation
        rng = np.random.default_rng(99)
        init_pos, init_q = perturb_exact_model(
            ref_pos, ref_q,
            position_sigma_A=0.02 * R, charge_sigma_e=0.02,
            maximum_radius_A=0.98 * R, fixed_total_charge=True, rng=rng,
        )
        res = fit_local_model(
            engine, ds, target, init_pos, init_q,
            fixed_total_charge_e=Q_tot,
            position_radius_fraction=0.985,
            temperature_K=298.15,
            weight_floor=0.02,
            adam_steps=0,
            adam_learning_rate=0.03,
            lbfgs_steps=80,
            lbfgs_history_size=25,
            gradient_clip_norm=10.0,
        )
        m = assignment_metrics(res.positions_A, res.charges_e, ref_pos, ref_q, allow_global_sign_flip=False)
        self.assertLess(res.relative_rmse, 1.0e-4)
        self.assertLess(float(m["position_rms_A"]), 0.05)
        self.assertLess(float(m["charge_rms_e"]), 0.02)
        self.assertAlmostEqual(float(np.sum(res.charges_e)), Q_tot, places=11)

    def test_backward_elimination_reduces_charges_cleanly(self) -> None:
        from src.single_sphere_fit import run_initialization_experiment
        R = 5.5
        ds = make_orientation_dataset([12.0, 16.0], orientations_per_distance=6, seed=55)
        engine = SingleSpherePairSpectralEngine(
            radius_A=R, distances_A=[12.0, 16.0], maximum_order=5, device="cpu", dtype="float64"
        )
        ref_pos = np.array([[2.0, 1.0, -1.0], [-1.5, 2.0, 1.0], [0.5, -2.5, 0.5], [-0.4, -0.5, 2.2]], dtype=np.float64)
        ref_q = np.array([0.9, -0.7, 0.6, -0.3], dtype=np.float64)
        with torch.no_grad():
            target = engine.energies(ref_pos, ref_q, ds).detach()
        cfg = {
            "random_seed": 123,
            "sampling": {"boltzmann_temperature_K": 298.15, "boltzmann_weight_floor": 0.02},
            "optimization": {
                "candidate_charge_counts": [1, 2, 3, 4],
                "position_radius_fraction": 0.985,
                "adam_steps": 40,
                "adam_learning_rate": 0.035,
                "lbfgs_steps": 20,
                "lbfgs_history_size": 20,
                "gradient_clip_norm": 10.0,
                "random_restarts_per_n": 1,
            },
        }
        rows, models = run_initialization_experiment(engine, ds, target, ref_pos, ref_q, cfg)
        be_rows = [r for r in rows if r["method"] == "backward_elimination"]
        self.assertEqual(sorted(r["n_charges"] for r in be_rows), [1, 2, 3, 4])
        # Every fitted model strictly preserves net total charge
        Q_tot = float(np.sum(ref_q))
        for m in models:
            self.assertAlmostEqual(float(np.sum(m["fit"]["charges_e"])), Q_tot, places=10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_cpu_gpu_energy_and_gradient_parity(self) -> None:
        ds = make_orientation_dataset([12.0, 15.0], orientations_per_distance=6, seed=44)
        pos_np = np.array([[1.4, -2.0, 1.1], [-1.9, 0.7, 2.3], [0.2, 1.8, -2.1]], dtype=np.float64)
        q_np = np.array([0.8, -0.5, 0.3], dtype=np.float64)

        results = {}
        for dev in ("cpu", "cuda"):
            eng = SingleSpherePairSpectralEngine(
                radius_A=5.5, distances_A=[12.0, 15.0], maximum_order=6, device=dev, dtype="float64"
            )
            p_t = torch.tensor(pos_np, device=eng.device, dtype=torch.float64, requires_grad=True)
            q_t = torch.tensor(q_np, device=eng.device, dtype=torch.float64, requires_grad=True)
            e_t = eng.energies(p_t, q_t, ds)
            w = torch.linspace(0.7, 1.3, e_t.numel(), device=eng.device, dtype=torch.float64)
            torch.sum(w * e_t).backward()
            results[dev] = (
                e_t.detach().cpu().numpy(),
                p_t.grad.detach().cpu().numpy(),
                q_t.grad.detach().cpu().numpy(),
            )

        for idx in range(3):
            np.testing.assert_allclose(results["cpu"][idx], results["cuda"][idx], rtol=1.0e-12, atol=1.0e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
