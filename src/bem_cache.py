from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

try:
    import torch
except ImportError:
    torch = None

from .bem_dh import (
    DirectBEMSolver,
    _triangle_geometry_np,
    assemble_cross_blocks,
)
from .multisphere_dh import _default_gmres_rtol, gmres_torch_single


def rigid_transform_points(
    points: np.ndarray,
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> np.ndarray:
    """Apply rigid transformation x' = x @ R.T + t to points of shape (..., 3)."""
    pts = np.asarray(points, dtype=np.float64)
    out = pts.copy()
    if rotation is not None:
        R = np.asarray(rotation, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        out = out @ R.T
    if translation is not None:
        t = np.asarray(translation, dtype=np.float64)
        if t.shape != (3,):
            raise ValueError("translation must have shape (3,)")
        out = out + t
    return out


def _apply_cross_op(
    S_AB: "np.ndarray | torch.Tensor",
    K_AB: "np.ndarray | torch.Tensor",
    v_src: "np.ndarray | torch.Tensor",
    ratio: float,
    use_cuda: bool,
    n_target: int,
    n_src: int,
) -> "np.ndarray | torch.Tensor":
    """Apply off-diagonal coupling block A_{target, src} to v_src = [phi_src; q_src].

    Top n_target entries are identically zero (interior World 1 has zero inter-body coupling).
    Bottom n_target entries are (-K_k @ phi_src + ratio * S_k @ q_src).
    """
    v_phi = v_src[:n_src]
    v_q = v_src[n_src:]
    bot = (-K_AB @ v_phi) + (float(ratio) * (S_AB @ v_q))
    if use_cuda:
        assert torch is not None
        return torch.cat((torch.zeros(n_target, device=bot.device, dtype=bot.dtype), bot), dim=0)
    out = np.zeros(2 * n_target, dtype=bot.dtype)
    out[n_target:] = bot
    return out


def _solve_schur_two_cluster(
    solver_A: DirectBEMSolver,
    solver_B: DirectBEMSolver,
    S_AB: "np.ndarray | torch.Tensor",
    K_AB: "np.ndarray | torch.Tensor",
    K_BA: "np.ndarray | torch.Tensor",
    xA0: np.ndarray,
    xB0: np.ndarray,
    *,
    rtol: float,
    maxiter: int = 80,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact 2-block Schur complement solver for two coupled bodies/clusters A and B.

    Eliminates the larger cluster's perturbation algebraically using pre-factorized
    A_AA^{-1} and A_BB^{-1}, then solves the half-size well-conditioned operator
      (I - A_AA^{-1} A_AB A_BB^{-1} A_BA) dx_A = -A_AA^{-1} A_AB (x_B0 - A_BB^{-1} A_BA x_A0)
    via GMRES (typically 2-6 iterations, ZERO O(N^3) factorization!).
    """
    use_cuda = solver_A.device == "cuda"
    NA = solver_A.N
    NB = solver_B.N
    ratio = solver_A.ratio

    if use_cuda:
        assert torch is not None and solver_A.torch_dtype is not None
        tdtype = solver_A.torch_dtype
        xA0_t = torch.as_tensor(xA0, device="cuda", dtype=tdtype)
        xB0_t = torch.as_tensor(xB0, device="cuda", dtype=tdtype)
        S_BA = S_AB.T

        def apply_M_AB(vB: "torch.Tensor") -> "torch.Tensor":
            return solver_A.solve_lu_tensor_or_array(
                _apply_cross_op(S_AB, K_AB, vB, ratio, True, NA, NB)
            )

        def apply_M_BA(vA: "torch.Tensor") -> "torch.Tensor":
            return solver_B.solve_lu_tensor_or_array(
                _apply_cross_op(S_BA, K_BA, vA, ratio, True, NB, NA)
            )

        if NA <= NB:
            yB = xB0_t - apply_M_BA(xA0_t)
            rhs_A = -apply_M_AB(yB)
            dxA_t, iters = gmres_torch_single(
                lambda v: v - apply_M_AB(apply_M_BA(v)),
                rhs_A,
                precond_fn=None,
                rtol=rtol,
                maxiter=maxiter,
            )
            dxB_t = -apply_M_BA(xA0_t + dxA_t)
        else:
            yA = xA0_t - apply_M_AB(xB0_t)
            rhs_B = -apply_M_BA(yA)
            dxB_t, iters = gmres_torch_single(
                lambda v: v - apply_M_BA(apply_M_AB(v)),
                rhs_B,
                precond_fn=None,
                rtol=rtol,
                maxiter=maxiter,
            )
            dxA_t = -apply_M_AB(xB0_t + dxB_t)

        torch.cuda.synchronize()
        return dxA_t.cpu().numpy().astype(np.float64), dxB_t.cpu().numpy().astype(np.float64), int(iters)

    # CPU path
    ndtype = solver_A.np_dtype
    xA0_c = np.asarray(xA0, dtype=ndtype)
    xB0_c = np.asarray(xB0, dtype=ndtype)
    S_BA = S_AB.T

    def apply_M_AB_cpu(vB: np.ndarray) -> np.ndarray:
        return solver_A.solve_lu_tensor_or_array(
            _apply_cross_op(S_AB, K_AB, vB, ratio, False, NA, NB)
        )

    def apply_M_BA_cpu(vA: np.ndarray) -> np.ndarray:
        return solver_B.solve_lu_tensor_or_array(
            _apply_cross_op(S_BA, K_BA, vA, ratio, False, NB, NA)
        )

    cur_it = 0
    if NA <= NB:
        yB = xB0_c - apply_M_BA_cpu(xA0_c)
        rhs_A = -apply_M_AB_cpu(yB)
        if float(np.linalg.norm(rhs_A)) <= 1.0e-30:
            dxA_c = np.zeros_like(rhs_A)
        else:
            def mv_A(v: np.ndarray) -> np.ndarray:
                nonlocal cur_it
                cur_it += 1
                return v - apply_M_AB_cpu(apply_M_BA_cpu(v))

            op = LinearOperator((2 * NA, 2 * NA), matvec=mv_A, dtype=ndtype)
            dxA_c, info = gmres(op, rhs_A, rtol=rtol, atol=0.0, restart=min(40, 2 * NA), maxiter=maxiter)
            if info != 0:
                raise RuntimeError(f"BEM Schur CPU GMRES failed (info={info})")
        dxB_c = -apply_M_BA_cpu(xA0_c + dxA_c)
    else:
        yA = xA0_c - apply_M_AB_cpu(xB0_c)
        rhs_B = -apply_M_BA_cpu(yA)
        if float(np.linalg.norm(rhs_B)) <= 1.0e-30:
            dxB_c = np.zeros_like(rhs_B)
        else:
            def mv_B(v: np.ndarray) -> np.ndarray:
                nonlocal cur_it
                cur_it += 1
                return v - apply_M_BA_cpu(apply_M_AB_cpu(v))

            op = LinearOperator((2 * NB, 2 * NB), matvec=mv_B, dtype=ndtype)
            dxB_c, info = gmres(op, rhs_B, rtol=rtol, atol=0.0, restart=min(40, 2 * NB), maxiter=maxiter)
            if info != 0:
                raise RuntimeError(f"BEM Schur CPU GMRES failed (info={info})")
        dxA_c = -apply_M_AB_cpu(xB0_c + dxB_c)

    return dxA_c.astype(np.float64), dxB_c.astype(np.float64), int(cur_it)


@dataclass
class BEMPoseEvalResult:
    binding_reaction_energy_kJ_mol: float
    total_reaction_energy_kJ_mol: float
    cross_assembly_time_s: float
    solve_time_s: float
    schur_iterations: int


# =============================================================================
# MODE 1: Fixed bodies & fixed charges; sweep relative poses (R_B, t_B)
# =============================================================================
class BEMRigidPoseSweep:
    """Mode 1: Precompute high-accuracy intra-body BEM + LU + charge operators ONCE;
    sweep arbitrary relative distances and orientations of body/cluster B in O(N^2) per pose!

    Works for both 2 single bodies (optimal) and 2 multi-body clusters.
    When `identical_bodies=True` (homodimer), body B reuses A's LU factorization automatically.
    """

    def __init__(
        self,
        triangles_A: np.ndarray,
        charge_positions_A: np.ndarray,
        charge_values_A: np.ndarray,
        triangles_B: np.ndarray | None = None,
        charge_positions_B: np.ndarray | None = None,
        charge_values_B: np.ndarray | None = None,
        *,
        labels_A: Iterable[int] | np.ndarray | None = None,
        charge_labels_A: np.ndarray | None = None,
        labels_B: Iterable[int] | np.ndarray | None = None,
        charge_labels_B: np.ndarray | None = None,
        identical_bodies: bool = False,
        epsilon_in: float = 4.0,
        epsilon_out: float = 78.54,
        kappa_A_inverse: float = 0.125,
        coulomb_prefactor_kJ_mol_A_e2: float = 1389.35457644382,
        device: str = "auto",
        dtype: str = "float64",
        intra_near_factor: float = 4.0,
        intra_med_factor: float = 25.0,
        intra_med_order: int = 4,
        intra_near_outer_order: int = 6,
        cross_near_factor: float = 3.0,
        cross_near_gap_factor: float = 0.5,
        cross_med_factor: float = 20.0,
        cross_med_order: int = 2,
        cross_near_outer_order: int = 5,
        schur_rtol: float | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.identical_bodies = bool(identical_bodies)
        self.cross_near_factor = float(cross_near_factor)
        self.cross_near_gap_factor = float(cross_near_gap_factor)
        self.cross_med_factor = float(cross_med_factor)
        self.cross_med_order = int(cross_med_order)
        self.cross_near_outer_order = int(cross_near_outer_order)

        self.solver_A = DirectBEMSolver(
            triangles_A,
            labels_A,
            epsilon_in=epsilon_in,
            epsilon_out=epsilon_out,
            kappa_A_inverse=kappa_A_inverse,
            coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
            device=device,
            dtype=dtype,
            solver="lu",
            near_factor=intra_near_factor,
            med_factor=intra_med_factor,
            med_order=intra_med_order,
            near_outer_order=intra_near_outer_order,
            use_adjacency_guard=True,
            release_system_after_lu=True,
        )
        self.schur_rtol = _default_gmres_rtol(self.solver_A.dtype_name, schur_rtol)

        self.pos_A = np.asarray(charge_positions_A, dtype=np.float64)
        self.q_A = np.asarray(charge_values_A, dtype=np.float64)
        self.clab_A = None if charge_labels_A is None else np.asarray(charge_labels_A, dtype=np.int64)

        src_A = self.solver_A.source_rhs_exact(self.pos_A, self.q_A, self.clab_A)
        rhs_A = np.concatenate((src_A, np.zeros(self.solver_A.N, dtype=np.float64)))
        self.xA0 = self.solver_A.solve_linear_batch_lu(rhs_A)[:, 0].astype(np.float64)
        # Precompute rigid-body-invariant reaction energy weight vector w_A = 0.5 * q_A^T @ R_A in O(N) memory!
        self.w_A = self.solver_A.reaction_energy_weights_exact(self.pos_A, self.q_A, self.clab_A)
        self.E_iso_A = float(np.dot(self.w_A, self.xA0))

        if self.identical_bodies:
            self.triangles_B_local = np.asarray(triangles_A, dtype=np.float64).copy()
            self.solver_B = self.solver_A
            if charge_positions_B is None and charge_values_B is None:
                self.xB0 = self.xA0
                self.w_B = self.w_A
                self.E_iso_B = self.E_iso_A
            else:
                pos_B = self.pos_A if charge_positions_B is None else np.asarray(charge_positions_B, dtype=np.float64)
                q_B = self.q_A if charge_values_B is None else np.asarray(charge_values_B, dtype=np.float64)
                clab_B = self.clab_A if charge_labels_B is None else np.asarray(charge_labels_B, dtype=np.int64)
                src_B = self.solver_B.source_rhs_exact(pos_B, q_B, clab_B)
                rhs_B = np.concatenate((src_B, np.zeros(self.solver_B.N, dtype=np.float64)))
                self.xB0 = self.solver_B.solve_linear_batch_lu(rhs_B)[:, 0].astype(np.float64)
                self.w_B = self.solver_B.reaction_energy_weights_exact(pos_B, q_B, clab_B)
                self.E_iso_B = float(np.dot(self.w_B, self.xB0))
        else:
            if triangles_B is None or charge_positions_B is None or charge_values_B is None:
                raise ValueError("triangles_B, charge_positions_B, and charge_values_B are required when identical_bodies=False")
            self.triangles_B_local = np.asarray(triangles_B, dtype=np.float64).copy()
            self.solver_B = DirectBEMSolver(
                self.triangles_B_local,
                labels_B,
                epsilon_in=epsilon_in,
                epsilon_out=epsilon_out,
                kappa_A_inverse=kappa_A_inverse,
                coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                device=self.solver_A.device,
                dtype=dtype,
                solver="lu",
                near_factor=intra_near_factor,
                med_factor=intra_med_factor,
                med_order=intra_med_order,
                near_outer_order=intra_near_outer_order,
                use_adjacency_guard=True,
                release_system_after_lu=True,
            )
            pos_B = np.asarray(charge_positions_B, dtype=np.float64)
            q_B = np.asarray(charge_values_B, dtype=np.float64)
            clab_B = None if charge_labels_B is None else np.asarray(charge_labels_B, dtype=np.int64)
            src_B = self.solver_B.source_rhs_exact(pos_B, q_B, clab_B)
            rhs_B = np.concatenate((src_B, np.zeros(self.solver_B.N, dtype=np.float64)))
            self.xB0 = self.solver_B.solve_linear_batch_lu(rhs_B)[:, 0].astype(np.float64)
            self.w_B = self.solver_B.reaction_energy_weights_exact(pos_B, q_B, clab_B)
            self.E_iso_B = float(np.dot(self.w_B, self.xB0))

        self.E_iso_total = self.E_iso_A + self.E_iso_B
        self.precompute_time_s = time.perf_counter() - t0

    def evaluate_pose(
        self,
        rotation_B: np.ndarray | None = None,
        translation_B: np.ndarray | None = None,
    ) -> BEMPoseEvalResult:
        """Evaluate exact BEM binding & total reaction energy at rigid pose (R_B, t_B) of body B."""
        t0 = time.perf_counter()
        tri_B_world = rigid_transform_points(self.triangles_B_local, rotation_B, translation_B)
        geom_B_world = _triangle_geometry_np(tri_B_world)
        S_AB, K_AB, K_BA = assemble_cross_blocks(
            self.solver_A.geom,
            geom_B_world,
            kappa=self.solver_A.kappa,
            device=self.solver_A.device,
            np_dtype=self.solver_A.np_dtype,
            torch_dtype=self.solver_A.torch_dtype,
            near_factor=self.cross_near_factor,
            near_gap_factor=self.cross_near_gap_factor,
            med_factor=self.cross_med_factor,
            med_order=self.cross_med_order,
            near_outer_order=self.cross_near_outer_order,
        )
        if self.solver_A.device == "cuda" and torch is not None:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        dxA, dxB, iters = _solve_schur_two_cluster(
            self.solver_A,
            self.solver_B,
            S_AB,
            K_AB,
            K_BA,
            self.xA0,
            self.xB0,
            rtol=self.schur_rtol,
        )
        # O(N) dot product using rigid-body-invariant reaction weights!
        dE = float(np.dot(self.w_A, dxA) + np.dot(self.w_B, dxB))
        t2 = time.perf_counter()
        return BEMPoseEvalResult(
            binding_reaction_energy_kJ_mol=dE,
            total_reaction_energy_kJ_mol=self.E_iso_total + dE,
            cross_assembly_time_s=t1 - t0,
            solve_time_s=t2 - t1,
            schur_iterations=iters,
        )


# =============================================================================
# MODE 2: Fixed body shapes; sweep BOTH relative poses AND arbitrary charges
# =============================================================================
class BEMPoseAndChargeSweep:
    """Mode 2: Precompute high-accuracy intra-body BEM + LU factorizations ONCE;
    sweep arbitrary relative poses AND arbitrary charge positions/magnitudes on A and B.
    """

    def __init__(
        self,
        triangles_A: np.ndarray,
        triangles_B: np.ndarray | None = None,
        *,
        labels_A: Iterable[int] | np.ndarray | None = None,
        labels_B: Iterable[int] | np.ndarray | None = None,
        identical_bodies: bool = False,
        epsilon_in: float = 4.0,
        epsilon_out: float = 78.54,
        kappa_A_inverse: float = 0.125,
        coulomb_prefactor_kJ_mol_A_e2: float = 1389.35457644382,
        device: str = "auto",
        dtype: str = "float64",
        intra_near_factor: float = 4.0,
        intra_med_factor: float = 25.0,
        intra_med_order: int = 4,
        intra_near_outer_order: int = 6,
        cross_near_factor: float = 3.0,
        cross_near_gap_factor: float = 0.5,
        cross_med_factor: float = 20.0,
        cross_med_order: int = 2,
        cross_near_outer_order: int = 5,
        schur_rtol: float | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.identical_bodies = bool(identical_bodies)
        self.cross_near_factor = float(cross_near_factor)
        self.cross_near_gap_factor = float(cross_near_gap_factor)
        self.cross_med_factor = float(cross_med_factor)
        self.cross_med_order = int(cross_med_order)
        self.cross_near_outer_order = int(cross_near_outer_order)

        self.solver_A = DirectBEMSolver(
            triangles_A,
            labels_A,
            epsilon_in=epsilon_in,
            epsilon_out=epsilon_out,
            kappa_A_inverse=kappa_A_inverse,
            coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
            device=device,
            dtype=dtype,
            solver="lu",
            near_factor=intra_near_factor,
            med_factor=intra_med_factor,
            med_order=intra_med_order,
            near_outer_order=intra_near_outer_order,
            use_adjacency_guard=True,
        )
        self.schur_rtol = _default_gmres_rtol(self.solver_A.dtype_name, schur_rtol)

        if self.identical_bodies:
            self.triangles_B_local = np.asarray(triangles_A, dtype=np.float64).copy()
            self.solver_B = self.solver_A
        else:
            if triangles_B is None:
                raise ValueError("triangles_B is required when identical_bodies=False")
            self.triangles_B_local = np.asarray(triangles_B, dtype=np.float64).copy()
            self.solver_B = DirectBEMSolver(
                self.triangles_B_local,
                labels_B,
                epsilon_in=epsilon_in,
                epsilon_out=epsilon_out,
                kappa_A_inverse=kappa_A_inverse,
                coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                device=self.solver_A.device,
                dtype=dtype,
                solver="lu",
                near_factor=intra_near_factor,
                med_factor=intra_med_factor,
                med_order=intra_med_order,
                near_outer_order=intra_near_outer_order,
                use_adjacency_guard=True,
            )
        self.precompute_time_s = time.perf_counter() - t0

    def evaluate(
        self,
        charge_positions_A_local: np.ndarray,
        charge_values_A: np.ndarray,
        charge_positions_B_local: np.ndarray,
        charge_values_B: np.ndarray,
        *,
        rotation_B: np.ndarray | None = None,
        translation_B: np.ndarray | None = None,
        charge_labels_A: np.ndarray | None = None,
        charge_labels_B: np.ndarray | None = None,
    ) -> BEMPoseEvalResult:
        """Evaluate exact BEM binding & total reaction energy for arbitrary pose and charges."""
        t0 = time.perf_counter()
        tri_B_world = rigid_transform_points(self.triangles_B_local, rotation_B, translation_B)
        geom_B_world = _triangle_geometry_np(tri_B_world)
        S_AB, K_AB, K_BA = assemble_cross_blocks(
            self.solver_A.geom,
            geom_B_world,
            kappa=self.solver_A.kappa,
            device=self.solver_A.device,
            np_dtype=self.solver_A.np_dtype,
            torch_dtype=self.solver_A.torch_dtype,
            near_factor=self.cross_near_factor,
            near_gap_factor=self.cross_near_gap_factor,
            med_factor=self.cross_med_factor,
            med_order=self.cross_med_order,
            near_outer_order=self.cross_near_outer_order,
        )
        if self.solver_A.device == "cuda" and torch is not None:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        pos_A = np.asarray(charge_positions_A_local, dtype=np.float64)
        q_A = np.asarray(charge_values_A, dtype=np.float64)
        pos_B = np.asarray(charge_positions_B_local, dtype=np.float64)
        q_B = np.asarray(charge_values_B, dtype=np.float64)

        src_A = self.solver_A.source_rhs_exact(pos_A, q_A, charge_labels_A)
        src_B = self.solver_B.source_rhs_exact(pos_B, q_B, charge_labels_B)
        xA0 = self.solver_A.solve_linear_batch_lu(
            np.concatenate((src_A, np.zeros(self.solver_A.N, dtype=np.float64)))
        )[:, 0].astype(np.float64)
        xB0 = self.solver_B.solve_linear_batch_lu(
            np.concatenate((src_B, np.zeros(self.solver_B.N, dtype=np.float64)))
        )[:, 0].astype(np.float64)

        dxA, dxB, iters = _solve_schur_two_cluster(
            self.solver_A,
            self.solver_B,
            S_AB,
            K_AB,
            K_BA,
            xA0,
            xB0,
            rtol=self.schur_rtol,
        )
        # Rigid-body invariance: evaluate reaction potentials in body-local frames!
        reac_A0 = self.solver_A.reaction_at_points_exact(pos_A, xA0[: self.solver_A.N], xA0[self.solver_A.N :], charge_labels_A)
        reac_B0 = self.solver_B.reaction_at_points_exact(pos_B, xB0[: self.solver_B.N], xB0[self.solver_B.N :], charge_labels_B)
        d_reac_A = self.solver_A.reaction_at_points_exact(pos_A, dxA[: self.solver_A.N], dxA[self.solver_A.N :], charge_labels_A)
        d_reac_B = self.solver_B.reaction_at_points_exact(pos_B, dxB[: self.solver_B.N], dxB[self.solver_B.N :], charge_labels_B)
        E_iso = 0.5 * float(np.dot(q_A, reac_A0) + np.dot(q_B, reac_B0))
        dE = 0.5 * float(np.dot(q_A, d_reac_A) + np.dot(q_B, d_reac_B))
        t2 = time.perf_counter()
        return BEMPoseEvalResult(
            binding_reaction_energy_kJ_mol=dE,
            total_reaction_energy_kJ_mol=E_iso + dE,
            cross_assembly_time_s=t1 - t0,
            solve_time_s=t2 - t1,
            schur_iterations=iters,
        )


# =============================================================================
# MODE 3: Fixed 3D geometry; sweep arbitrary charge positions & magnitudes
# =============================================================================
class BEMFixedGeometryChargeSweep:
    """Mode 3: Precompute full 2N x 2N BEM matrix + equilibrated LU ONCE;
    sweep arbitrary charge positions and magnitudes in O(N^2 + N*M) per evaluation.
    Optionally caches isolated cluster LUs for exact perturbation binding energy Delta E.
    """

    def __init__(
        self,
        triangles: np.ndarray,
        component_labels: Iterable[int] | np.ndarray | None = None,
        *,
        cluster_A_components: Iterable[int] | None = None,
        epsilon_in: float = 4.0,
        epsilon_out: float = 78.54,
        kappa_A_inverse: float = 0.125,
        coulomb_prefactor_kJ_mol_A_e2: float = 1389.35457644382,
        device: str = "auto",
        dtype: str = "float64",
        near_factor: float = 3.0,
        near_gap_factor: float = 0.5,
        med_factor: float = 20.0,
        med_order: int = 2,
        near_outer_order: int = 5,
        use_adjacency_guard: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.solver = DirectBEMSolver(
            triangles,
            component_labels,
            epsilon_in=epsilon_in,
            epsilon_out=epsilon_out,
            kappa_A_inverse=kappa_A_inverse,
            coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
            device=device,
            dtype=dtype,
            solver="lu",
            near_factor=near_factor,
            near_gap_factor=near_gap_factor,
            med_factor=med_factor,
            med_order=med_order,
            near_outer_order=near_outer_order,
            use_adjacency_guard=use_adjacency_guard,
        )
        self.has_binding = cluster_A_components is not None
        self.solver_A: DirectBEMSolver | None = None
        self.solver_B: DirectBEMSolver | None = None
        self.mask_A: np.ndarray | None = None
        self.mask_B: np.ndarray | None = None

        if self.has_binding:
            comp_A = {int(c) for c in cluster_A_components}  # type: ignore[arg-type]
            self.comp_A = comp_A
            self.mask_A = np.isin(self.solver.labels, list(comp_A))
            self.mask_B = ~self.mask_A
            tri_arr = np.asarray(triangles, dtype=np.float64)
            self.solver_A = DirectBEMSolver(
                tri_arr[self.mask_A],
                self.solver.labels[self.mask_A],
                epsilon_in=epsilon_in,
                epsilon_out=epsilon_out,
                kappa_A_inverse=kappa_A_inverse,
                coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                device=self.solver.device,
                dtype=dtype,
                solver="lu",
                near_factor=near_factor,
                near_gap_factor=near_gap_factor,
                med_factor=med_factor,
                med_order=med_order,
                near_outer_order=near_outer_order,
                use_adjacency_guard=use_adjacency_guard,
            )
            self.solver_B = DirectBEMSolver(
                tri_arr[self.mask_B],
                self.solver.labels[self.mask_B],
                epsilon_in=epsilon_in,
                epsilon_out=epsilon_out,
                kappa_A_inverse=kappa_A_inverse,
                coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                device=self.solver.device,
                dtype=dtype,
                solver="lu",
                near_factor=near_factor,
                near_gap_factor=near_gap_factor,
                med_factor=med_factor,
                med_order=med_order,
                near_outer_order=near_outer_order,
                use_adjacency_guard=use_adjacency_guard,
            )

        self.precompute_time_s = time.perf_counter() - t0

    def evaluate_reaction_energy(
        self,
        charge_positions_A: np.ndarray,
        charge_values_e: np.ndarray,
        charge_component_labels: np.ndarray | None = None,
    ) -> float:
        """Evaluate total reaction energy using cached LU (ZERO matrix assembly or factorization)."""
        res = self.solver.solve_charges(charge_positions_A, charge_values_e, charge_component_labels)
        return float(res.reaction_energy_kJ_mol)

    def evaluate_binding_energy(
        self,
        charge_positions_A: np.ndarray,
        charge_values_e: np.ndarray,
        charge_component_labels: np.ndarray,
    ) -> float:
        """Exact perturbation binding energy Delta E using cached full + isolated LUs (O(N^2 + N*M))."""
        if not self.has_binding or self.solver_A is None or self.solver_B is None:
            raise ValueError("Pass cluster_A_components at initialization to enable cached binding energy")
        assert self.mask_A is not None and self.mask_B is not None
        pos = np.asarray(charge_positions_A, dtype=np.float64)
        q = np.asarray(charge_values_e, dtype=np.float64)
        clab = np.asarray(charge_component_labels, dtype=np.int64)
        qA_mask = np.isin(clab, list(self.comp_A))
        qB_mask = ~qA_mask

        src_A = self.solver_A.source_rhs_exact(pos[qA_mask], q[qA_mask], clab[qA_mask])
        src_B = self.solver_B.source_rhs_exact(pos[qB_mask], q[qB_mask], clab[qB_mask])
        xA0 = self.solver_A.solve_linear_batch_lu(
            np.concatenate((src_A, np.zeros(self.solver_A.N, dtype=np.float64)))
        )[:, 0].astype(np.float64)
        xB0 = self.solver_B.solve_linear_batch_lu(
            np.concatenate((src_B, np.zeros(self.solver_B.N, dtype=np.float64)))
        )[:, 0].astype(np.float64)

        idx_A = np.nonzero(self.mask_A)[0]
        idx_B = np.nonzero(self.mask_B)[0]
        r_ext = np.zeros(self.solver.N, dtype=np.float64)
        NA = self.solver_A.N
        NB = self.solver_B.N
        if self.solver.device == "cuda" and torch is not None and self.solver.torch_dtype is not None:
            iA = torch.as_tensor(idx_A, device="cuda", dtype=torch.int64)
            iB = torch.as_tensor(idx_B, device="cuda", dtype=torch.int64)
            pA_t = torch.as_tensor(xA0[:NA], device="cuda", dtype=self.solver.torch_dtype)
            qA_t = torch.as_tensor(xA0[NA:], device="cuda", dtype=self.solver.torch_dtype)
            pB_t = torch.as_tensor(xB0[:NB], device="cuda", dtype=self.solver.torch_dtype)
            qB_t = torch.as_tensor(xB0[NB:], device="cuda", dtype=self.solver.torch_dtype)
            rA_t = (self.solver.system[self.solver.N + iA][:, iB] @ pB_t) + (
                self.solver.system[self.solver.N + iA][:, self.solver.N + iB] @ qB_t
            )
            rB_t = (self.solver.system[self.solver.N + iB][:, iA] @ pA_t) + (
                self.solver.system[self.solver.N + iB][:, self.solver.N + iA] @ qA_t
            )
            torch.cuda.synchronize()
            r_ext[idx_A] = rA_t.cpu().numpy()
            r_ext[idx_B] = rB_t.cpu().numpy()
        else:
            nd = self.solver.np_dtype
            pA_c, qA_c = xA0[:NA].astype(nd, copy=False), xA0[NA:].astype(nd, copy=False)
            pB_c, qB_c = xB0[:NB].astype(nd, copy=False), xB0[NB:].astype(nd, copy=False)
            r_ext[idx_A] = (self.solver.system[np.ix_(self.solver.N + idx_A, idx_B)] @ pB_c) + (
                self.solver.system[np.ix_(self.solver.N + idx_A, self.solver.N + idx_B)] @ qB_c
            )
            r_ext[idx_B] = (self.solver.system[np.ix_(self.solver.N + idx_B, idx_A)] @ pA_c) + (
                self.solver.system[np.ix_(self.solver.N + idx_B, self.solver.N + idx_A)] @ qA_c
            )

        rhs_d = np.concatenate((np.zeros(self.solver.N, dtype=np.float64), -r_ext))
        sol_d = self.solver.solve_linear_batch_lu(rhs_d)[:, 0].astype(np.float64)
        d_reac = self.solver.reaction_at_points_exact(pos, sol_d[: self.solver.N], sol_d[self.solver.N :], clab)
        return 0.5 * float(np.dot(q, d_reac))


# =============================================================================
# MODE 4: Fixed 3D geometry & fixed charge positions; sweep ONLY charge magnitudes
# =============================================================================
class BEMFixedPositionsMagnitudeSweep:
    """Mode 4: Precompute the exact M x M effective reaction energy matrix K_reac
    (and optional K_bind for two clusters) ONCE.

    After precomputation, evaluating E_reac(q) = 0.5 * q^T K_reac q (or a batch of B
    charge states) costs ONLY O(M^2) — completely independent of N_tri and quadrature!
    """

    def __init__(
        self,
        triangles: np.ndarray,
        charge_positions_A: np.ndarray,
        component_labels: Iterable[int] | np.ndarray | None = None,
        charge_component_labels: np.ndarray | None = None,
        *,
        cluster_A_components: Iterable[int] | None = None,
        epsilon_in: float = 4.0,
        epsilon_out: float = 78.54,
        kappa_A_inverse: float = 0.125,
        coulomb_prefactor_kJ_mol_A_e2: float = 1389.35457644382,
        device: str = "auto",
        dtype: str = "float64",
        near_factor: float = 3.0,
        near_gap_factor: float = 0.5,
        med_factor: float = 20.0,
        med_order: int = 2,
        near_outer_order: int = 5,
        use_adjacency_guard: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        pos = np.asarray(charge_positions_A, dtype=np.float64)
        self.M = int(pos.shape[0])
        clab = np.zeros(self.M, dtype=np.int64) if charge_component_labels is None else np.asarray(charge_component_labels, dtype=np.int64)

        solver = DirectBEMSolver(
            triangles,
            component_labels,
            epsilon_in=epsilon_in,
            epsilon_out=epsilon_out,
            kappa_A_inverse=kappa_A_inverse,
            coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
            device=device,
            dtype=dtype,
            solver="lu",
            near_factor=near_factor,
            near_gap_factor=near_gap_factor,
            med_factor=med_factor,
            med_order=med_order,
            near_outer_order=near_outer_order,
            use_adjacency_guard=use_adjacency_guard,
        )
        self.device = solver.device
        self.dtype_name = solver.dtype_name

        # Build exact (2N, M) RHS basis and (M, 2N) reaction operator, solve X = A^{-1} B_src in one batched LU solve
        B_top = solver.source_rhs_basis_exact(pos, clab)
        B_full = np.vstack((B_top, np.zeros((solver.N, self.M), dtype=np.float64)))
        X_full = solver.solve_linear_batch_lu(B_full).astype(np.float64)
        R_full = solver.reaction_operator_exact(pos, clab)
        K_raw = R_full @ X_full
        self.K_reac = 0.5 * (K_raw + K_raw.T)

        self.K_bind: np.ndarray | None = None
        if cluster_A_components is not None:
            comp_A = {int(c) for c in cluster_A_components}
            tri_arr = np.asarray(triangles, dtype=np.float64)
            mask_A = np.isin(solver.labels, list(comp_A))
            mask_B = ~mask_A
            qA_idx = np.nonzero(np.isin(clab, list(comp_A)))[0]
            qB_idx = np.nonzero(~np.isin(clab, list(comp_A)))[0]
            K_iso = np.zeros((self.M, self.M), dtype=np.float64)
            for t_mask, q_idx in ((mask_A, qA_idx), (mask_B, qB_idx)):
                if q_idx.size == 0:
                    continue
                sub = DirectBEMSolver(
                    tri_arr[t_mask],
                    solver.labels[t_mask],
                    epsilon_in=epsilon_in,
                    epsilon_out=epsilon_out,
                    kappa_A_inverse=kappa_A_inverse,
                    coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                    device=solver.device,
                    dtype=dtype,
                    solver="lu",
                    near_factor=near_factor,
                    near_gap_factor=near_gap_factor,
                    med_factor=med_factor,
                    med_order=med_order,
                    near_outer_order=near_outer_order,
                    use_adjacency_guard=use_adjacency_guard,
                )
                B_sub = np.vstack((sub.source_rhs_basis_exact(pos[q_idx], clab[q_idx]), np.zeros((sub.N, q_idx.size))))
                X_sub = sub.solve_linear_batch_lu(B_sub).astype(np.float64)
                R_sub = sub.reaction_operator_exact(pos[q_idx], clab[q_idx])
                K_s = R_sub @ X_sub
                K_iso[np.ix_(q_idx, q_idx)] = 0.5 * (K_s + K_s.T)
            self.K_bind = self.K_reac - K_iso

        # Optional GPU copy for ultra-fast batched charge sweeps
        self._K_reac_gpu = None
        self._K_bind_gpu = None
        if self.device == "cuda" and torch is not None and solver.torch_dtype is not None:
            self._K_reac_gpu = torch.as_tensor(self.K_reac, device="cuda", dtype=solver.torch_dtype)
            if self.K_bind is not None:
                self._K_bind_gpu = torch.as_tensor(self.K_bind, device="cuda", dtype=solver.torch_dtype)
            torch.cuda.synchronize()

        self.precompute_time_s = time.perf_counter() - t0

    def evaluate_reaction_energy(self, charge_values_e: np.ndarray) -> float | np.ndarray:
        """Evaluate E_reac(q) = 0.5 * q^T K_reac q for a single vector (M,) or batch (B, M)."""
        q = np.asarray(charge_values_e, dtype=np.float64)
        if q.ndim == 1:
            return 0.5 * float(q @ (self.K_reac @ q))
        if self._K_reac_gpu is not None and torch is not None and q.shape[0] >= 64:
            q_t = torch.as_tensor(q, device="cuda", dtype=self._K_reac_gpu.dtype)
            e_t = 0.5 * torch.sum((q_t @ self._K_reac_gpu) * q_t, dim=1)
            torch.cuda.synchronize()
            return e_t.cpu().numpy().astype(np.float64)
        return 0.5 * np.einsum("bi,ij,bj->b", q, self.K_reac, q)

    def evaluate_binding_energy(self, charge_values_e: np.ndarray) -> float | np.ndarray:
        """Evaluate Delta E_reac(q) = 0.5 * q^T K_bind q for a single vector (M,) or batch (B, M)."""
        if self.K_bind is None:
            raise ValueError("Pass cluster_A_components at initialization to enable K_bind")
        q = np.asarray(charge_values_e, dtype=np.float64)
        if q.ndim == 1:
            return 0.5 * float(q @ (self.K_bind @ q))
        if self._K_bind_gpu is not None and torch is not None and q.shape[0] >= 64:
            q_t = torch.as_tensor(q, device="cuda", dtype=self._K_bind_gpu.dtype)
            e_t = 0.5 * torch.sum((q_t @ self._K_bind_gpu) * q_t, dim=1)
            torch.cuda.synchronize()
            return e_t.cpu().numpy().astype(np.float64)
        return 0.5 * np.einsum("bi,ij,bj->b", q, self.K_bind, q)
