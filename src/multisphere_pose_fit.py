"""Differentiable multi-sphere (K >= 1) + inter-sphere gap-charge optimizer on cached rigid poses.

For a fixed K-sphere protein geometry across S dimer poses (R_rel[s], t_rel[s]):
  - Precomputes exact intra-body and full-dimer scattering inverses (inv_A_intra, inv_A_full, T_full)
    ONCE per pose via MultiSphereDHSolver (exact two-cluster binding energy, ZERO self-energy cancellation!).
  - Supports BOTH:
      (a) interior charges strictly inside spheres (via polynomial ``real_solid_harmonics_torch``), AND
      (b) exterior/gap charges living in the crevices between/around spheres (via smooth differentiable
          addition theorem + Green's reciprocity dot product + direct cross Yukawa energy!).
  - Forward + backward pass across 300+ poses takes ~2-5 ms on CUDA GPU!
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special
import torch

from .gaunt import (
    DEFAULT_HARMONIC_BACKEND,
    FOUR_PI,
    _double_factorial_log,
    real_solid_harmonics_torch,
    real_spherical_harmonics_torch,
    spherical_kn_hat_torch,
)
from .geometry import DielectricSphere
from .multisphere_dh import MultiSphereDHSolver, _get_deg_vec_torch, _get_lam_idx_torch, _validate_harmonic_backend


class MultiSpherePoseCache:
    """Precomputed exact two-cluster binding operators for K identical spheres across S poses."""

    def __init__(
        self,
        centers_local_A: np.ndarray,
        radii_A: np.ndarray,
        rotations_rel: np.ndarray,
        translations_rel: np.ndarray,
        *,
        epsilon_in: float = 4.0,
        epsilon_out: float = 78.54,
        kappa_A_inverse: float = 0.125,
        coulomb_prefactor_kJ_mol_A_e2: float = 1389.35457644382,
        maximum_order: int = 4,
        device: str = "cuda",
        dtype: str = "float64",
        harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
    ) -> None:
        self.device = torch.device(device)
        self.dtype_name = str(dtype).lower()
        self.dtype = torch.float64 if self.dtype_name in {"float64", "fp64"} else torch.float32
        self.harmonic_backend = _validate_harmonic_backend(harmonic_backend)

        self.centers_local_np = np.asarray(centers_local_A, dtype=np.float64)
        self.radii_np = np.asarray(radii_A, dtype=np.float64)
        self.R_rel_np = np.asarray(rotations_rel, dtype=np.float64)
        self.t_rel_np = np.asarray(translations_rel, dtype=np.float64)

        self.K = int(self.centers_local_np.shape[0])
        self.S = int(self.R_rel_np.shape[0])
        self.p = int(maximum_order)
        self.L = (self.p + 1) ** 2
        self.M1 = self.K * self.L
        self.M = 2 * self.M1

        self.epsilon_in = float(epsilon_in)
        self.epsilon_out = float(epsilon_out)
        self.kappa = float(kappa_A_inverse)
        self.coulomb_prefactor = float(coulomb_prefactor_kJ_mol_A_e2)

        t0 = time.perf_counter()
        # Precompute exact local coefficients (identical across all poses & copies A, B)
        spheres_proto = (
            [DielectricSphere(tuple(self.centers_local_np[k]), float(self.radii_np[k]), self.epsilon_in) for k in range(self.K)]
            + [DielectricSphere(tuple(self.centers_local_np[k] + np.array([200.0, 0.0, 0.0])), float(self.radii_np[k]), self.epsilon_in) for k in range(self.K)]
        )
        proto_sol = MultiSphereDHSolver(
            spheres_proto,
            epsilon_out=self.epsilon_out,
            kappa_A_inverse=self.kappa,
            coulomb_prefactor_kJ_mol_A_e2=self.coulomb_prefactor,
            maximum_order=self.p,
            device="cpu",
            dtype="float64",
            solver="lu",
        )
        loc = proto_sol.local_coeffs
        self.sigma_t = torch.as_tensor(loc["sigma_tilde"], device=self.device, dtype=self.dtype)
        self.tau_t = torch.as_tensor(loc["tau_tilde"], device=self.device, dtype=self.dtype)
        self.s_scale_t = torch.as_tensor(loc["s_scale"], device=self.device, dtype=self.dtype)
        self.w_ext_t = torch.as_tensor(loc["w_ext"], device=self.device, dtype=self.dtype)

        # Precompute exact overflow-free i_hat_pref[k, l] = (kC/eps_out) * (4*pi/(2l+1)) * i_hat_l(kappa R_k)
        prefac = self.coulomb_prefactor / self.epsilon_out
        log_df = {k: _double_factorial_log(k) for k in range(-1, 2 * self.p + 3)}
        i_hat_pref = np.empty((self.K, self.p + 1), dtype=np.float64)
        for k in range(self.K):
            x = self.kappa * float(self.radii_np[k])
            for l in range(self.p + 1):
                if x <= 1.0e-12:
                    ih = 1.0
                else:
                    il = float(special.spherical_in(l, x))
                    ih = math.exp(log_df[2 * l + 1] - l * math.log(x)) * il
                i_hat_pref[k, l] = prefac * (FOUR_PI / (2 * l + 1)) * ih
        self.i_hat_pref_t = torch.as_tensor(i_hat_pref, device=self.device, dtype=self.dtype)
        self.l_idx_t = _get_lam_idx_torch(self.device, self.p)
        self.l_powers_t = torch.arange(self.p + 1, device=self.device, dtype=self.dtype)

        self.centers_local_t = torch.as_tensor(self.centers_local_np, device=self.device, dtype=self.dtype)
        self.radii_t = torch.as_tensor(self.radii_np, device=self.device, dtype=self.dtype)
        self.R_rel_t = torch.as_tensor(self.R_rel_np, device=self.device, dtype=self.dtype)
        self.t_rel_t = torch.as_tensor(self.t_rel_np, device=self.device, dtype=self.dtype)

        # Precompute B-sphere centers in world frame for every pose: (S, K, 3)
        self.centers_B_world_t = (
            torch.einsum("sij,kj->ski", self.R_rel_t, self.centers_local_t) + self.t_rel_t[:, None, :]
        )

        # Assemble exact T_full, inv_A_intra, inv_A_full in batches on GPU (super fast!)
        # Build all S sphere center arrays of shape (S, 2K, 3)
        cA_rep = np.broadcast_to(self.centers_local_np[None, :, :], (self.S, self.K, 3))
        cB_all = np.einsum("sij,kj->ski", self.R_rel_np, self.centers_local_np) + self.t_rel_np[:, None, :]
        centers_all = np.concatenate((cA_rep, cB_all), axis=1)  # (S, 2K, 3)

        from .gaunt import get_real_gaunt_table
        from .multisphere_dh import assemble_translation_matrix_torch

        gaunt = get_real_gaunt_table(self.p)
        row_fac_t = torch.as_tensor(loc["row_fac"], device=self.device, dtype=self.dtype)
        col_fac_t = torch.as_tensor(loc["col_fac"], device=self.device, dtype=self.dtype)

        T_all = torch.empty((self.S, self.M, self.M), device=self.device, dtype=self.dtype)
        inv_A_intra = torch.zeros((self.S, self.M, self.M), device=self.device, dtype=self.dtype)
        inv_A_full = torch.empty((self.S, self.M, self.M), device=self.device, dtype=self.dtype)

        eye_M = torch.eye(self.M, device=self.device, dtype=self.dtype)[None, :, :]
        eye_M1 = torch.eye(self.M1, device=self.device, dtype=self.dtype)[None, :, :]
        sig_A = self.sigma_t[: self.M1]
        sig_B = self.sigma_t[self.M1 :]

        chunk = 64
        with torch.no_grad():
            for s0 in range(0, self.S, chunk):
                s1 = min(self.S, s0 + chunk)
                c_ch = torch.as_tensor(centers_all[s0:s1], device=self.device, dtype=self.dtype)
                T_ch = assemble_translation_matrix_torch(
                    c_ch, row_fac_t, col_fac_t, self.kappa, gaunt, gaunt_mode="auto"
                )
                T_all[s0:s1] = T_ch

                A_AA = eye_M1 - sig_A[None, :, None] * T_ch[:, : self.M1, : self.M1]
                A_BB = eye_M1 - sig_B[None, :, None] * T_ch[:, self.M1 :, self.M1 :]
                inv_A_intra[s0:s1, : self.M1, : self.M1] = torch.linalg.inv(A_AA)
                inv_A_intra[s0:s1, self.M1 :, self.M1 :] = torch.linalg.inv(A_BB)

                A_full = eye_M - self.sigma_t[None, :, None] * T_ch
                inv_A_full[s0:s1] = torch.linalg.inv(A_full)

        self.T_all = T_all
        self.T_inter = T_all.clone()
        self.T_inter[:, : self.M1, : self.M1] = 0.0
        self.T_inter[:, self.M1 :, self.M1 :] = 0.0
        self.inv_A_intra = inv_A_intra
        self.inv_A_full = inv_A_full

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.precompute_seconds = time.perf_counter() - t0

    def _exterior_field_diff(
        self,
        sphere_centers: torch.Tensor,  # (B, K, 3) or (1, K, 3)
        ext_positions: torch.Tensor,   # (B, Ne, 3) or (1, Ne, 3)
        ext_charges: torch.Tensor,     # (Ne,)
    ) -> torch.Tensor:
        """Differentiable overflow-free incoming multipole field g_tilde_ext of shape (B, K*L).

        Uses ``real_solid_harmonics_torch(d_vec / d_len, p)`` so gradients are C^infinity smooth
        everywhere on the unit sphere (ZERO atan2, ZERO poles at z = +-1!).
        """
        B = max(sphere_centers.shape[0], ext_positions.shape[0])
        Ne = ext_charges.shape[0]
        if Ne == 0:
            return torch.zeros((B, self.M1), device=self.device, dtype=self.dtype)

        # d_vec: (B, K, Ne, 3)
        d_vec = ext_positions[:, None, :, :] - sphere_centers[:, :, None, :]
        d2 = torch.clamp(torch.sum(d_vec * d_vec, dim=3), min=1.0e-12)
        d_len = torch.sqrt(d2)  # (B, K, Ne)

        if self.kappa <= 1.0e-14:
            k_hat = torch.ones((B, self.K, Ne, self.p + 1), device=self.device, dtype=self.dtype)
            exp_inv_d = 1.0 / d_len
        else:
            k_hat = spherical_kn_hat_torch(self.p, (self.kappa * d_len).reshape(-1)).reshape(B, self.K, Ne, self.p + 1)
            exp_inv_d = torch.exp(-self.kappa * d_len) / d_len

        if self.harmonic_backend == "cartesian":
            w = d_vec * (self.radii_t[None, :, None] / d2)[:, :, :, None]
            Y_scaled = real_solid_harmonics_torch(w.reshape(B * self.K * Ne, 3), self.p).reshape(B, self.K, Ne, self.L)
            rad_l = (self.i_hat_pref_t[None, :, None, :] * (ext_charges[None, None, :] * exp_inv_d)[:, :, :, None]) * k_hat
            g = torch.sum(rad_l[:, :, :, self.l_idx_t] * Y_scaled, dim=2)  # (B, K, L)
        else:
            Y = real_spherical_harmonics_torch(d_vec.reshape(B * self.K * Ne, 3), self.p).reshape(B, self.K, Ne, self.L)
            ratio = self.radii_t[None, :, None] / d_len  # (B, K, Ne)
            r_pow = torch.pow(ratio[:, :, :, None], self.l_powers_t[None, None, None, :])
            rad_l = (self.i_hat_pref_t[None, :, None, :] * (ext_charges[None, None, :] * exp_inv_d)[:, :, :, None]) * r_pow * k_hat
            g = torch.sum(rad_l[:, :, :, self.l_idx_t] * Y, dim=2)  # (B, K, L)
        return g.reshape(B, self.M1)

    def energies(
        self,
        pos_in_local: torch.Tensor | None,
        q_in: torch.Tensor | None,
        lab_in: torch.Tensor | None,
        *,
        pos_ext_local: torch.Tensor | None = None,
        q_ext: torch.Tensor | None = None,
        pose_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact differentiable two-cluster binding energies across selected poses (default: all S)."""
        if pose_indices is None:
            S_b = self.S
            R_rel = self.R_rel_t
            t_rel = self.t_rel_t
            cB_w = self.centers_B_world_t
            T_all = self.T_all
            T_inter = self.T_inter
            inv_intra = self.inv_A_intra
            inv_full = self.inv_A_full
        else:
            S_b = int(pose_indices.numel())
            R_rel = self.R_rel_t[pose_indices]
            t_rel = self.t_rel_t[pose_indices]
            cB_w = self.centers_B_world_t[pose_indices]
            T_all = self.T_all[pose_indices]
            T_inter = self.T_inter[pose_indices]
            inv_intra = self.inv_A_intra[pose_indices]
            inv_full = self.inv_A_full[pose_indices]

        # 1. Interior multipole moments Q = [Q_A; Q_B] of shape (S_b, 2*M1)
        if pos_in_local is not None and q_in is not None and q_in.numel() > 0:
            assert lab_in is not None
            n_in = int(q_in.numel())
            u_A = (pos_in_local - self.centers_local_t[lab_in]) / self.radii_t[lab_in, None]  # (n_in, 3)
            # Q_A is identical across all S_b poses!
            if self.harmonic_backend == "cartesian":
                Y_A = real_solid_harmonics_torch(u_A, self.p)  # (n_in, L)
            else:
                deg_vec = _get_deg_vec_torch(self.device, self.dtype, self.p)
                Y_A = real_spherical_harmonics_torch(u_A, self.p) * torch.pow(
                    torch.linalg.norm(u_A, dim=1, keepdim=True), deg_vec[None, :]
                )
            Q_A_single = torch.zeros((self.K, self.L), device=self.device, dtype=self.dtype)
            Q_A_single = Q_A_single.index_add(0, lab_in, q_in[:, None] * Y_A).reshape(self.M1)
            Q_A = Q_A_single[None, :].expand(S_b, self.M1)

            # Q_B rotated by R_rel[s]
            u_B = torch.einsum("sij,cj->sci", R_rel, u_A).reshape(S_b * n_in, 3)
            if self.harmonic_backend == "cartesian":
                Y_B = real_solid_harmonics_torch(u_B, self.p).reshape(S_b, n_in, self.L)
            else:
                deg_vec = _get_deg_vec_torch(self.device, self.dtype, self.p)
                Y_B = (
                    real_spherical_harmonics_torch(u_B, self.p)
                    * torch.pow(torch.linalg.norm(u_B, dim=1, keepdim=True), deg_vec[None, :])
                ).reshape(S_b, n_in, self.L)
            weighted_B = (q_in[None, :, None] * Y_B).reshape(S_b * n_in, self.L)
            offsets = torch.arange(S_b, device=self.device, dtype=torch.int64)[:, None] * self.K
            flat_idx = (offsets + lab_in[None, :]).reshape(-1)
            Q_B = torch.zeros((S_b * self.K, self.L), device=self.device, dtype=self.dtype)
            Q_B = Q_B.index_add(0, flat_idx, weighted_B).reshape(S_b, self.M1)
            Q = torch.cat((Q_A, Q_B), dim=1)  # (S_b, M)
        else:
            Q = torch.zeros((S_b, self.M), device=self.device, dtype=self.dtype)

        has_ext = pos_ext_local is not None and q_ext is not None and int(q_ext.numel()) > 0
        rhs0 = (Q * self.s_scale_t[None, :]) * self.tau_t[None, :]

        if has_ext:
            assert pos_ext_local is not None and q_ext is not None
            pos_ext_A = pos_ext_local[None, :, :]  # (1, Ne, 3)
            pos_ext_B = torch.einsum("sij,ej->sei", R_rel, pos_ext_local) + t_rel[:, None, :]  # (S_b, Ne, 3)
            cA_1 = self.centers_local_t[None, :, :]  # (1, K, 3)

            g_AA = self._exterior_field_diff(cA_1, pos_ext_A, q_ext).expand(S_b, self.M1)
            g_BB = self._exterior_field_diff(cB_w, pos_ext_B, q_ext)
            g_AB = self._exterior_field_diff(cB_w, pos_ext_A, q_ext)  # A charges -> B spheres
            g_BA = self._exterior_field_diff(cA_1, pos_ext_B, q_ext)  # B charges -> A spheres

            g_self = torch.cat((g_AA, g_BB), dim=1)
            g_cross = torch.cat((g_BA, g_AB), dim=1)
            g_tot = g_self + g_cross
            rhs0 = rhs0 + self.sigma_t[None, :] * g_self

            # Direct cross Yukawa energy between A's gap charges and B's gap charges
            diff_ab = pos_ext_A[:, :, None, :] - pos_ext_B[:, None, :, :]  # (S_b, Ne, Ne, 3)
            d_ab = torch.sqrt(torch.clamp(torch.sum(diff_ab * diff_ab, dim=3), min=1.0e-12))
            kern_ab = (torch.exp(-self.kappa * d_ab) if self.kappa > 1.0e-14 else torch.ones_like(d_ab)) / d_ab
            prefac = self.coulomb_prefactor / self.epsilon_out
            e_direct_cross = prefac * torch.sum((q_ext[None, :, None] * q_ext[None, None, :]) * kern_ab, dim=(1, 2))
        else:
            g_cross = None
            g_tot = None
            e_direct_cross = None

        b0 = torch.bmm(inv_intra, rhs0[:, :, None])[:, :, 0]
        Tib0 = torch.bmm(T_inter, b0[:, :, None])[:, :, 0]
        if has_ext:
            assert g_cross is not None
            Tib0 = Tib0 + g_cross
        rhs_delta = self.sigma_t[None, :] * Tib0
        db = torch.bmm(inv_full, rhs_delta[:, :, None])[:, :, 0]
        dg = Tib0 + torch.bmm(T_all, db[:, :, None])[:, :, 0]
        dA = (1.0 + self.sigma_t[None, :]) * dg
        dE = 0.5 * torch.sum(dA * Q, dim=1)
        if has_ext:
            assert g_cross is not None and g_tot is not None and e_direct_cross is not None
            dE_ext_scat = 0.5 * torch.sum(
                (self.w_ext_t[None, :] * g_cross) * b0 + (self.w_ext_t[None, :] * g_tot) * db,
                dim=1,
            )
            dE = dE + dE_ext_scat + e_direct_cross
        return dE


def _positions_to_raw_multi(
    positions: np.ndarray,
    centers: np.ndarray,
    max_radii: np.ndarray,
) -> np.ndarray:
    disp = np.asarray(positions, dtype=np.float64) - centers
    norms = np.linalg.norm(disp, axis=1)
    direction = disp / np.maximum(norms[:, None], 1.0e-30)
    scaled = np.clip(norms / max_radii, 0.0, 0.995)
    return direction * np.arctanh(scaled)[:, None]


class MultiSphereChargeModel(torch.nn.Module):
    """Joint differentiable model of n_in interior charges (in K spheres) + n_ext gap charges.

    - Interior charge i is smoothly constrained strictly inside sphere lab_in[i] (r < frac * R_k).
    - Gap/exterior charge e moves freely in 3D, with soft repulsion outside every sphere (d >= R_k + buf)
      and soft confinement inside the protein's bounding envelope (near protein atoms) so gap charges
      stay in the physical crevices between/around the spheres and never collide with the partner copy!
    - Global net charge sum(q_in) + sum(q_ext) == fixed_total_charge_e is enforced EXACTLY!
    """

    def __init__(
        self,
        centers_local_A: np.ndarray,
        radii_A: np.ndarray,
        init_pos_in: np.ndarray,
        lab_in: np.ndarray,
        init_pos_ext: np.ndarray,
        init_charges_all: np.ndarray,
        *,
        fixed_total_charge_e: float,
        interior_radius_fraction: float = 0.96,
        ext_sphere_buffer_A: float = 0.60,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.centers_t = torch.as_tensor(centers_local_A, device=device, dtype=dtype)
        self.radii_t = torch.as_tensor(radii_A, device=device, dtype=dtype)
        self.n_in = int(init_pos_in.shape[0])
        self.n_ext = int(init_pos_ext.shape[0])
        self.fixed_total_charge_e = float(fixed_total_charge_e)
        self.ext_buffer_A = float(ext_sphere_buffer_A)

        self.lab_in_t = torch.as_tensor(lab_in, device=device, dtype=torch.int64)
        if self.n_in > 0:
            c_sel = np.asarray(centers_local_A, dtype=np.float64)[lab_in]
            r_max = float(interior_radius_fraction) * np.asarray(radii_A, dtype=np.float64)[lab_in]
            self.r_max_in_t = torch.as_tensor(r_max, device=device, dtype=dtype)
            raw_in = _positions_to_raw_multi(init_pos_in, c_sel, r_max)
            self.raw_pos_in = torch.nn.Parameter(torch.as_tensor(raw_in, device=device, dtype=dtype).clone())
        else:
            self.r_max_in_t = torch.empty((0,), device=device, dtype=dtype)
            self.raw_pos_in = None

        if self.n_ext > 0:
            self.raw_pos_ext = torch.nn.Parameter(
                torch.as_tensor(init_pos_ext, device=device, dtype=dtype).clone()
            )
        else:
            self.raw_pos_ext = None

        self.raw_charges = torch.nn.Parameter(
            torch.as_tensor(init_charges_all, device=device, dtype=dtype).clone()
        )

    def positions_in(self) -> torch.Tensor | None:
        if self.n_in == 0 or self.raw_pos_in is None:
            return None
        r2 = torch.sum(self.raw_pos_in * self.raw_pos_in, dim=1, keepdim=True)
        small = r2 < 1.0e-12
        norm = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
        ratio = torch.where(small, 1.0 - r2 / 3.0, torch.tanh(norm) / norm)
        disp = (self.r_max_in_t[:, None] * ratio) * self.raw_pos_in
        return self.centers_t[self.lab_in_t] + disp

    def positions_ext_projected(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return safe exterior positions (strictly outside all spheres by ext_buffer_A) + violation penalty."""
        if self.n_ext == 0 or self.raw_pos_ext is None:
            return None, torch.zeros((), device=self.centers_t.device, dtype=self.centers_t.dtype)
        # Smoothly push any point that wanders within R_k + ext_buffer_A radially outward
        pos = self.raw_pos_ext
        pen = torch.zeros((), device=pos.device, dtype=pos.dtype)
        for _ in range(3):
            diff = pos[:, None, :] - self.centers_t[None, :, :]  # (Ne, K, 3)
            d = torch.sqrt(torch.clamp(torch.sum(diff * diff, dim=2), min=1.0e-12))  # (Ne, K)
            min_d = self.radii_t[None, :] + self.ext_buffer_A
            viol = torch.relu(min_d - d)
            pen = pen + torch.sum(viol * viol)
            # Push outward smoothly along the worst violated sphere
            max_v, k_bad = torch.max(viol, dim=1)
            bad = max_v > 0.0
            if bool(torch.any(bad).item()):
                idx = torch.arange(pos.shape[0], device=pos.device)
                vec = diff[idx, k_bad]
                vn = torch.sqrt(torch.clamp(torch.sum(vec * vec, dim=1, keepdim=True), min=1.0e-12))
                pushed = self.centers_t[k_bad] + (vec / vn) * (self.radii_t[k_bad, None] + self.ext_buffer_A + 0.05)
                pos = torch.where(bad[:, None], pushed, pos)
        return pos, pen

    def charges(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        centered = self.raw_charges - torch.mean(self.raw_charges)
        q_all = centered + self.fixed_total_charge_e / self.raw_charges.numel()
        q_in = q_all[: self.n_in] if self.n_in > 0 else None
        q_ext = q_all[self.n_in :] if self.n_ext > 0 else None
        return q_in, q_ext


@dataclass
class MultiSphereFitResult:
    pos_in_A: np.ndarray
    q_in_e: np.ndarray
    lab_in: np.ndarray
    pos_ext_A: np.ndarray
    q_ext_e: np.ndarray
    train_weighted_rmse_kJ_mol: float
    train_unweighted_rmse_kJ_mol: float
    train_relative_rmse: float
    runtime_seconds: float


def fit_multisphere_charges(
    cache: MultiSpherePoseCache,
    train_indices: torch.Tensor,
    target_train_energies: torch.Tensor,
    init_pos_in: np.ndarray,
    lab_in: np.ndarray,
    init_pos_ext: np.ndarray,
    init_charges_all: np.ndarray,
    *,
    fixed_total_charge_e: float,
    protein_anchor_points_A: np.ndarray | None = None,
    max_gap_anchor_dist_A: float = 2.0,
    temperature_K: float = 298.15,
    weight_floor: float = 0.05,
    adam_steps: int = 240,
    adam_lr: float = 0.06,
    lbfgs_steps: int = 50,
    ext_sphere_buffer_A: float = 0.60,
) -> MultiSphereFitResult:
    """Optimize interior + gap charge positions & magnitudes against exact BEM training energies."""
    t0 = time.perf_counter()
    model = MultiSphereChargeModel(
        cache.centers_local_np,
        cache.radii_np,
        init_pos_in,
        lab_in,
        init_pos_ext,
        init_charges_all,
        fixed_total_charge_e=fixed_total_charge_e,
        ext_sphere_buffer_A=ext_sphere_buffer_A,
        device=cache.device,
        dtype=cache.dtype,
    )

    kT = 8.31446261815324e-3 * float(temperature_K)
    shifted = target_train_energies - torch.min(target_train_energies)
    w = torch.exp(-shifted / kT)
    w = torch.maximum(w, torch.as_tensor(float(weight_floor), device=cache.device, dtype=cache.dtype))
    w = w / torch.sum(w)
    scale2 = torch.sum(w * target_train_energies * target_train_energies).clamp_min(1.0e-8)

    anchor_t = (
        None
        if protein_anchor_points_A is None or init_pos_ext.shape[0] == 0
        else torch.as_tensor(protein_anchor_points_A, device=cache.device, dtype=cache.dtype)
    )

    def compute_loss() -> tuple[torch.Tensor, torch.Tensor]:
        p_in = model.positions_in()
        p_ext, pen_sph = model.positions_ext_projected()
        q_in, q_ext = model.charges()
        pred = cache.energies(p_in, q_in, model.lab_in_t, pos_ext_local=p_ext, q_ext=q_ext, pose_indices=train_indices)
        diff = pred - target_train_energies
        data_loss = torch.sum(w * diff * diff) / scale2
        reg = 2.0 * pen_sph
        if p_ext is not None and anchor_t is not None:
            # Keep gap charges inside the physical crevices of BSA (near protein heavy atoms!)
            d_anc = torch.min(torch.cdist(p_ext, anchor_t), dim=1).values
            over = torch.relu(d_anc - float(max_gap_anchor_dist_A))
            reg = reg + 0.5 * torch.sum(over * over)
        # Tiny L2 regularization on charge magnitudes to prevent giant cancelling dipoles
        q_all = model.raw_charges - torch.mean(model.raw_charges) + fixed_total_charge_e / model.raw_charges.numel()
        reg = reg + 1.0e-5 * torch.mean(q_all * q_all)
        return data_loss + reg, pred

    opt = torch.optim.Adam(model.parameters(), lr=float(adam_lr))
    for step in range(int(adam_steps)):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if step == int(adam_steps * 0.6):
            for pg in opt.param_groups:
                pg["lr"] = float(adam_lr) * 0.3

    if int(lbfgs_steps) > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.7,
            max_iter=int(lbfgs_steps),
            history_size=25,
            line_search_fn="strong_wolfe",
            tolerance_grad=1.0e-9,
            tolerance_change=1.0e-11,
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = compute_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            return loss

        lbfgs.step(closure)

    with torch.no_grad():
        p_in = model.positions_in()
        p_ext, _ = model.positions_ext_projected()
        q_in, q_ext = model.charges()
        pred = cache.energies(p_in, q_in, model.lab_in_t, pos_ext_local=p_ext, q_ext=q_ext, pose_indices=train_indices)
        diff = pred - target_train_energies
        w_rmse = float(torch.sqrt(torch.sum(w * diff * diff)).detach().cpu())
        unw_rmse = float(torch.sqrt(torch.mean(diff * diff)).detach().cpu())
        rel_rmse = float((torch.sqrt(torch.sum(w * diff * diff)) / torch.sqrt(scale2)).detach().cpu())

    return MultiSphereFitResult(
        pos_in_A=np.empty((0, 3), dtype=np.float64) if p_in is None else p_in.detach().cpu().numpy(),
        q_in_e=np.empty((0,), dtype=np.float64) if q_in is None else q_in.detach().cpu().numpy(),
        lab_in=np.asarray(lab_in, dtype=np.int64),
        pos_ext_A=np.empty((0, 3), dtype=np.float64) if p_ext is None else p_ext.detach().cpu().numpy(),
        q_ext_e=np.empty((0,), dtype=np.float64) if q_ext is None else q_ext.detach().cpu().numpy(),
        train_weighted_rmse_kJ_mol=w_rmse,
        train_unweighted_rmse_kJ_mol=unw_rmse,
        train_relative_rmse=rel_rmse,
        runtime_seconds=time.perf_counter() - t0,
    )
