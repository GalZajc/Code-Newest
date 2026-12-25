from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import linalg, sparse, special
from scipy.sparse.linalg import LinearOperator, gmres

try:
    import torch
except ImportError:
    torch = None

from .gaunt import (
    DEFAULT_HARMONIC_BACKEND,
    FOUR_PI,
    RealGauntTable,
    _double_factorial_log,
    get_real_gaunt_table,
    real_solid_harmonics_np,
    real_solid_harmonics_torch,
    real_spherical_harmonics_cartesian_np,
    real_spherical_harmonics_cartesian_torch,
    real_spherical_harmonics_np,
    real_spherical_harmonics_torch,
    spherical_kn_hat_torch,
)


def _validate_harmonic_backend(harmonic_backend: str) -> str:
    mode = str(harmonic_backend).lower()
    if mode not in {"cartesian", "spherical"}:
        raise ValueError("harmonic_backend must be 'cartesian' or 'spherical'")
    return mode
from .geometry import DielectricSphere, validate_disjoint_spheres


@dataclass
class SpectralResult:
    b_tilde: np.ndarray
    g_tilde: np.ndarray
    A_tilde: np.ndarray
    reaction_energy_kJ_mol: np.ndarray | float
    interaction_energy_kJ_mol: np.ndarray | float
    isolated_energy_kJ_mol: np.ndarray | float
    iterations: int
    relative_residual: float


@dataclass
class TwoClusterBindingResult:
    binding_energy_kJ_mol: np.ndarray | float
    delta_b_tilde: np.ndarray
    delta_g_tilde: np.ndarray
    delta_A_tilde: np.ndarray
    iterations: int


@dataclass
class BatchedGeometryResult:
    reaction_energy_kJ_mol: np.ndarray
    interaction_energy_kJ_mol: np.ndarray
    isolated_energy_kJ_mol: np.ndarray
    b_tilde: np.ndarray
    g_tilde: np.ndarray
    iterations: int


def _resolve_device(requested: str, system_size: int = 0, auto_cuda_min_size: int = 256) -> str:
    name = str(requested).lower()
    if name == "auto":
        use_cuda = bool(
            torch is not None
            and torch.cuda.is_available()
            and system_size >= int(auto_cuda_min_size)
        )
        return "cuda" if use_cuda else "cpu"
    if name not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu', 'cuda', or 'auto'")
    if name == "cuda" and (torch is None or not torch.cuda.is_available()):
        raise RuntimeError("CUDA was explicitly requested but is unavailable")
    return name


def _resolve_dtype(requested: str) -> tuple[str, np.dtype, "torch.dtype | None"]:
    name = str(requested).lower()
    if name in {"float64", "fp64", "double"}:
        return "float64", np.float64, (None if torch is None else torch.float64)
    if name in {"float32", "fp32", "single"}:
        return "float32", np.float32, (None if torch is None else torch.float32)
    raise ValueError("dtype must be 'float64' or 'float32'")


def _default_gmres_rtol(dtype_name: str, requested: float | None) -> float:
    if requested is not None:
        return float(requested)
    return 2.0e-6 if dtype_name == "float32" else 1.0e-10


_LAM_IDX_CACHE: dict[tuple[str, int], "torch.Tensor"] = {}
_DEG_VEC_CACHE: dict[tuple[str, str, int], "torch.Tensor"] = {}
_OFFDIAG_PAIR_CACHE: dict[tuple[str, int], tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]] = {}


def _get_lam_idx_torch(device: "torch.device", lam_max: int) -> "torch.Tensor":
    assert torch is not None
    key = (str(device), int(lam_max))
    if key not in _LAM_IDX_CACHE:
        _LAM_IDX_CACHE[key] = torch.tensor(
            [lam for lam in range(lam_max + 1) for _ in range(2 * lam + 1)],
            device=device,
            dtype=torch.int64,
        )
    return _LAM_IDX_CACHE[key]


def _get_deg_vec_torch(device: "torch.device", dtype: "torch.dtype", p: int) -> "torch.Tensor":
    assert torch is not None
    key = (str(device), str(dtype), int(p))
    if key not in _DEG_VEC_CACHE:
        _DEG_VEC_CACHE[key] = torch.tensor(
            [l for l in range(p + 1) for _ in range(2 * l + 1)],
            device=device,
            dtype=dtype,
        )
    return _DEG_VEC_CACHE[key]


def _get_offdiag_pairs_torch(device: "torch.device", N: int) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    assert torch is not None
    key = (str(device), int(N))
    if key not in _OFFDIAG_PAIR_CACHE:
        jj_np, kk_np = np.nonzero(~np.eye(N, dtype=bool))
        lin_np = jj_np * int(N) + kk_np
        _OFFDIAG_PAIR_CACHE[key] = (
            torch.as_tensor(jj_np, dtype=torch.int64, device=device),
            torch.as_tensor(kk_np, dtype=torch.int64, device=device),
            torch.as_tensor(lin_np, dtype=torch.int64, device=device),
        )
    return _OFFDIAG_PAIR_CACHE[key]


def local_scattering_coefficients(
    radii_A: np.ndarray,
    eps_in: np.ndarray,
    eps_out: float,
    kappa: float,
    coulomb_prefactor: float,
    p: int,
) -> dict[str, np.ndarray]:
    """Compute overflow-free normalized local scattering coefficients in float64.

    Also returns factorial-normalized radial factors row_fac and col_fac for overflow-free
    Gaunt assembly in BOTH float32 and float64:
      row_fac[j, l] = i_hat_l(kappa R_j) * (kappa R_j)^l
      col_fac[k, l'] = (exp(kappa R_k) / k_hat_{l'}(kappa R_k)) * (kappa R_k)^{l'+1}
    """
    radii = np.asarray(radii_A, dtype=np.float64)
    ein = np.asarray(eps_in, dtype=np.float64)
    N = radii.shape[0]
    p = int(p)
    L = (p + 1) ** 2

    tau_tilde = np.empty((N, L), dtype=np.float64)
    sigma_tilde = np.empty((N, L), dtype=np.float64)
    s_scale = np.empty((N, L), dtype=np.float64)
    w_ext = np.empty((N, L), dtype=np.float64)
    i_l_mat = np.empty((N, L), dtype=np.float64)
    k_l_mat = np.empty((N, L), dtype=np.float64)
    row_fac = np.empty((N, L), dtype=np.float64)
    col_fac = np.empty((N, L), dtype=np.float64)

    log_df = {k: _double_factorial_log(k) for k in range(-1, 2 * p + 3)}

    for j in range(N):
        R = float(radii[j])
        x = float(kappa) * R
        e_in = float(ein[j])
        col = 0
        for l in range(p + 1):
            width = 2 * l + 1
            if float(kappa) <= 1.0e-14:
                dlog_k = -(l + 1.0) / R
                dlog_i = l / R
                il, kl = 1.0, 1.0
                rf = R ** l
                cf = R ** (l + 1)
            else:
                il = float(special.spherical_in(l, x))
                ilp = float(special.spherical_in(l, x, derivative=True))
                kl = float(special.spherical_kn(l, x))
                klp = float(special.spherical_kn(l, x, derivative=True))
                dlog_k = float(kappa) * (klp / kl)
                dlog_i = float(kappa) * (ilp / il)
                # Exact overflow-free factorial-scaled factors:
                # i_l(x) = x^l / (2l+1)!! * i_hat_l(x)  =>  row_fac = (2l+1)!! * i_l(x)
                # 1/k_l(x) = (2/pi) * x^{l+1} * exp(x) / ((2l-1)!! * k_hat_l(x))
                # => col_fac = (pi/2) * (2l-1)!! / k_l(x)
                rf = math.exp(log_df[2 * l + 1]) * il
                cf = (0.5 * math.pi) * math.exp(log_df[2 * l - 1]) / kl

            denom = e_in * (l / R) - float(eps_out) * dlog_k
            tau_t = ((2 * l + 1) * e_in / R) / denom
            sig_t = (float(eps_out) * dlog_i - e_in * (l / R)) / denom
            sc = (float(coulomb_prefactor) / e_in) * (FOUR_PI / (2 * l + 1)) / R
            if float(kappa) <= 1.0e-14:
                we = float(eps_out) * (2 * l + 1) * R / (FOUR_PI * float(coulomb_prefactor))
            else:
                we = float(eps_out) / (8.0 * float(kappa) * float(coulomb_prefactor) * il * kl)

            tau_tilde[j, col : col + width] = tau_t
            sigma_tilde[j, col : col + width] = sig_t
            s_scale[j, col : col + width] = sc
            w_ext[j, col : col + width] = we
            i_l_mat[j, col : col + width] = il
            k_l_mat[j, col : col + width] = kl
            row_fac[j, col : col + width] = rf
            col_fac[j, col : col + width] = cf
            col += width

    return {
        "tau_tilde": tau_tilde.reshape(-1),
        "sigma_tilde": sigma_tilde.reshape(-1),
        "s_scale": s_scale.reshape(-1),
        "w_ext": w_ext.reshape(-1),
        "i_l": i_l_mat,
        "k_l": k_l_mat,
        "row_fac": row_fac,
        "col_fac": col_fac,
    }


def compute_exterior_incoming_field_np(
    centers_A: np.ndarray,
    radii_A: np.ndarray,
    ext_positions_A: np.ndarray,
    ext_values_e: np.ndarray,
    *,
    eps_out: float,
    kappa: float,
    coulomb_prefactor: float,
    p: int,
    sphere_indices: np.ndarray | None = None,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> np.ndarray:
    """Exact normalized incoming multipole field g_tilde_ext on spheres from point charges in solvent.

    Uses the exact spherical-harmonic addition theorem around every sphere center (r_j = R_j < d_je):
      - ZERO extra spheres, ZERO extra matrix rows!
      - Always evaluated in float64 for overflow-free precision.
    """
    backend = _validate_harmonic_backend(harmonic_backend)
    centers = np.asarray(centers_A, dtype=np.float64)
    radii = np.asarray(radii_A, dtype=np.float64)
    pos = np.asarray(ext_positions_A, dtype=np.float64)
    q = np.asarray(ext_values_e, dtype=np.float64)
    N = centers.shape[0]
    L = (int(p) + 1) ** 2
    g_ext = np.zeros((N, L), dtype=np.float64)
    if pos.shape[0] == 0:
        return g_ext.reshape(-1)
    nz = np.abs(q) > 1.0e-15
    if not np.any(nz):
        return g_ext.reshape(-1)
    pos = pos[nz]
    q = q[nz]

    prefac = float(coulomb_prefactor) / float(eps_out)
    kap = float(kappa)
    idx_list = range(N) if sphere_indices is None else [int(i) for i in sphere_indices]
    log_df = {k: _double_factorial_log(k) for k in range(-1, 2 * int(p) + 3)} if backend == "cartesian" else {}

    for j in idx_list:
        R = float(radii[j])
        d_vec = pos - centers[j][None, :]  # r_e - c_j
        d_len = np.linalg.norm(d_vec, axis=1)
        if np.any(d_len <= R * (1.0 + 1.0e-12)):
            raise ValueError(f"Exterior charge lies inside or on sphere {j} (min d={d_len.min():.6f}, R={R:.6f})")
        if backend == "cartesian":
            # (R/d)^l * Y_lm(d_hat) = R_lm((R / d^2) * d_vec), strictly inside unit ball!
            w_vec = d_vec * (R / (d_len * d_len))[:, None]
            Y_scaled = real_solid_harmonics_np(w_vec, int(p))  # (Ne, L)
            if kap <= 1.0e-14:
                inv_d = 1.0 / d_len
                col = 0
                for l in range(int(p) + 1):
                    width = 2 * l + 1
                    rad_w = (FOUR_PI / (2 * l + 1)) * inv_d
                    g_ext[j, col : col + width] = prefac * ((q * rad_w) @ Y_scaled[:, col : col + width])
                    col += width
            else:
                kd = kap * d_len
                exp_inv_d = np.exp(-kd) / d_len
                k_hat_prev2 = np.ones_like(kd)
                k_hat_prev1 = 1.0 + kd
                kd2 = kd * kd
                col = 0
                for l in range(int(p) + 1):
                    width = 2 * l + 1
                    x_R = kap * R
                    il_R = float(special.spherical_in(l, x_R))
                    ih = 1.0 if x_R <= 1.0e-14 else il_R * math.exp(log_df[2 * l + 1] - l * math.log(x_R))
                    if l == 0:
                        kh = k_hat_prev2
                    elif l == 1:
                        kh = k_hat_prev1
                    else:
                        kh = k_hat_prev1 + (kd2 / ((2.0 * (l - 1) + 1.0) * (2.0 * (l - 1) - 1.0))) * k_hat_prev2
                        k_hat_prev2, k_hat_prev1 = k_hat_prev1, kh
                    rad_w = (FOUR_PI / (2 * l + 1)) * ih * exp_inv_d * kh
                    g_ext[j, col : col + width] = prefac * ((q * rad_w) @ Y_scaled[:, col : col + width])
                    col += width
        else:
            Y = real_spherical_harmonics_np(d_vec, int(p))  # (Ne, L)
            col = 0
            for l in range(int(p) + 1):
                width = 2 * l + 1
                if kap <= 1.0e-14:
                    rad_w = (FOUR_PI / (2 * l + 1)) * (R ** l) / (d_len ** (l + 1))
                else:
                    il_R = float(special.spherical_in(l, kap * R))
                    kl_d = special.spherical_kn(l, kap * d_len)
                    rad_w = (8.0 * kap * il_R) * kl_d
                g_ext[j, col : col + width] = prefac * ((q * rad_w) @ Y[:, col : col + width])
                col += width
    return g_ext.reshape(-1)


def direct_yukawa_energy_np(
    pos_A: np.ndarray,
    q_A: np.ndarray,
    pos_B: np.ndarray | None,
    q_B: np.ndarray | None,
    *,
    eps_out: float,
    kappa: float,
    coulomb_prefactor: float,
) -> float:
    """Exact direct pairwise Yukawa energy in solvent eps_out (cross if pos_B given, else self-pairs)."""
    pA = np.asarray(pos_A, dtype=np.float64)
    vA = np.asarray(q_A, dtype=np.float64)
    if pA.shape[0] == 0:
        return 0.0
    prefac = float(coulomb_prefactor) / float(eps_out)
    kap = float(kappa)
    total = 0.0
    chunk = 512

    if pos_B is None or q_B is None:
        # Pairwise interaction among distinct charges in A (0.5 factor)
        n = pA.shape[0]
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            diff = pA[s0:s1, None, :] - pA[None, :, :]
            d = np.linalg.norm(diff, axis=2)
            # Zero out self-diagonal entries
            rows = np.arange(s0, s1)[:, None]
            cols = np.arange(n)[None, :]
            mask = rows != cols
            d_safe = np.where(mask, d, 1.0)
            kern = np.where(mask, (np.exp(-kap * d_safe) if kap > 1.0e-14 else 1.0) / d_safe, 0.0)
            total += float(np.sum((vA[s0:s1, None] * vA[None, :]) * kern))
        return 0.5 * prefac * total

    pB = np.asarray(pos_B, dtype=np.float64)
    vB = np.asarray(q_B, dtype=np.float64)
    if pB.shape[0] == 0:
        return 0.0
    for s0 in range(0, pA.shape[0], chunk):
        s1 = min(pA.shape[0], s0 + chunk)
        d = np.linalg.norm(pA[s0:s1, None, :] - pB[None, :, :], axis=2)
        kern = (np.exp(-kap * d) if kap > 1.0e-14 else 1.0) / d
        total += float(np.sum((vA[s0:s1, None] * vB[None, :]) * kern))
    return prefac * total


def compute_exterior_incoming_field_torch(
    centers_A: np.ndarray,
    radii_A: np.ndarray,
    ext_positions_A: np.ndarray,
    ext_values_e: np.ndarray,
    *,
    eps_out: float,
    kappa: float,
    coulomb_prefactor: float,
    p: int,
    device: str | "torch.device",
    dtype: "torch.dtype",
    sphere_indices: np.ndarray | None = None,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> "torch.Tensor":
    """Vectorized overflow-free incoming multipole field g_tilde_ext on CPU or CUDA GPU.

    Uses the smooth kappa >= 0 identity:
      8*kappa * i_l(kappa R) * k_l(kappa d)
        = (4*pi / (2l+1)) * (R / d)^l / d * exp(-kappa*d) * i_hat_l(kappa R) * k_hat_l(kappa d),
    which is O(1) and overflow-free in BOTH float64 and float32, and ~1000x faster on GPU!
    """
    assert torch is not None
    centers = np.asarray(centers_A, dtype=np.float64)
    radii = np.asarray(radii_A, dtype=np.float64)
    pos = np.asarray(ext_positions_A, dtype=np.float64)
    q = np.asarray(ext_values_e, dtype=np.float64)
    N = centers.shape[0]
    p = int(p)
    L = (p + 1) ** 2
    dev = torch.device(device)
    g_ext = torch.zeros((N, L), device=dev, dtype=dtype)
    if pos.shape[0] == 0:
        return g_ext.reshape(-1)
    nz = np.abs(q) > 1.0e-15
    if not np.any(nz):
        return g_ext.reshape(-1)
    pos = pos[nz]
    q = q[nz]

    idx_arr = np.arange(N, dtype=np.int64) if sphere_indices is None else np.asarray(sphere_indices, dtype=np.int64)
    if idx_arr.size == 0:
        return g_ext.reshape(-1)

    kap = float(kappa)
    prefac = float(coulomb_prefactor) / float(eps_out)
    # Precompute exact (4*pi/(2l+1)) * i_hat_l(kappa R_j) on CPU in float64 for selected spheres
    # Note: i_hat_l(x) = (2l+1)!! * i_l(x) / x^l -> 1 at x=0.
    Ns = int(idx_arr.size)
    c_sel = centers[idx_arr]
    r_sel = radii[idx_arr]
    i_hat_pref = np.empty((Ns, p + 1), dtype=np.float64)
    log_df = {k: _double_factorial_log(k) for k in range(-1, 2 * p + 3)}
    for ii in range(Ns):
        x = kap * float(r_sel[ii])
        for l in range(p + 1):
            if x <= 1.0e-12:
                ih = 1.0
            else:
                il = float(special.spherical_in(l, x))
                ih = math.exp(log_df[2 * l + 1] - l * math.log(x)) * il
            i_hat_pref[ii, l] = prefac * (FOUR_PI / (2 * l + 1)) * ih

    c_t = torch.as_tensor(c_sel, device=dev, dtype=dtype)
    r_t = torch.as_tensor(r_sel, device=dev, dtype=dtype)
    ih_t = torch.as_tensor(i_hat_pref, device=dev, dtype=dtype)
    pos_t = torch.as_tensor(pos, device=dev, dtype=dtype)
    q_t = torch.as_tensor(q, device=dev, dtype=dtype)
    l_idx = _get_lam_idx_torch(dev, p)  # maps lm in [0..L-1] -> l in [0..p]
    l_powers = torch.arange(p + 1, device=dev, dtype=dtype)

    Ne = pos_t.shape[0]
    chunk_s = max(1, min(Ns, 65536 // max(Ne, 1)))
    out_sel = torch.empty((Ns, L), device=dev, dtype=dtype)
    for s0 in range(0, Ns, chunk_s):
        s1 = min(Ns, s0 + chunk_s)
        nc = s1 - s0
        # d_vec: (nc, Ne, 3)
        d_vec = pos_t[None, :, :] - c_t[s0:s1, None, :]
        d_len = torch.linalg.norm(d_vec, dim=2)  # (nc, Ne)
        r_c = r_t[s0:s1, None]  # (nc, 1)
        if bool(torch.any(d_len <= r_c * (1.0 + 1.0e-12)).item()):
            raise ValueError("Exterior charge lies inside or on a dielectric sphere")
        dl_flat = d_len.reshape(nc * Ne)
        if kap <= 1.0e-14:
            k_hat = torch.ones((nc, Ne, p + 1), device=dev, dtype=dtype)
            exp_inv_d = 1.0 / d_len
        else:
            k_hat = spherical_kn_hat_torch(p, kap * dl_flat).reshape(nc, Ne, p + 1)
            exp_inv_d = torch.exp(-kap * d_len) / d_len

        if _validate_harmonic_backend(harmonic_backend) == "cartesian":
            # (R/d)^l * Y_lm(d_hat) = R_lm((R / d^2) * d_vec) in ONE polynomial pass!
            w_flat = (d_vec * (r_c / (d_len * d_len))[:, :, None]).reshape(nc * Ne, 3)
            Y_scaled = real_solid_harmonics_torch(w_flat, p).reshape(nc, Ne, L)
            rad_l = (ih_t[s0:s1, None, :] * (q_t[None, :] * exp_inv_d)[:, :, None]) * k_hat
            out_sel[s0:s1] = torch.sum(rad_l[:, :, l_idx] * Y_scaled, dim=1)
        else:
            d_flat = d_vec.reshape(nc * Ne, 3)
            Y = real_spherical_harmonics_torch(d_flat, p).reshape(nc, Ne, L)
            ratio = r_c / d_len
            r_pow = torch.pow(ratio[:, :, None], l_powers[None, None, :])
            rad_l = (ih_t[s0:s1, None, :] * (q_t[None, :] * exp_inv_d)[:, :, None]) * r_pow * k_hat
            out_sel[s0:s1] = torch.sum(rad_l[:, :, l_idx] * Y, dim=1)

    idx_t = torch.as_tensor(idx_arr, device=dev, dtype=torch.int64)
    g_ext[idx_t] = out_sel
    return g_ext.reshape(-1)


def direct_yukawa_energy_torch(
    pos_A: np.ndarray,
    q_A: np.ndarray,
    pos_B: np.ndarray | None,
    q_B: np.ndarray | None,
    *,
    eps_out: float,
    kappa: float,
    coulomb_prefactor: float,
    device: str | "torch.device",
    dtype: "torch.dtype",
) -> float:
    """Fast chunked pairwise direct Yukawa energy in solvent on CPU or CUDA GPU."""
    assert torch is not None
    pA_np = np.asarray(pos_A, dtype=np.float64)
    vA_np = np.asarray(q_A, dtype=np.float64)
    if pA_np.shape[0] == 0:
        return 0.0
    dev = torch.device(device)
    pA = torch.as_tensor(pA_np, device=dev, dtype=dtype)
    vA = torch.as_tensor(vA_np, device=dev, dtype=dtype)
    prefac = float(coulomb_prefactor) / float(eps_out)
    kap = float(kappa)
    chunk = 1024
    total = torch.zeros((), device=dev, dtype=torch.float64)

    if pos_B is None or q_B is None:
        n = pA.shape[0]
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            d = torch.cdist(pA[s0:s1], pA)
            rows = torch.arange(s0, s1, device=dev)[:, None]
            cols = torch.arange(n, device=dev)[None, :]
            mask = rows != cols
            d_safe = torch.where(mask, d, torch.ones_like(d))
            kern = torch.where(mask, (torch.exp(-kap * d_safe) if kap > 1.0e-14 else torch.ones_like(d_safe)) / d_safe, torch.zeros_like(d_safe))
            total = total + torch.sum((vA[s0:s1, None] * vA[None, :]) * kern, dtype=torch.float64)
        return 0.5 * prefac * float(total.item())

    pB_np = np.asarray(pos_B, dtype=np.float64)
    vB_np = np.asarray(q_B, dtype=np.float64)
    if pB_np.shape[0] == 0:
        return 0.0
    pB = torch.as_tensor(pB_np, device=dev, dtype=dtype)
    vB = torch.as_tensor(vB_np, device=dev, dtype=dtype)
    for s0 in range(0, pA.shape[0], chunk):
        s1 = min(pA.shape[0], s0 + chunk)
        d = torch.cdist(pA[s0:s1], pB)
        kern = (torch.exp(-kap * d) if kap > 1.0e-14 else torch.ones_like(d)) / d
        total = total + torch.sum((vA[s0:s1, None] * vB[None, :]) * kern, dtype=torch.float64)
    return prefac * float(total.item())


def isolated_sphere_reaction_energy_np(
    Q_tilde: np.ndarray,
    local_coeffs: dict[str, np.ndarray],
) -> np.ndarray | float:
    """Exact analytic Kirkwood isolated-sphere solvation energy (g = 0, chat p. 15)."""
    w = 0.5 * (local_coeffs["tau_tilde"] - 1.0) * local_coeffs["s_scale"]
    Q = np.asarray(Q_tilde, dtype=np.float64)
    if Q.ndim == 1:
        return float(np.dot(w, Q * Q))
    return (Q * Q) @ w


def compute_multipole_moments_np(
    centers_A: np.ndarray,
    radii_A: np.ndarray,
    charge_positions_A: np.ndarray,
    charge_values_e: np.ndarray,
    charge_sphere_indices: np.ndarray,
    p: int,
    *,
    dtype: np.dtype = np.float64,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> np.ndarray:
    """Analytical multipole moments Q_tilde on CPU in O(Nq * (p+1)^2)."""
    backend = _validate_harmonic_backend(harmonic_backend)
    centers = np.asarray(centers_A, dtype=np.float64)
    radii = np.asarray(radii_A, dtype=np.float64)
    pos = np.asarray(charge_positions_A, dtype=np.float64)
    labels = np.asarray(charge_sphere_indices, dtype=np.int64)
    q = np.asarray(charge_values_e, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q[None, :]

    N = centers.shape[0]
    p = int(p)
    L = (p + 1) ** 2
    if pos.shape[0] == 0:
        out = np.zeros((q.shape[0], N * L), dtype=dtype)
        return out[0] if single else out

    disp = pos - centers[labels]
    r_sel = radii[labels]
    if np.any(np.einsum("ij,ij->i", disp, disp) >= r_sel * r_sel):
        raise ValueError("every fixed charge must lie strictly inside its sphere")

    if backend == "cartesian":
        Y = real_solid_harmonics_np(disp / r_sel[:, None], p)
    else:
        rho = np.linalg.norm(disp, axis=1)
        r_frac = rho / r_sel
        Y = real_spherical_harmonics_np(disp, p)
        col = 0
        r_pow = np.ones_like(r_frac)
        for l in range(p + 1):
            width = 2 * l + 1
            if l > 0:
                Y[:, col : col + width] *= r_pow[:, None]
            col += width
            if l < p:
                r_pow = r_pow * r_frac

    Y = Y.astype(dtype, copy=False)
    q_dt = q.astype(dtype, copy=False)
    B = q_dt.shape[0]
    Q = np.zeros((B, N, L), dtype=dtype)
    for j in range(N):
        mask = labels == j
        if np.any(mask):
            Q[:, j, :] = q_dt[:, mask] @ Y[mask]
    Q = Q.reshape(B, N * L)
    return Q[0] if single else Q


def compute_multipole_moments_torch(
    centers_A: "torch.Tensor",
    radii_A: "torch.Tensor",
    charge_positions_A: "torch.Tensor",
    charge_values_e: "torch.Tensor",
    charge_sphere_indices: "torch.Tensor",
    p: int,
    *,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> "torch.Tensor":
    """Vectorized analytical multipole moments Q_tilde in PyTorch (float64 or float32)."""
    assert torch is not None
    backend = _validate_harmonic_backend(harmonic_backend)
    p = int(p)
    L = (p + 1) ** 2
    device = centers_A.device
    dtype = centers_A.dtype

    if centers_A.ndim == 3:
        B, N, _ = centers_A.shape
        Nq = charge_positions_A.shape[1]
        if Nq == 0:
            return torch.zeros((B, N * L), device=device, dtype=dtype)
        c_sel = centers_A[:, charge_sphere_indices, :]
        r_sel = radii_A[charge_sphere_indices]
        disp = (charge_positions_A - c_sel).reshape(B * Nq, 3)
        r_rep = r_sel.repeat(B)
        if backend == "cartesian":
            Y = real_solid_harmonics_torch(disp / r_rep[:, None], p)
        else:
            deg_vec = _get_deg_vec_torch(device, dtype, p)
            rho = torch.linalg.norm(disp, dim=1)
            r_frac = rho / r_rep
            Y = real_spherical_harmonics_torch(disp, p) * torch.pow(r_frac[:, None], deg_vec[None, :])
        weighted = charge_values_e.reshape(B * Nq, 1) * Y
        batch_offsets = torch.arange(B, device=device, dtype=torch.int64)[:, None] * N
        flat_sphere_idx = (batch_offsets + charge_sphere_indices[None, :]).reshape(-1)
        Q = torch.zeros((B * N, L), device=device, dtype=dtype)
        Q.index_add_(0, flat_sphere_idx, weighted)
        return Q.reshape(B, N * L)

    N = centers_A.shape[0]
    single = charge_values_e.ndim == 1
    q = charge_values_e[None, :] if single else charge_values_e
    B = q.shape[0]
    Nq = charge_positions_A.shape[0]
    if Nq == 0:
        out = torch.zeros((B, N * L), device=device, dtype=dtype)
        return out[0] if single else out

    disp = charge_positions_A - centers_A[charge_sphere_indices]
    r_sel = radii_A[charge_sphere_indices]
    if backend == "cartesian":
        Y = real_solid_harmonics_torch(disp / r_sel[:, None], p)
    else:
        deg_vec = _get_deg_vec_torch(device, dtype, p)
        rho = torch.linalg.norm(disp, dim=1)
        r_frac = rho / r_sel
        Y = real_spherical_harmonics_torch(disp, p) * torch.pow(r_frac[:, None], deg_vec[None, :])

    if B == 1:
        weighted = q[0, :, None] * Y
        Q = torch.zeros((N, L), device=device, dtype=dtype)
        Q.index_add_(0, charge_sphere_indices, weighted)
        return Q.reshape(N * L)

    Q_bnl = torch.zeros((B, N, L), device=device, dtype=dtype)
    if N <= 64:
        for j in range(N):
            mask = charge_sphere_indices == j
            if torch.any(mask):
                Q_bnl[:, j, :] = q[:, mask] @ Y[mask]
        return Q_bnl.reshape(B, N * L)
    Q_nbl = torch.zeros((N, B, L), device=device, dtype=dtype)
    weighted = q.T[:, :, None] * Y[:, None, :]
    Q_nbl.index_add_(0, charge_sphere_indices, weighted)
    return Q_nbl.permute(1, 0, 2).reshape(B, N * L)


def assemble_translation_matrix_cpu(
    centers_A: np.ndarray,
    local_coeffs: dict[str, np.ndarray],
    kappa: float,
    gaunt: RealGauntTable,
    *,
    cutoff_distance_A: float | None = None,
    dtype: np.dtype = np.float64,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> np.ndarray | sparse.csr_matrix:
    """Assemble normalized Gaunt translation matrix T_tilde on CPU in O(N^2 p^5) (or O(N p^5) with cutoff)."""
    backend = _validate_harmonic_backend(harmonic_backend)
    centers = np.asarray(centers_A, dtype=np.float64)
    N = centers.shape[0]
    L = gaunt.L
    M = N * L
    if N <= 1:
        return sparse.csr_matrix((M, M), dtype=dtype) if cutoff_distance_A is not None else np.zeros((M, M), dtype=dtype)

    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    mask = ~np.eye(N, dtype=bool)
    if cutoff_distance_A is not None:
        mask &= dist <= float(cutoff_distance_A)
    jj, kk = np.nonzero(mask)
    P = jj.shape[0]
    if P == 0:
        return sparse.csr_matrix((M, M), dtype=dtype) if cutoff_distance_A is not None else np.zeros((M, M), dtype=dtype)

    d_vec = centers[jj] - centers[kk]
    d_len = dist[jj, kk]
    lam_max = 2 * gaunt.p
    if backend == "cartesian":
        Y_2p = real_solid_harmonics_np(d_vec / d_len[:, None], lam_max)
    else:
        Y_2p = real_spherical_harmonics_np(d_vec, lam_max)
    kd = float(kappa) * d_len
    col = 0
    for lam in range(lam_max + 1):
        width = 2 * lam + 1
        Y_2p[:, col : col + width] *= special.spherical_kn(lam, kd)[:, None]
        col += width

    blocks = (gaunt.csr_cpu @ Y_2p.T).T.reshape(P, L, L)
    i_l = local_coeffs["i_l"]
    inv_k_l = 1.0 / local_coeffs["k_l"]
    blocks *= i_l[jj, :, None] * inv_k_l[kk, None, :]
    blocks = blocks.astype(dtype, copy=False)

    if cutoff_distance_A is not None:
        row_offsets = (jj * L)[:, None, None] + np.arange(L)[None, :, None]
        col_offsets = (kk * L)[:, None, None] + np.arange(L)[None, None, :]
        rows_flat = np.broadcast_to(row_offsets, (P, L, L)).reshape(-1)
        cols_flat = np.broadcast_to(col_offsets, (P, L, L)).reshape(-1)
        csr = sparse.csr_matrix((blocks.reshape(-1), (rows_flat, cols_flat)), shape=(M, M), dtype=dtype)
        csr.sort_indices()
        return csr

    T4 = np.zeros((N, N, L, L), dtype=dtype)
    T4[jj, kk] = blocks
    return T4.transpose(0, 2, 1, 3).reshape(M, M)


def _gaunt_pair_basis_torch(
    d_vec: "torch.Tensor",
    d_len: "torch.Tensor",
    kappa: float,
    lam_max: int,
    *,
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> "torch.Tensor":
    """Compute overflow-free normalized pair basis F_{lam, M}(d_jk) for BOTH float32 & float64.

    F_{lam, M} = (exp(-kd) * k_hat_lam(kd) / kd^{lam+1}) * R_{lam, M}(d_hat).
    Combined with G_hat, row_fac, col_fac -> exact T_tilde with zero float32 overflow!
    """
    assert torch is not None
    device = d_vec.device
    dtype = d_vec.dtype
    if _validate_harmonic_backend(harmonic_backend) == "cartesian":
        Y_2p = real_solid_harmonics_torch(d_vec / d_len[:, None], lam_max)  # (P, L2p)
    else:
        Y_2p = real_spherical_harmonics_torch(d_vec, lam_max)  # (P, L2p)
    kd = float(kappa) * d_len
    k_hat = spherical_kn_hat_torch(lam_max, kd)  # (P, lam_max + 1)

    # Radial factor: exp(-kd) * k_hat_lam(kd) / kd^{lam + 1}
    # Compute inv_kd powers via cumprod (1 kernel!)
    inv_kd = 1.0 / kd
    exp_neg_kd = torch.exp(-kd)
    p0 = (exp_neg_kd * inv_kd)[:, None]
    if lam_max >= 1:
        steps = inv_kd[:, None].expand(-1, lam_max)
        inv_powers = torch.cumprod(torch.cat((p0, steps), dim=1), dim=1)  # (P, lam_max + 1)
    else:
        inv_powers = p0
    radial_lam = k_hat * inv_powers  # (P, lam_max + 1)

    # Expand radial_lam to L2p columns in ONE gather (cached index tensor)!
    lam_idx = _get_lam_idx_torch(device, lam_max)
    return Y_2p * radial_lam[:, lam_idx]


def _gaunt_contract_torch(
    gaunt: RealGauntTable,
    F_pairs: "torch.Tensor",
    *,
    gaunt_mode: str = "auto",
) -> "torch.Tensor":
    """Contract normalized Gaunt matrix (L^2, L2p) with F_pairs.T (L2p, P_tot) -> (L^2, P_tot)."""
    assert torch is not None
    device = F_pairs.device
    dtype = F_pairs.dtype
    mode = str(gaunt_mode).lower()
    if mode == "auto":
        # On CUDA in float32, dense cuBLAS GEMM at p <= 8 runs at full 12.7 TFLOP/s and beats cuSPARSE!
        use_dense = bool(device.type == "cuda" and dtype == torch.float32 and gaunt.p <= 8)
    elif mode == "dense":
        use_dense = True
    elif mode == "sparse":
        use_dense = False
    else:
        raise ValueError("gaunt_mode must be 'auto', 'sparse', or 'dense'")

    if use_dense:
        G_dense = gaunt.get_torch_dense(device, dtype, normalized=True)
        return G_dense @ F_pairs.T
    G_csr = gaunt.get_torch_csr(device, dtype, normalized=True)
    return torch.sparse.mm(G_csr, F_pairs.T)


def assemble_translation_matrix_torch(
    centers_A: "torch.Tensor",
    row_fac: "torch.Tensor",
    col_fac: "torch.Tensor",
    kappa: float,
    gaunt: RealGauntTable,
    *,
    cutoff_distance_A: float | None = None,
    gaunt_mode: str = "auto",
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
) -> "torch.Tensor":
    """Overflow-free vectorized Gaunt translation matrix assembly in PyTorch (float64 & float32).

    Supports:
      - Single geometry centers (N, 3) -> (M, M) dense or CSR (if cutoff_distance_A set)
      - Batched geometries centers (B, N, 3) -> (B, M, M) dense
    """
    assert torch is not None
    device = centers_A.device
    dtype = centers_A.dtype
    L = gaunt.L
    lam_max = 2 * gaunt.p

    if centers_A.ndim == 3:
        if cutoff_distance_A is not None:
            raise ValueError("cutoff_distance_A is only supported for single-geometry CSR assembly")
        B, N, _ = centers_A.shape
        M = N * L
        if N <= 1:
            return torch.zeros((B, M, M), device=device, dtype=dtype)
        jj, kk, pair_lin = _get_offdiag_pairs_torch(device, N)
        P = jj.shape[0]
        d_vec = (centers_A[:, jj, :] - centers_A[:, kk, :]).reshape(B * P, 3)
        d_len = torch.linalg.norm(d_vec, dim=1)
        F_pairs = _gaunt_pair_basis_torch(d_vec, d_len, kappa, lam_max, harmonic_backend=harmonic_backend)
        blocks = _gaunt_contract_torch(gaunt, F_pairs, gaunt_mode=gaunt_mode).T.reshape(B, P, L, L)
        scale_pair = row_fac[jj, :, None] * col_fac[kk, None, :]
        blocks = blocks * scale_pair[None, :, :, :]
        T_flat = torch.zeros((B, N * N, L * L), device=device, dtype=dtype)
        T_flat.index_copy_(1, pair_lin, blocks.reshape(B, P, L * L))
        return T_flat.reshape(B, N, N, L, L).permute(0, 1, 3, 2, 4).reshape(B, M, M)

    N = centers_A.shape[0]
    M = N * L
    if N <= 1:
        return torch.zeros((M, M), device=device, dtype=dtype)

    pair_lin_single = None
    if cutoff_distance_A is None:
        jj, kk, pair_lin_single = _get_offdiag_pairs_torch(device, N)
        d_vec = centers_A[jj] - centers_A[kk]
        d_len = torch.linalg.norm(d_vec, dim=1)
        P = jj.shape[0]
    else:
        diff = centers_A[:, None, :] - centers_A[None, :, :]
        dist = torch.linalg.norm(diff, dim=2)
        mask = (~torch.eye(N, dtype=torch.bool, device=device)) & (dist <= float(cutoff_distance_A))
        jj, kk = torch.nonzero(mask, as_tuple=True)
        P = jj.shape[0]
        if P == 0:
            return torch.sparse_csr_tensor(
                torch.zeros(M + 1, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=dtype, device=device),
                size=(M, M),
                device=device,
                dtype=dtype,
            )
        d_vec = centers_A[jj] - centers_A[kk]
        d_len = dist[jj, kk]
    F_pairs = _gaunt_pair_basis_torch(d_vec, d_len, kappa, lam_max, harmonic_backend=harmonic_backend)
    blocks = _gaunt_contract_torch(gaunt, F_pairs, gaunt_mode=gaunt_mode).T.reshape(P, L, L)
    blocks = blocks * (row_fac[jj, :, None] * col_fac[kk, None, :])

    if cutoff_distance_A is not None:
        l_range = torch.arange(L, device=device, dtype=torch.int64)
        row_idx = (jj[:, None, None] * L + l_range[None, :, None]).expand(P, L, L).reshape(-1)
        col_idx = (kk[:, None, None] * L + l_range[None, None, :]).expand(P, L, L).reshape(-1)
        coo = torch.sparse_coo_tensor(
            torch.stack((row_idx, col_idx), dim=0),
            blocks.reshape(-1),
            size=(M, M),
            device=device,
            dtype=dtype,
        ).coalesce()
        return coo.to_sparse_csr()

    assert pair_lin_single is not None
    T_flat = torch.zeros((N * N, L * L), device=device, dtype=dtype)
    T_flat.index_copy_(0, pair_lin_single, blocks.reshape(P, L * L))
    return T_flat.reshape(N, N, L, L).permute(0, 2, 1, 3).reshape(M, M)


def gmres_torch_single(
    matvec_fn,
    rhs: "torch.Tensor",
    *,
    precond_fn=None,
    rtol: float = 1.0e-10,
    maxiter: int = 80,
) -> tuple["torch.Tensor", int]:
    """Left-preconditioned Arnoldi-GMRES in PyTorch (float64 or float32)."""
    assert torch is not None
    device = rhs.device
    dtype = rhs.dtype
    M = rhs.shape[0]
    m_max = min(int(maxiter), M)
    eps_safe = 1.0e-30 if dtype == torch.float64 else 1.0e-12

    r0 = precond_fn(rhs) if precond_fn is not None else rhs
    rhs_norm = torch.linalg.norm(r0)
    if float(rhs_norm) <= eps_safe:
        return torch.zeros_like(rhs), 0
    tol = float(rtol) * float(rhs_norm)

    V = torch.zeros((M, m_max + 1), device=device, dtype=dtype)
    H = torch.zeros((m_max + 1, m_max), device=device, dtype=dtype)
    V[:, 0] = r0 / rhs_norm

    cs = np.zeros(m_max, dtype=np.float64)
    sn = np.zeros(m_max, dtype=np.float64)
    g_vec = np.zeros(m_max + 1, dtype=np.float64)
    g_vec[0] = float(rhs_norm)

    k_done = 0
    for j in range(m_max):
        w = matvec_fn(V[:, j])
        if precond_fn is not None:
            w = precond_fn(w)
        Vj = V[:, : j + 1]
        h_col = Vj.T @ w
        w = w - Vj @ h_col
        dh = Vj.T @ w
        w = w - Vj @ dh
        h_col = h_col + dh
        H[: j + 1, j] = h_col
        h_next = torch.linalg.norm(w)
        H[j + 1, j] = h_next

        h_np = H[: j + 2, j].detach().cpu().numpy().astype(np.float64, copy=True)
        for i in range(j):
            tmp = cs[i] * h_np[i] + sn[i] * h_np[i + 1]
            h_np[i + 1] = -sn[i] * h_np[i] + cs[i] * h_np[i + 1]
            h_np[i] = tmp
        r = math.hypot(h_np[j], h_np[j + 1])
        if r == 0.0:
            cs[j], sn[j] = 1.0, 0.0
        else:
            cs[j], sn[j] = h_np[j] / r, h_np[j + 1] / r
        h_np[j] = r
        h_np[j + 1] = 0.0
        H[: j + 2, j] = torch.as_tensor(h_np, device=device, dtype=dtype)

        g_vec[j + 1] = -sn[j] * g_vec[j]
        g_vec[j] = cs[j] * g_vec[j]
        k_done = j + 1

        if abs(g_vec[j + 1]) <= tol:
            break
        if float(h_next) > eps_safe:
            V[:, j + 1] = w / h_next

    R_tri = H[:k_done, :k_done]
    g_rhs = torch.as_tensor(g_vec[:k_done], device=device, dtype=dtype)
    y = torch.linalg.solve_triangular(R_tri, g_rhs[:, None], upper=True)[:, 0]
    return V[:, :k_done] @ y, k_done


def _solve_hessenberg_ls_cpu(H_np: np.ndarray, rhs_norm_np: np.ndarray, eps_safe: float) -> tuple[np.ndarray, float]:
    """Solve B tiny (k+1, k) upper-Hessenberg least-squares problems in float64 on CPU."""
    B, kp1, k = H_np.shape
    e1 = np.zeros((B, kp1), dtype=np.float64)
    e1[:, 0] = rhs_norm_np
    safe_norm = np.maximum(rhs_norm_np, eps_safe)

    Q_h, R_h = np.linalg.qr(H_np, mode="reduced")
    diag_abs = np.abs(np.diagonal(R_h, axis1=1, axis2=2))
    scale_R = np.maximum(np.max(np.abs(R_h), axis=(1, 2)), 1.0e-30)
    well_cond = np.min(diag_abs, axis=1) > (1.0e-11 * scale_R)

    y = np.zeros((B, k), dtype=np.float64)
    if np.all(well_cond):
        qt_e1 = np.einsum("bji,bj->bi", Q_h, e1)
        y = np.linalg.solve(R_h, qt_e1[..., None])[..., 0]
    else:
        for bi in range(B):
            if well_cond[bi]:
                qt_e1 = Q_h[bi].T @ e1[bi]
                y[bi] = np.linalg.solve(R_h[bi], qt_e1)
            elif rhs_norm_np[bi] > eps_safe:
                y[bi] = np.linalg.lstsq(H_np[bi], e1[bi], rcond=None)[0]

    res_vec = e1 - np.einsum("bij,bj->bi", H_np, y)
    rel_res = np.linalg.norm(res_vec, axis=1) / safe_norm
    rel_res = np.where(rhs_norm_np <= eps_safe, 0.0, rel_res)
    return y, float(np.max(rel_res))


def gmres_torch_batched(
    A_or_T_batch: "torch.Tensor",
    rhs_batch: "torch.Tensor",
    *,
    sigma: "torch.Tensor | None" = None,
    rtol: float = 1.0e-10,
    maxiter: int = 60,
    check_every: int = 2,
    min_check_iter: int = 4,
) -> tuple["torch.Tensor", int]:
    """High-speed batched Arnoldi-GMRES for B independent systems (float64 or float32).

    Eliminates O(k^2) per-iteration GPU Givens kernel launches by solving the tiny
    (B, k+1, k) Hessenberg least-squares problem in float64 on CPU only at periodic
    convergence checks. When `sigma` is provided, applies (I - sigma * T) matrix-free
    without allocating or copying A_batch.
    """
    assert torch is not None
    device = A_or_T_batch.device
    dtype = A_or_T_batch.dtype
    B, M, _ = A_or_T_batch.shape
    m_max = min(int(maxiter), M)
    eps_safe = 1.0e-30 if dtype == torch.float64 else 1.0e-12

    rhs_norm = torch.linalg.norm(rhs_batch, dim=1)
    safe_norm = torch.clamp(rhs_norm, min=eps_safe)
    rhs_norm_np = rhs_norm.detach().cpu().numpy().astype(np.float64, copy=False)

    V = torch.zeros((B, M, m_max + 1), device=device, dtype=dtype)
    H = torch.zeros((B, m_max + 1, m_max), device=device, dtype=dtype)
    V[:, :, 0] = rhs_batch / safe_norm[:, None]

    sig_b = None if sigma is None else sigma[None, :]
    k_done = 0
    y_cpu = np.zeros((B, 1), dtype=np.float64)

    for j in range(m_max):
        vj = V[:, :, j : j + 1]
        if sig_b is None:
            w = torch.bmm(A_or_T_batch, vj).squeeze(-1)
        else:
            w = vj.squeeze(-1) - sig_b * torch.bmm(A_or_T_batch, vj).squeeze(-1)

        Vj = V[:, :, : j + 1]
        h_col = torch.bmm(Vj.transpose(1, 2), w.unsqueeze(-1)).squeeze(-1)
        w = w - torch.bmm(Vj, h_col.unsqueeze(-1)).squeeze(-1)
        dh = torch.bmm(Vj.transpose(1, 2), w.unsqueeze(-1)).squeeze(-1)
        w = w - torch.bmm(Vj, dh.unsqueeze(-1)).squeeze(-1)
        h_col = h_col + dh

        h_next = torch.linalg.norm(w, dim=1)
        H[:, : j + 1, j] = h_col
        H[:, j + 1, j] = h_next
        k_done = j + 1

        should_check = (k_done >= min_check_iter and ((k_done - min_check_iter) % max(1, check_every) == 0)) or (k_done == m_max)
        if should_check:
            H_np = H[:, : k_done + 1, :k_done].detach().cpu().numpy().astype(np.float64, copy=False)
            y_cpu, max_res = _solve_hessenberg_ls_cpu(H_np, rhs_norm_np, eps_safe)
            if max_res <= float(rtol) or k_done == m_max:
                break

        V[:, :, j + 1] = w / torch.clamp(h_next[:, None], min=eps_safe)

    y_t = torch.as_tensor(y_cpu, device=device, dtype=dtype).unsqueeze(-1)
    x = torch.bmm(V[:, :, :k_done], y_t).squeeze(-1)
    return x, k_done


class MultiSphereDHSolver:
    """Analytical Debye--Huckel multipole solver for disjoint dielectric spheres (float64 & float32).

    Implements the exact eliminated formulation from izpeljava.tex & chat on CPU and CUDA GPU:
      - Vectorized O(p)-launch real spherical harmonics & overflow-free normalized Gaunt assembly
      - Eliminated M x M system (I - Sigma T) b = Tau s via LU or GMRES (with auto rtol per dtype)
      - Direct interaction energy, two-cluster perturbation binding energy, Yukawa cutoff (CSR)
      - Fixed-geometry batched accelerators: cached LU, K_eff (M x M), and K_site (N_q x N_q)
    """

    def __init__(
        self,
        spheres: Iterable[DielectricSphere],
        *,
        epsilon_out: float,
        kappa_A_inverse: float,
        coulomb_prefactor_kJ_mol_A_e2: float,
        maximum_order: int = 5,
        device: str = "auto",
        dtype: str = "float64",
        solver: str = "auto",
        gmres_rtol: float | None = None,
        gmres_maxiter: int = 80,
        cutoff_distance_A: float | None = None,
        gaunt_mode: str = "auto",
        harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
        auto_cuda_minimum_system_size: int = 256,
        auto_gmres_minimum_system_size: int = 450,
    ) -> None:
        self.spheres = validate_disjoint_spheres(spheres)
        self.N = len(self.spheres)
        self.epsilon_out = float(epsilon_out)
        self.kappa = float(kappa_A_inverse)
        self.coulomb_prefactor = float(coulomb_prefactor_kJ_mol_A_e2)
        if self.epsilon_out <= 0.0 or self.kappa < 0.0 or self.coulomb_prefactor <= 0.0:
            raise ValueError("invalid physical parameters")
        self.maximum_order = int(maximum_order)
        self.L = (self.maximum_order + 1) ** 2
        self.M = self.N * self.L
        self.dtype_name, self.np_dtype, self.torch_dtype = _resolve_dtype(dtype)
        self.gmres_rtol = _default_gmres_rtol(self.dtype_name, gmres_rtol)
        self.gmres_maxiter = int(gmres_maxiter)
        self.cutoff_distance_A = None if cutoff_distance_A is None else float(cutoff_distance_A)
        self.gaunt_mode = str(gaunt_mode).lower()
        self.harmonic_backend = _validate_harmonic_backend(harmonic_backend)

        self.device = _resolve_device(device, self.M, auto_cuda_minimum_system_size)
        req_solver = str(solver).lower()
        if req_solver == "auto":
            if self.cutoff_distance_A is not None:
                self.solver_mode = "gmres"
            else:
                self.solver_mode = "gmres" if self.M > int(auto_gmres_minimum_system_size) else "lu"
        elif req_solver in {"lu", "gmres"}:
            if req_solver == "lu" and self.cutoff_distance_A is not None:
                raise ValueError("cutoff_distance_A requires solver='gmres' (sparse CSR operator)")
            self.solver_mode = req_solver
        else:
            raise ValueError("solver must be 'auto', 'lu', or 'gmres'")

        self.centers = np.asarray([s.center_A for s in self.spheres], dtype=np.float64)
        self.radii = np.asarray([s.radius_A for s in self.spheres], dtype=np.float64)
        self.eps_in = np.asarray([s.epsilon_in for s in self.spheres], dtype=np.float64)

        self.gaunt = get_real_gaunt_table(self.maximum_order)
        self.local_coeffs = local_scattering_coefficients(
            self.radii,
            self.eps_in,
            self.epsilon_out,
            self.kappa,
            self.coulomb_prefactor,
            self.maximum_order,
        )

        t0 = time.perf_counter()
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            dt = self.torch_dtype
            self._centers_t = torch.as_tensor(self.centers, device="cuda", dtype=dt)
            self._radii_t = torch.as_tensor(self.radii, device="cuda", dtype=dt)
            self._row_fac_t = torch.as_tensor(self.local_coeffs["row_fac"], device="cuda", dtype=dt)
            self._col_fac_t = torch.as_tensor(self.local_coeffs["col_fac"], device="cuda", dtype=dt)
            self._sigma_t = torch.as_tensor(self.local_coeffs["sigma_tilde"], device="cuda", dtype=dt)
            self._tau_t = torch.as_tensor(self.local_coeffs["tau_tilde"], device="cuda", dtype=dt)
            self._s_scale_t = torch.as_tensor(self.local_coeffs["s_scale"], device="cuda", dtype=dt)
            self.T_gpu = assemble_translation_matrix_torch(
                self._centers_t,
                self._row_fac_t,
                self._col_fac_t,
                self.kappa,
                self.gaunt,
                cutoff_distance_A=self.cutoff_distance_A,
                gaunt_mode=self.gaunt_mode,
                harmonic_backend=self.harmonic_backend,
            )
            torch.cuda.synchronize()
            self.T_cpu = None
        else:
            self.T_cpu = assemble_translation_matrix_cpu(
                self.centers,
                self.local_coeffs,
                self.kappa,
                self.gaunt,
                cutoff_distance_A=self.cutoff_distance_A,
                dtype=self.np_dtype,
                harmonic_backend=self.harmonic_backend,
            )
            self.T_gpu = None
        self.assembly_seconds = time.perf_counter() - t0

        self._scipy_lu = None
        self._torch_lu = None
        self._torch_pivots = None
        self._A_sys_cpu = None
        self._A_sys_gpu = None
        self._Keff_int_cpu = None
        self._Keff_int_gpu = None
        self._Keff_reac_cpu = None
        self._Keff_reac_gpu = None

        t1 = time.perf_counter()
        if self.solver_mode == "lu":
            self._ensure_lu()
        elif self.device == "cuda" and self.cutoff_distance_A is None:
            assert torch is not None and self.torch_dtype is not None
            self._A_sys_gpu = torch.eye(self.M, device="cuda", dtype=self.torch_dtype) - self._sigma_t[:, None] * self.T_gpu
            torch.cuda.synchronize()
        self.factorization_seconds = time.perf_counter() - t1

    def _ensure_lu(self) -> None:
        if self.cutoff_distance_A is not None:
            raise RuntimeError("LU factorization is unavailable when cutoff_distance_A is set")
        if self.device == "cuda":
            if self._torch_lu is None:
                assert torch is not None and self.torch_dtype is not None
                if self._A_sys_gpu is None:
                    self._A_sys_gpu = (
                        torch.eye(self.M, device="cuda", dtype=self.torch_dtype)
                        - self._sigma_t[:, None] * self.T_gpu
                    )
                self._torch_lu, self._torch_pivots = torch.linalg.lu_factor(self._A_sys_gpu)
                torch.cuda.synchronize()
        else:
            if self._scipy_lu is None:
                if self._A_sys_cpu is None:
                    sig = self.local_coeffs["sigma_tilde"].astype(self.np_dtype, copy=False)
                    self._A_sys_cpu = np.eye(self.M, dtype=self.np_dtype) - sig[:, None] * self.T_cpu
                self._scipy_lu = linalg.lu_factor(self._A_sys_cpu)

    def _matvec_T(self, v):
        if self.device == "cuda":
            assert torch is not None
            if self.cutoff_distance_A is not None:
                if v.ndim == 1:
                    return torch.sparse.mm(self.T_gpu, v[:, None])[:, 0]
                return torch.sparse.mm(self.T_gpu, v)
            return self.T_gpu @ v
        return self.T_cpu @ v

    def compute_multipole_moments(
        self,
        charge_positions_A: np.ndarray,
        charge_values_e: np.ndarray,
        charge_sphere_indices: np.ndarray,
    ):
        """Compute normalized multipole moments Q_tilde on the solver's device & dtype."""
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            pos_t = torch.as_tensor(charge_positions_A, device="cuda", dtype=self.torch_dtype)
            q_t = torch.as_tensor(charge_values_e, device="cuda", dtype=self.torch_dtype)
            lab_t = torch.as_tensor(charge_sphere_indices, device="cuda", dtype=torch.int64)
            return compute_multipole_moments_torch(
                self._centers_t, self._radii_t, pos_t, q_t, lab_t, self.maximum_order,
                harmonic_backend=self.harmonic_backend,
            )
        return compute_multipole_moments_np(
            self.centers,
            self.radii,
            charge_positions_A,
            charge_values_e,
            charge_sphere_indices,
            self.maximum_order,
            dtype=self.np_dtype,
            harmonic_backend=self.harmonic_backend,
        )

    def solve_multipoles(self, Q_tilde: np.ndarray | "torch.Tensor") -> SpectralResult:
        """Solve (I - Sigma T) b = Tau s for single (M,) or batched (B, M) multipole vectors."""
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            dt = self.torch_dtype
            Q_t = torch.as_tensor(Q_tilde, device="cuda", dtype=dt)
            single = Q_t.ndim == 1
            if single:
                Q_t = Q_t[None, :]
            B = Q_t.shape[0]
            s_t = Q_t * self._s_scale_t[None, :]
            rhs_t = s_t * self._tau_t[None, :]

            if self.solver_mode == "lu":
                self._ensure_lu()
                b_t = torch.linalg.lu_solve(self._torch_lu, self._torch_pivots, rhs_t.T).T
                iters = 0
            else:
                if B == 1:
                    if self.cutoff_distance_A is not None:
                        mv = lambda v: v - self._sigma_t * torch.sparse.mm(self.T_gpu, v[:, None])[:, 0]
                    else:
                        mv = lambda v: self._A_sys_gpu @ v
                    b1, iters = gmres_torch_single(mv, rhs_t[0], rtol=self.gmres_rtol, maxiter=self.gmres_maxiter)
                    b_t = b1[None, :]
                else:
                    if self.cutoff_distance_A is not None:
                        b_list = []
                        iters = 0
                        mv = lambda v: v - self._sigma_t * torch.sparse.mm(self.T_gpu, v[:, None])[:, 0]
                        for bi in range(B):
                            bx, it_i = gmres_torch_single(mv, rhs_t[bi], rtol=self.gmres_rtol, maxiter=self.gmres_maxiter)
                            b_list.append(bx)
                            iters = max(iters, it_i)
                        b_t = torch.stack(b_list, dim=0)
                    else:
                        A_rep = self._A_sys_gpu[None].expand(B, self.M, self.M)
                        b_t, iters = gmres_torch_batched(A_rep, rhs_t, rtol=self.gmres_rtol, maxiter=self.gmres_maxiter)

            g_t = self._matvec_T(b_t.T).T
            A_t = g_t + b_t - s_t
            dA_t = (1.0 + self._sigma_t[None, :]) * g_t
            E_reac_t = 0.5 * torch.sum(A_t * Q_t, dim=1)
            E_int_t = 0.5 * torch.sum(dA_t * Q_t, dim=1)
            iso_w = 0.5 * (self._tau_t - 1.0) * self._s_scale_t
            E_iso_t = torch.sum((Q_t * Q_t) * iso_w[None, :], dim=1)

            res_t = (b_t - self._sigma_t[None, :] * g_t) - rhs_t
            eps_safe = 1.0e-30 if dt == torch.float64 else 1.0e-12
            rel_res = float(
                torch.max(
                    torch.linalg.norm(res_t, dim=1)
                    / torch.clamp(torch.linalg.norm(rhs_t, dim=1), min=eps_safe)
                )
            )
            torch.cuda.synchronize()
            b_np = b_t.cpu().numpy()
            g_np = g_t.cpu().numpy()
            A_np = A_t.cpu().numpy()
            Er = E_reac_t.cpu().numpy()
            Ei = E_int_t.cpu().numpy()
            E0 = E_iso_t.cpu().numpy()
            if single:
                return SpectralResult(b_np[0], g_np[0], A_np[0], float(Er[0]), float(Ei[0]), float(E0[0]), iters, rel_res)
            return SpectralResult(b_np, g_np, A_np, Er, Ei, E0, iters, rel_res)

        # CPU backend
        Q = np.asarray(Q_tilde, dtype=self.np_dtype)
        single = Q.ndim == 1
        if single:
            Q = Q[None, :]
        B = Q.shape[0]
        sigma = self.local_coeffs["sigma_tilde"].astype(self.np_dtype, copy=False)
        tau = self.local_coeffs["tau_tilde"].astype(self.np_dtype, copy=False)
        s_scale = self.local_coeffs["s_scale"].astype(self.np_dtype, copy=False)
        s = Q * s_scale[None, :]
        rhs = s * tau[None, :]

        if self.solver_mode == "lu":
            self._ensure_lu()
            b = linalg.lu_solve(self._scipy_lu, rhs.T).T
            iters = 0
        else:
            iters = 0
            b = np.empty_like(rhs)

            def mv(v: np.ndarray) -> np.ndarray:
                nonlocal cur_it
                cur_it += 1
                return v - sigma * (self.T_cpu @ v)

            op = LinearOperator((self.M, self.M), matvec=mv, dtype=self.np_dtype)
            for bi in range(B):
                cur_it = 0
                bx, info = gmres(
                    op,
                    rhs[bi],
                    rtol=self.gmres_rtol,
                    atol=0.0,
                    restart=min(50, self.M),
                    maxiter=self.gmres_maxiter,
                )
                if info != 0:
                    raise RuntimeError(f"CPU GMRES failed to converge (info={info})")
                b[bi] = bx
                iters = max(iters, cur_it)

        g = (self.T_cpu @ b.T).T
        A_tilde = g + b - s
        dA_tilde = (1.0 + sigma[None, :]) * g
        E_reac = 0.5 * np.sum(A_tilde * Q, axis=1)
        E_int = 0.5 * np.sum(dA_tilde * Q, axis=1)
        E_iso = isolated_sphere_reaction_energy_np(Q, self.local_coeffs)

        res = (b - sigma[None, :] * g) - rhs
        eps_safe = 1.0e-30 if self.np_dtype == np.float64 else 1.0e-12
        rel_res = float(
            np.max(
                np.linalg.norm(res, axis=1)
                / np.maximum(np.linalg.norm(rhs, axis=1), eps_safe)
            )
        )
        if single:
            return SpectralResult(b[0], g[0], A_tilde[0], float(E_reac[0]), float(E_int[0]), float(E_iso[0]), iters, rel_res)
        return SpectralResult(b, g, A_tilde, E_reac, E_int, E_iso, iters, rel_res)

    def solve_charges(
        self,
        charge_positions_A: np.ndarray,
        charge_values_e: np.ndarray,
        charge_sphere_indices: np.ndarray,
        *,
        exterior_charge_positions_A: np.ndarray | None = None,
        exterior_charge_values_e: np.ndarray | None = None,
    ) -> SpectralResult:
        Q = self.compute_multipole_moments(charge_positions_A, charge_values_e, charge_sphere_indices)
        if exterior_charge_positions_A is None or exterior_charge_values_e is None or len(exterior_charge_values_e) == 0:
            return self.solve_multipoles(Q)

        # Exact zero-extra-sphere exterior solvent charges via spherical-harmonic addition theorem
        w_ext = self.local_coeffs["w_ext"]
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            dt = self.torch_dtype
            Q_t = torch.as_tensor(Q, device="cuda", dtype=dt)
            if Q_t.ndim != 1:
                raise ValueError("exterior charges currently support single-vector solve_charges")
            g_ext_t = compute_exterior_incoming_field_torch(
                self.centers,
                self.radii,
                exterior_charge_positions_A,
                exterior_charge_values_e,
                eps_out=self.epsilon_out,
                kappa=self.kappa,
                coulomb_prefactor=self.coulomb_prefactor,
                p=self.maximum_order,
                device="cuda",
                dtype=dt,
                harmonic_backend=self.harmonic_backend,
            )
            e_ext_direct = direct_yukawa_energy_torch(
                exterior_charge_positions_A,
                exterior_charge_values_e,
                None,
                None,
                eps_out=self.epsilon_out,
                kappa=self.kappa,
                coulomb_prefactor=self.coulomb_prefactor,
                device="cuda",
                dtype=dt,
            )
            w_ext_t = torch.as_tensor(w_ext, device="cuda", dtype=dt)
            s_t = Q_t * self._s_scale_t
            rhs_t = s_t * self._tau_t + self._sigma_t * g_ext_t
            if self.solver_mode == "lu":
                self._ensure_lu()
                b_t = torch.linalg.lu_solve(self._torch_lu, self._torch_pivots, rhs_t[:, None])[:, 0]
                iters = 0
            else:
                mv = (
                    (lambda v: v - self._sigma_t * torch.sparse.mm(self.T_gpu, v[:, None])[:, 0])
                    if self.cutoff_distance_A is not None
                    else (lambda v: self._A_sys_gpu @ v)
                )
                b_t, iters = gmres_torch_single(mv, rhs_t, rtol=self.gmres_rtol, maxiter=self.gmres_maxiter)
            g_tot_t = self._matvec_T(b_t) + g_ext_t
            A_t = g_tot_t + b_t - s_t
            dA_t = (1.0 + self._sigma_t) * g_tot_t
            e_ext_scat = 0.5 * float(torch.dot(w_ext_t * g_ext_t, b_t).item())
            e_reac = 0.5 * float(torch.dot(A_t, Q_t).item()) + e_ext_scat + e_ext_direct
            e_int = 0.5 * float(torch.dot(dA_t, Q_t).item()) + e_ext_scat + e_ext_direct
            iso_w = 0.5 * (self._tau_t - 1.0) * self._s_scale_t
            e_iso = float(torch.dot(Q_t * Q_t, iso_w).item())
            res_t = (b_t - self._sigma_t * (g_tot_t - g_ext_t)) - rhs_t
            eps_safe = 1.0e-30 if dt == torch.float64 else 1.0e-12
            rel_res = float(torch.linalg.norm(res_t) / torch.clamp(torch.linalg.norm(rhs_t), min=eps_safe))
            torch.cuda.synchronize()
            return SpectralResult(b_t.cpu().numpy(), g_tot_t.cpu().numpy(), A_t.cpu().numpy(), e_reac, e_int, e_iso, iters, rel_res)

        g_ext = compute_exterior_incoming_field_np(
            self.centers,
            self.radii,
            exterior_charge_positions_A,
            exterior_charge_values_e,
            eps_out=self.epsilon_out,
            kappa=self.kappa,
            coulomb_prefactor=self.coulomb_prefactor,
            p=self.maximum_order,
            harmonic_backend=self.harmonic_backend,
        )
        e_ext_direct = direct_yukawa_energy_np(
            exterior_charge_positions_A,
            exterior_charge_values_e,
            None,
            None,
            eps_out=self.epsilon_out,
            kappa=self.kappa,
            coulomb_prefactor=self.coulomb_prefactor,
        )

        Q_np = np.asarray(Q, dtype=self.np_dtype)
        if Q_np.ndim != 1:
            raise ValueError("exterior charges currently support single-vector solve_charges")
        sigma = self.local_coeffs["sigma_tilde"].astype(self.np_dtype, copy=False)
        tau = self.local_coeffs["tau_tilde"].astype(self.np_dtype, copy=False)
        s_scale = self.local_coeffs["s_scale"].astype(self.np_dtype, copy=False)
        g_ext_c = g_ext.astype(self.np_dtype, copy=False)
        s = Q_np * s_scale
        rhs = s * tau + sigma * g_ext_c
        if self.solver_mode == "lu":
            self._ensure_lu()
            b = linalg.lu_solve(self._scipy_lu, rhs)
            iters = 0
        else:
            cur_it = 0

            def mv_c(v: np.ndarray) -> np.ndarray:
                nonlocal cur_it
                cur_it += 1
                return v - sigma * (self.T_cpu @ v)

            op = LinearOperator((self.M, self.M), matvec=mv_c, dtype=self.np_dtype)
            b, info = gmres(op, rhs, rtol=self.gmres_rtol, atol=0.0, restart=min(50, self.M), maxiter=self.gmres_maxiter)
            if info != 0:
                raise RuntimeError(f"CPU GMRES failed with exterior charges (info={info})")
            iters = cur_it
        g_tot = (self.T_cpu @ b) + g_ext_c
        A_t = g_tot + b - s
        dA_t = (1.0 + sigma) * g_tot
        e_ext_scat = 0.5 * float(np.dot(w_ext * g_ext, b.astype(np.float64)))
        e_reac = 0.5 * float(np.dot(A_t, Q_np)) + e_ext_scat + e_ext_direct
        e_int = 0.5 * float(np.dot(dA_t, Q_np)) + e_ext_scat + e_ext_direct
        e_iso = float(isolated_sphere_reaction_energy_np(Q_np, self.local_coeffs))
        res = (b - sigma * (g_tot - g_ext_c)) - rhs
        eps_safe = 1.0e-30 if self.np_dtype == np.float64 else 1.0e-12
        rel_res = float(np.linalg.norm(res) / max(float(np.linalg.norm(rhs)), eps_safe))
        return SpectralResult(b, g_tot, A_t, e_reac, e_int, e_iso, iters, rel_res)

    def effective_multipole_matrix(self, *, interaction_only: bool = True) -> np.ndarray:
        """Precompute symmetric M x M matrix K_eff such that E = 0.5 * Q^T K_eff Q."""
        self._ensure_lu()
        if self.device == "cuda":
            assert torch is not None
            if interaction_only and self._Keff_int_gpu is not None:
                return self._Keff_int_gpu.cpu().numpy()
            if not interaction_only and self._Keff_reac_gpu is not None:
                return self._Keff_reac_gpu.cpu().numpy()
            rhs_eye = torch.diag(self._tau_t * self._s_scale_t)
            B_mat = torch.linalg.lu_solve(self._torch_lu, self._torch_pivots, rhs_eye)
            G_mat = self.T_gpu @ B_mat
            if interaction_only:
                K = (1.0 + self._sigma_t)[:, None] * G_mat
            else:
                K = G_mat + B_mat - torch.diag(self._s_scale_t)
            K = 0.5 * (K + K.T)
            torch.cuda.synchronize()
            if interaction_only:
                self._Keff_int_gpu = K
            else:
                self._Keff_reac_gpu = K
            return K.cpu().numpy()

        if interaction_only and self._Keff_int_cpu is not None:
            return self._Keff_int_cpu
        if not interaction_only and self._Keff_reac_cpu is not None:
            return self._Keff_reac_cpu
        sigma = self.local_coeffs["sigma_tilde"].astype(self.np_dtype, copy=False)
        tau = self.local_coeffs["tau_tilde"].astype(self.np_dtype, copy=False)
        s_scale = self.local_coeffs["s_scale"].astype(self.np_dtype, copy=False)
        B_mat = linalg.lu_solve(self._scipy_lu, np.diag(tau * s_scale))
        G_mat = self.T_cpu @ B_mat
        if interaction_only:
            K = (1.0 + sigma)[:, None] * G_mat
        else:
            K = G_mat + B_mat - np.diag(s_scale)
        K = 0.5 * (K + K.T)
        if interaction_only:
            self._Keff_int_cpu = K
        else:
            self._Keff_reac_cpu = K
        return K

    def energies_from_multipoles(
        self,
        Q_tilde: np.ndarray | "torch.Tensor",
        *,
        interaction_only: bool = True,
    ) -> np.ndarray | float:
        """Evaluate E = 0.5 * Q^T K_eff Q in O(M^2) per vector (batched BLAS-3 GEMM)."""
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            if (interaction_only and self._Keff_int_gpu is None) or (
                not interaction_only and self._Keff_reac_gpu is None
            ):
                self.effective_multipole_matrix(interaction_only=interaction_only)
            K = self._Keff_int_gpu if interaction_only else self._Keff_reac_gpu
            Q_t = torch.as_tensor(Q_tilde, device="cuda", dtype=self.torch_dtype)
            if Q_t.ndim == 1:
                return 0.5 * float(torch.dot(Q_t, K @ Q_t))
            E_t = 0.5 * torch.sum((Q_t @ K) * Q_t, dim=1)
            torch.cuda.synchronize()
            return E_t.cpu().numpy()

        K = self.effective_multipole_matrix(interaction_only=interaction_only)
        Q = np.asarray(Q_tilde, dtype=self.np_dtype)
        if Q.ndim == 1:
            return 0.5 * float(Q @ (K @ Q))
        return 0.5 * np.sum((Q @ K) * Q, axis=1)

    def fixed_site_quadratic_matrix(
        self,
        charge_positions_A: np.ndarray,
        charge_sphere_indices: np.ndarray,
        *,
        interaction_only: bool = True,
    ) -> np.ndarray:
        """Build Nq x Nq matrix K_site such that E(q) = q^T K_site q."""
        pos = np.asarray(charge_positions_A, dtype=np.float64)
        lab = np.asarray(charge_sphere_indices, dtype=np.int64)
        Nq = pos.shape[0]
        U = compute_multipole_moments_np(
            self.centers, self.radii, pos, np.eye(Nq, dtype=np.float64), lab, self.maximum_order,
            dtype=self.np_dtype, harmonic_backend=self.harmonic_backend,
        )
        K_eff = self.effective_multipole_matrix(interaction_only=interaction_only)
        K_site = 0.5 * (U @ K_eff @ U.T)
        return 0.5 * (K_site + K_site.T)

    def energies_from_fixed_sites(
        self,
        K_site: np.ndarray | "torch.Tensor",
        charge_values_e: np.ndarray | "torch.Tensor",
    ) -> np.ndarray | float:
        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            K_t = torch.as_tensor(K_site, device="cuda", dtype=self.torch_dtype)
            q_t = torch.as_tensor(charge_values_e, device="cuda", dtype=self.torch_dtype)
            if q_t.ndim == 1:
                return float(torch.dot(q_t, K_t @ q_t))
            E_t = torch.sum((q_t @ K_t) * q_t, dim=1)
            torch.cuda.synchronize()
            return E_t.cpu().numpy()
        K = np.asarray(K_site, dtype=self.np_dtype)
        q = np.asarray(charge_values_e, dtype=self.np_dtype)
        if q.ndim == 1:
            return float(q @ (K @ q))
        return np.sum((q @ K) * q, axis=1)

    def solve_two_cluster_binding(
        self,
        charge_positions_A: np.ndarray,
        charge_values_e: np.ndarray,
        charge_sphere_indices: np.ndarray,
        cluster_mask_A: np.ndarray,
        *,
        use_preconditioner: bool = True,
        rtol: float | None = None,
        exterior_positions_A: np.ndarray | None = None,
        exterior_charges_A: np.ndarray | None = None,
        exterior_positions_B: np.ndarray | None = None,
        exterior_charges_B: np.ndarray | None = None,
    ) -> TwoClusterBindingResult:
        """Numerically stable two-cluster binding energy Delta E_AB (chat pages 16-18).

        Optionally includes exterior solvent point charges belonging to cluster A and/or B
        via the exact spherical-harmonic addition theorem (ZERO extra spheres, ZERO cancellation!).
        """
        if self.cutoff_distance_A is not None:
            raise RuntimeError("solve_two_cluster_binding currently expects dense T")
        mask_spheres = np.asarray(cluster_mask_A, dtype=bool)
        if mask_spheres.shape != (self.N,):
            raise ValueError("cluster_mask_A must have length N")
        mask_A = np.repeat(mask_spheres, self.L)
        mask_B = ~mask_A
        if not np.any(mask_A) or not np.any(mask_B):
            raise ValueError("both clusters A and B must contain at least one sphere")

        has_ext = (
            (exterior_positions_A is not None and exterior_charges_A is not None and len(exterior_charges_A) > 0)
            or (exterior_positions_B is not None and exterior_charges_B is not None and len(exterior_charges_B) > 0)
        )
        w_ext = self.local_coeffs["w_ext"]
        tol = _default_gmres_rtol(self.dtype_name, rtol)
        Q = self.compute_multipole_moments(charge_positions_A, charge_values_e, charge_sphere_indices)

        if self.device == "cuda":
            assert torch is not None and self.torch_dtype is not None
            dt = self.torch_dtype
            Q_t = Q[None, :] if Q.ndim == 1 else Q
            single = Q.ndim == 1
            idx_A = torch.as_tensor(np.flatnonzero(mask_A), device="cuda", dtype=torch.int64)
            idx_B = torch.as_tensor(np.flatnonzero(mask_B), device="cuda", dtype=torch.int64)
            T = self.T_gpu
            sigma = self._sigma_t
            tau = self._tau_t
            s_scale = self._s_scale_t

            T_AA = T[idx_A][:, idx_A]
            T_BB = T[idx_B][:, idx_B]
            T_intra = torch.zeros_like(T)
            T_intra[idx_A[:, None], idx_A[None, :]] = T_AA
            T_intra[idx_B[:, None], idx_B[None, :]] = T_BB
            T_inter = T - T_intra

            A_AA = torch.eye(idx_A.numel(), device="cuda", dtype=dt) - sigma[idx_A, None] * T_AA
            A_BB = torch.eye(idx_B.numel(), device="cuda", dtype=dt) - sigma[idx_B, None] * T_BB
            lu_AA, piv_AA = torch.linalg.lu_factor(A_AA)
            lu_BB, piv_BB = torch.linalg.lu_factor(A_BB)
            A_full = torch.eye(self.M, device="cuda", dtype=dt) - sigma[:, None] * T

            rhs0 = (Q_t * s_scale[None, :]) * tau[None, :]
            if has_ext:
                sph_A = np.flatnonzero(mask_spheres)
                sph_B = np.flatnonzero(~mask_spheres)
                g_self_t = torch.zeros(self.M, device="cuda", dtype=dt)
                g_cross_t = torch.zeros(self.M, device="cuda", dtype=dt)
                e_ext_direct_cross = 0.0
                if exterior_positions_A is not None and exterior_charges_A is not None and len(exterior_charges_A) > 0:
                    g_self_t = g_self_t + compute_exterior_incoming_field_torch(
                        self.centers, self.radii, exterior_positions_A, exterior_charges_A,
                        eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                        p=self.maximum_order, device="cuda", dtype=dt, sphere_indices=sph_A,
                        harmonic_backend=self.harmonic_backend,
                    )
                    g_cross_t = g_cross_t + compute_exterior_incoming_field_torch(
                        self.centers, self.radii, exterior_positions_A, exterior_charges_A,
                        eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                        p=self.maximum_order, device="cuda", dtype=dt, sphere_indices=sph_B,
                        harmonic_backend=self.harmonic_backend,
                    )
                if exterior_positions_B is not None and exterior_charges_B is not None and len(exterior_charges_B) > 0:
                    g_self_t = g_self_t + compute_exterior_incoming_field_torch(
                        self.centers, self.radii, exterior_positions_B, exterior_charges_B,
                        eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                        p=self.maximum_order, device="cuda", dtype=dt, sphere_indices=sph_B,
                        harmonic_backend=self.harmonic_backend,
                    )
                    g_cross_t = g_cross_t + compute_exterior_incoming_field_torch(
                        self.centers, self.radii, exterior_positions_B, exterior_charges_B,
                        eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                        p=self.maximum_order, device="cuda", dtype=dt, sphere_indices=sph_A,
                        harmonic_backend=self.harmonic_backend,
                    )
                if (
                    exterior_positions_A is not None and exterior_charges_A is not None and len(exterior_charges_A) > 0
                    and exterior_positions_B is not None and exterior_charges_B is not None and len(exterior_charges_B) > 0
                ):
                    e_ext_direct_cross = direct_yukawa_energy_torch(
                        exterior_positions_A, exterior_charges_A,
                        exterior_positions_B, exterior_charges_B,
                        eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                        device="cuda", dtype=dt,
                    )
                g_tot_t = g_self_t + g_cross_t
                w_ext_t = torch.as_tensor(w_ext, device="cuda", dtype=dt)
                rhs0 = rhs0 + (sigma * g_self_t)[None, :]
            b0 = torch.zeros_like(rhs0)
            b0[:, idx_A] = torch.linalg.lu_solve(lu_AA, piv_AA, rhs0[:, idx_A].T).T
            b0[:, idx_B] = torch.linalg.lu_solve(lu_BB, piv_BB, rhs0[:, idx_B].T).T

            Tib0 = (T_inter @ b0.T).T
            if has_ext:
                Tib0 = Tib0 + g_cross_t[None, :]
            rhs_delta = sigma[None, :] * Tib0

            def precond(v: "torch.Tensor") -> "torch.Tensor":
                out = torch.empty_like(v)
                out[idx_A] = torch.linalg.lu_solve(lu_AA, piv_AA, v[idx_A, None])[:, 0]
                out[idx_B] = torch.linalg.lu_solve(lu_BB, piv_BB, v[idx_B, None])[:, 0]
                return out

            mv = lambda v: A_full @ v
            db_list = []
            max_it = 0
            for bi in range(Q_t.shape[0]):
                db_i, it_i = gmres_torch_single(
                    mv,
                    rhs_delta[bi],
                    precond_fn=precond if use_preconditioner else None,
                    rtol=tol,
                    maxiter=self.gmres_maxiter,
                )
                db_list.append(db_i)
                max_it = max(max_it, it_i)
            db = torch.stack(db_list, dim=0)
            dg = Tib0 + (T @ db.T).T
            dA = (1.0 + sigma[None, :]) * dg
            dE = 0.5 * torch.sum(dA * Q_t, dim=1)
            if has_ext:
                dE_ext_scat = 0.5 * torch.sum((w_ext_t * g_cross_t)[None, :] * b0 + (w_ext_t * g_tot_t)[None, :] * db, dim=1)
                dE = dE + dE_ext_scat + float(e_ext_direct_cross)
            torch.cuda.synchronize()
            dE_np = dE.cpu().numpy()
            db_np, dg_np, dA_np = db.cpu().numpy(), dg.cpu().numpy(), dA.cpu().numpy()
            if single:
                return TwoClusterBindingResult(float(dE_np[0]), db_np[0], dg_np[0], dA_np[0], max_it)
            return TwoClusterBindingResult(dE_np, db_np, dg_np, dA_np, max_it)

        single = Q.ndim == 1
        Q_mat = Q[None, :] if single else Q
        g_ext_self = np.zeros(self.M, dtype=np.float64)
        g_ext_cross = np.zeros(self.M, dtype=np.float64)
        e_ext_direct_cross = 0.0
        if has_ext:
            sph_A = np.flatnonzero(mask_spheres)
            sph_B = np.flatnonzero(~mask_spheres)
            if exterior_positions_A is not None and exterior_charges_A is not None and len(exterior_charges_A) > 0:
                g_ext_self += compute_exterior_incoming_field_np(
                    self.centers, self.radii, exterior_positions_A, exterior_charges_A,
                    eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                    p=self.maximum_order, sphere_indices=sph_A, harmonic_backend=self.harmonic_backend,
                )
                g_ext_cross += compute_exterior_incoming_field_np(
                    self.centers, self.radii, exterior_positions_A, exterior_charges_A,
                    eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                    p=self.maximum_order, sphere_indices=sph_B, harmonic_backend=self.harmonic_backend,
                )
            if exterior_positions_B is not None and exterior_charges_B is not None and len(exterior_charges_B) > 0:
                g_ext_self += compute_exterior_incoming_field_np(
                    self.centers, self.radii, exterior_positions_B, exterior_charges_B,
                    eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                    p=self.maximum_order, sphere_indices=sph_B, harmonic_backend=self.harmonic_backend,
                )
                g_ext_cross += compute_exterior_incoming_field_np(
                    self.centers, self.radii, exterior_positions_B, exterior_charges_B,
                    eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                    p=self.maximum_order, sphere_indices=sph_A, harmonic_backend=self.harmonic_backend,
                )
            if (
                exterior_positions_A is not None and exterior_charges_A is not None and len(exterior_charges_A) > 0
                and exterior_positions_B is not None and exterior_charges_B is not None and len(exterior_charges_B) > 0
            ):
                e_ext_direct_cross = direct_yukawa_energy_np(
                    exterior_positions_A, exterior_charges_A,
                    exterior_positions_B, exterior_charges_B,
                    eps_out=self.epsilon_out, kappa=self.kappa, coulomb_prefactor=self.coulomb_prefactor,
                )
        g_ext_tot = g_ext_self + g_ext_cross
        T = self.T_cpu
        sigma = self.local_coeffs["sigma_tilde"].astype(self.np_dtype, copy=False)
        tau = self.local_coeffs["tau_tilde"].astype(self.np_dtype, copy=False)
        s_scale = self.local_coeffs["s_scale"].astype(self.np_dtype, copy=False)

        T_intra = np.zeros_like(T)
        T_intra[np.ix_(mask_A, mask_A)] = T[np.ix_(mask_A, mask_A)]
        T_intra[np.ix_(mask_B, mask_B)] = T[np.ix_(mask_B, mask_B)]
        T_inter = T - T_intra

        A_AA = np.eye(int(np.sum(mask_A)), dtype=self.np_dtype) - sigma[mask_A, None] * T[np.ix_(mask_A, mask_A)]
        A_BB = np.eye(int(np.sum(mask_B)), dtype=self.np_dtype) - sigma[mask_B, None] * T[np.ix_(mask_B, mask_B)]
        lu_AA = linalg.lu_factor(A_AA)
        lu_BB = linalg.lu_factor(A_BB)

        rhs0 = (Q_mat * s_scale[None, :]) * tau[None, :]
        if has_ext:
            rhs0 = rhs0 + (sigma * g_ext_self.astype(self.np_dtype, copy=False))[None, :]
        b0 = np.zeros_like(rhs0)
        b0[:, mask_A] = linalg.lu_solve(lu_AA, rhs0[:, mask_A].T).T
        b0[:, mask_B] = linalg.lu_solve(lu_BB, rhs0[:, mask_B].T).T

        Tib0 = (T_inter @ b0.T).T
        if has_ext:
            Tib0 = Tib0 + g_ext_cross.astype(self.np_dtype, copy=False)[None, :]
        rhs_delta = sigma[None, :] * Tib0

        M_prec = None
        if use_preconditioner:
            def precond_cpu(v: np.ndarray) -> np.ndarray:
                out = np.empty_like(v)
                out[mask_A] = linalg.lu_solve(lu_AA, v[mask_A])
                out[mask_B] = linalg.lu_solve(lu_BB, v[mask_B])
                return out

            M_prec = LinearOperator((self.M, self.M), matvec=precond_cpu, dtype=self.np_dtype)

        db = np.empty_like(rhs_delta)
        max_it = 0

        def mv_cpu(v: np.ndarray) -> np.ndarray:
            nonlocal cur_it
            cur_it += 1
            return v - sigma * (T @ v)

        op = LinearOperator((self.M, self.M), matvec=mv_cpu, dtype=self.np_dtype)
        for bi in range(Q_mat.shape[0]):
            cur_it = 0
            db_i, info = gmres(
                op,
                rhs_delta[bi],
                M=M_prec,
                rtol=tol,
                atol=0.0,
                restart=min(50, self.M),
                maxiter=self.gmres_maxiter,
            )
            if info != 0:
                raise RuntimeError(f"Two-cluster GMRES failed (info={info})")
            db[bi] = db_i
            max_it = max(max_it, cur_it)

        dg = Tib0 + (T @ db.T).T
        dA = (1.0 + sigma[None, :]) * dg
        dE = 0.5 * np.sum(dA * Q_mat, axis=1)
        if has_ext:
            dE_ext_scat = 0.5 * np.sum(
                (w_ext * g_ext_cross)[None, :] * b0.astype(np.float64)
                + (w_ext * g_ext_tot)[None, :] * db.astype(np.float64),
                axis=1,
            )
            dE = dE.astype(np.float64) + dE_ext_scat + float(e_ext_direct_cross)
        if single:
            return TwoClusterBindingResult(float(dE[0]), db[0], dg[0], dA[0], max_it)
        return TwoClusterBindingResult(dE, db, dg, dA, max_it)


def solve_geometry_batch(
    centers_batch_A: np.ndarray,
    radii_A: np.ndarray,
    eps_in: np.ndarray,
    charge_positions_batch_A: np.ndarray,
    charge_values_batch_e: np.ndarray,
    charge_sphere_indices: np.ndarray,
    *,
    epsilon_out: float,
    kappa_A_inverse: float,
    coulomb_prefactor_kJ_mol_A_e2: float,
    maximum_order: int = 4,
    device: str = "auto",
    dtype: str = "float64",
    solver: str = "auto",
    gmres_rtol: float | None = None,
    gmres_maxiter: int = 60,
    gaunt_mode: str = "auto",
    harmonic_backend: str = DEFAULT_HARMONIC_BACKEND,
    max_chunk_bytes: int = 600_000_000,
) -> BatchedGeometryResult:
    """Solve B independent sphere geometries simultaneously on CPU or CUDA GPU (float64 or float32)."""
    backend = _validate_harmonic_backend(harmonic_backend)
    dtype_name, np_dtype, torch_dtype = _resolve_dtype(dtype)
    tol = _default_gmres_rtol(dtype_name, gmres_rtol)
    elem_bytes = 8 if dtype_name == "float64" else 4

    centers_b = np.asarray(centers_batch_A, dtype=np.float64)
    pos_b = np.asarray(charge_positions_batch_A, dtype=np.float64)
    q_b = np.asarray(charge_values_batch_e, dtype=np.float64)
    radii = np.asarray(radii_A, dtype=np.float64)
    ein = np.asarray(eps_in, dtype=np.float64)
    labels = np.asarray(charge_sphere_indices, dtype=np.int64)

    if centers_b.ndim != 3 or centers_b.shape[2] != 3:
        raise ValueError("centers_batch_A must have shape (B, N, 3)")
    B, N, _ = centers_b.shape
    p = int(maximum_order)
    L = (p + 1) ** 2
    M = N * L

    dev = _resolve_device(device, M * B, auto_cuda_min_size=512)
    req_solver = str(solver).lower()
    if req_solver == "auto":
        mode = "gmres" if M > 450 else "lu"
    elif req_solver in {"lu", "gmres"}:
        mode = req_solver
    else:
        raise ValueError("solver must be 'auto', 'lu', or 'gmres'")

    gaunt = get_real_gaunt_table(p)
    loc = local_scattering_coefficients(radii, ein, epsilon_out, kappa_A_inverse, coulomb_prefactor_kJ_mol_A_e2, p)

    if torch is None:
        E_reac = np.empty(B, dtype=np.float64)
        E_int = np.empty(B, dtype=np.float64)
        E_iso = np.empty(B, dtype=np.float64)
        b_all = np.empty((B, M), dtype=np_dtype)
        g_all = np.empty((B, M), dtype=np_dtype)
        max_it = 0
        for bi in range(B):
            spheres = [DielectricSphere(tuple(centers_b[bi, j]), float(radii[j]), float(ein[j])) for j in range(N)]
            s = MultiSphereDHSolver(
                spheres,
                epsilon_out=epsilon_out,
                kappa_A_inverse=kappa_A_inverse,
                coulomb_prefactor_kJ_mol_A_e2=coulomb_prefactor_kJ_mol_A_e2,
                maximum_order=p,
                device="cpu",
                dtype=dtype_name,
                solver=mode,
                gmres_rtol=tol,
                gmres_maxiter=gmres_maxiter,
                harmonic_backend=backend,
            )
            res = s.solve_charges(pos_b[bi], q_b[bi], labels)
            E_reac[bi] = float(res.reaction_energy_kJ_mol)
            E_int[bi] = float(res.interaction_energy_kJ_mol)
            E_iso[bi] = float(res.isolated_energy_kJ_mol)
            b_all[bi] = res.b_tilde
            g_all[bi] = res.g_tilde
            max_it = max(max_it, res.iterations)
        return BatchedGeometryResult(E_reac, E_int, E_iso, b_all, g_all, max_it)

    assert torch_dtype is not None
    mat_factor = 2 if mode == "gmres" else 3
    bytes_per_sys = max(mat_factor * M * M * elem_bytes, 1)
    chunk_B = max(1, min(B, int(max_chunk_bytes // bytes_per_sys)))

    radii_t = torch.as_tensor(radii, device=dev, dtype=torch_dtype)
    labels_t = torch.as_tensor(labels, device=dev, dtype=torch.int64)
    row_fac_t = torch.as_tensor(loc["row_fac"], device=dev, dtype=torch_dtype)
    col_fac_t = torch.as_tensor(loc["col_fac"], device=dev, dtype=torch_dtype)
    sigma_t = torch.as_tensor(loc["sigma_tilde"], device=dev, dtype=torch_dtype)
    tau_t = torch.as_tensor(loc["tau_tilde"], device=dev, dtype=torch_dtype)
    s_scale_t = torch.as_tensor(loc["s_scale"], device=dev, dtype=torch_dtype)
    iso_w_t = 0.5 * (tau_t - 1.0) * s_scale_t
    eye_M = torch.eye(M, device=dev, dtype=torch_dtype)[None, :, :] if mode == "lu" else None

    E_reac_out = np.empty(B, dtype=np.float64)
    E_int_out = np.empty(B, dtype=np.float64)
    E_iso_out = np.empty(B, dtype=np.float64)
    b_out = np.empty((B, M), dtype=np_dtype)
    g_out = np.empty((B, M), dtype=np_dtype)
    max_iters = 0

    for start in range(0, B, chunk_B):
        end = min(B, start + chunk_B)
        c_chunk = torch.as_tensor(centers_b[start:end], device=dev, dtype=torch_dtype)
        p_chunk = torch.as_tensor(pos_b[start:end], device=dev, dtype=torch_dtype)
        q_chunk = torch.as_tensor(q_b[start:end], device=dev, dtype=torch_dtype)

        Q_t = compute_multipole_moments_torch(
            c_chunk, radii_t, p_chunk, q_chunk, labels_t, p, harmonic_backend=backend
        )
        T_t = assemble_translation_matrix_torch(
            c_chunk, row_fac_t, col_fac_t, kappa_A_inverse, gaunt,
            gaunt_mode=gaunt_mode, harmonic_backend=backend,
        )
        s_t = Q_t * s_scale_t[None, :]
        rhs_t = s_t * tau_t[None, :]

        if mode == "lu":
            assert eye_M is not None
            A_t = eye_M - sigma_t[None, :, None] * T_t
            lu_t, piv_t = torch.linalg.lu_factor(A_t)
            b_t = torch.linalg.lu_solve(lu_t, piv_t, rhs_t[:, :, None])[:, :, 0]
            it_c = 0
        else:
            b_t, it_c = gmres_torch_batched(T_t, rhs_t, sigma=sigma_t, rtol=tol, maxiter=gmres_maxiter)
            max_iters = max(max_iters, it_c)

        g_t = torch.bmm(T_t, b_t[:, :, None])[:, :, 0]
        A_int_t = g_t + b_t - s_t
        dA_t = (1.0 + sigma_t[None, :]) * g_t
        Er_t = 0.5 * torch.sum(A_int_t * Q_t, dim=1)
        Ei_t = 0.5 * torch.sum(dA_t * Q_t, dim=1)
        E0_t = torch.sum((Q_t * Q_t) * iso_w_t[None, :], dim=1)

        if dev == "cuda":
            torch.cuda.synchronize()
        E_reac_out[start:end] = Er_t.cpu().numpy()
        E_int_out[start:end] = Ei_t.cpu().numpy()
        E_iso_out[start:end] = E0_t.cpu().numpy()
        b_out[start:end] = b_t.cpu().numpy()
        g_out[start:end] = g_t.cpu().numpy()

    return BatchedGeometryResult(E_reac_out, E_int_out, E_iso_out, b_out, g_out, max_iters)
