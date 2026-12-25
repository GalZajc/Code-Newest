from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse, special

try:
    import torch
except ImportError:
    torch = None

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        return _wrap


FOUR_PI = 4.0 * math.pi
DEFAULT_HARMONIC_BACKEND = "cartesian"
_GAUNT_CACHE: dict[int, "RealGauntTable"] = {}
_YLM_TORCH_CACHE: dict[tuple[int, str, str], dict[str, "torch.Tensor"]] = {}
_SOLID_NP_CACHE: dict[int, dict[str, np.ndarray]] = {}


def _double_factorial_log(n: int) -> float:
    """Compute ln(n!!) for n >= -1, with (-1)!! = 0!! = 1."""
    if n <= 1:
        return 0.0
    total = 0.0
    k = int(n)
    while k > 1:
        total += math.log(k)
        k -= 2
    return total


def harmonic_index_pairs(p: int) -> list[tuple[int, int]]:
    if int(p) < 0:
        raise ValueError("maximum_order p must be nonnegative")
    return [(l, m) for l in range(int(p) + 1) for m in range(-l, l + 1)]


def real_spherical_harmonics_np(directions: np.ndarray, p: int) -> np.ndarray:
    """Orthonormal real spherical harmonics on CPU (NumPy/SciPy).

    Convention (matches Code-New):
      m = 0:  Re(Y_l^0)
      m > 0:  sqrt(2) * (-1)^m * Re(Y_l^m)
      m < 0:  sqrt(2) * (-1)^m * Im(Y_l^{|m|})
    Cost: O(N_pts * (p+1)^2).
    """
    d = np.asarray(directions, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("directions must have shape (N, 3)")
    norm = np.linalg.norm(d, axis=1)
    safe = np.maximum(norm[:, None], 1.0e-30)
    unit = np.where(norm[:, None] > 1.0e-15, d / safe, np.array([0.0, 0.0, 1.0]))
    polar = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    azimuth = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2.0 * math.pi)

    p = int(p)
    L = (p + 1) ** 2
    out = np.empty((d.shape[0], L), dtype=np.float64)
    all_y = special.sph_harm_y_all(p, p, polar, azimuth)
    col = 0
    s2 = math.sqrt(2.0)
    for l in range(p + 1):
        for m in range(-l, l + 1):
            y = all_y[l, abs(m)]
            if m == 0:
                out[:, col] = y.real
            elif m > 0:
                out[:, col] = s2 * ((-1.0) ** m) * y.real
            else:
                out[:, col] = s2 * ((-1.0) ** m) * y.imag
            col += 1
    return out


def _get_solid_np_tables(p: int) -> dict[str, np.ndarray]:
    p = int(p)
    if p in _SOLID_NP_CACHE:
        return _SOLID_NP_CACHE[p]
    q_diag = np.empty(p + 1, dtype=np.float64)
    q_diag[0] = 1.0 / math.sqrt(2.0)
    for m in range(1, p + 1):
        q_diag[m] = q_diag[m - 1] * math.sqrt((2.0 * m + 1.0) / (2.0 * m))
    sqrt_sub = np.array([math.sqrt(2.0 * l + 1.0) for l in range(1, p + 1)], dtype=np.float64)
    # Flattened triangular c1, c2 for l = 2..p, m = 0..l-2 (indexed by l*(l+1)//2 + m)
    tri_sz = (p + 1) * (p + 2) // 2
    c1 = np.zeros(tri_sz, dtype=np.float64)
    c2 = np.zeros(tri_sz, dtype=np.float64)
    for l in range(2, p + 1):
        base = l * (l + 1) // 2
        for m in range(l - 1):
            c1[base + m] = math.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            c2[base + m] = math.sqrt(
                ((2.0 * l + 1.0) * ((l - 1) ** 2 - m * m)) / ((2.0 * l - 3.0) * (l * l - m * m))
            )
    tab = {
        "q_diag": q_diag,
        "sqrt_sub": sqrt_sub,
        "c1": c1,
        "c2": c2,
    }
    _SOLID_NP_CACHE[p] = tab
    return tab


@njit(cache=True)
def _real_solid_harmonics_numba(
    pts: np.ndarray,
    p: int,
    q_diag: np.ndarray,
    sqrt_sub: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
) -> np.ndarray:
    N = pts.shape[0]
    L = (p + 1) * (p + 1)
    out = np.empty((N, L), dtype=np.float64)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        val0 = q_diag[0] * inv_sqrt_2pi
        for i in range(N):
            out[i, 0] = val0
        return out

    tri_sz = (p + 1) * (p + 2) // 2
    Q_buf = np.empty(tri_sz, dtype=np.float64)
    C_buf = np.empty(p + 1, dtype=np.float64)
    S_buf = np.empty(p + 1, dtype=np.float64)

    for i in range(N):
        x = pts[i, 0]
        y = pts[i, 1]
        z = pts[i, 2]
        r2 = x * x + y * y + z * z

        # Azimuthal polynomials C_m = rho^m cos(m phi), S_m = rho^m sin(m phi)
        C_buf[0] = inv_sqrt_2pi
        S_buf[0] = 0.0
        cm = 1.0
        sm = 0.0
        for m in range(1, p + 1):
            cm_n = x * cm - y * sm
            sm_n = y * cm + x * sm
            cm = cm_n
            sm = sm_n
            C_buf[m] = cm * inv_sqrt_pi
            S_buf[m] = sm * inv_sqrt_pi

        # Diagonal & subdiagonal entries in triangular Q_l^m buffer
        Q_buf[0] = q_diag[0]
        for l in range(1, p + 1):
            base = l * (l + 1) // 2
            Q_buf[base + l] = q_diag[l]
            Q_buf[base + l - 1] = sqrt_sub[l - 1] * z * q_diag[l - 1]

        # Interior recurrence l = 2..p, m = 0..l-2
        for l in range(2, p + 1):
            base = l * (l + 1) // 2
            b1 = (l - 1) * l // 2
            b2 = (l - 2) * (l - 1) // 2
            for m in range(l - 1):
                Q_buf[base + m] = c1[base + m] * z * Q_buf[b1 + m] - c2[base + m] * r2 * Q_buf[b2 + m]

        # Assemble real solid harmonics in (l, m = -l..l) order
        col = 0
        for l in range(p + 1):
            base = l * (l + 1) // 2
            for m in range(-l, 0):
                out[i, col] = Q_buf[base - m] * S_buf[-m]
                col += 1
            out[i, col] = Q_buf[base] * C_buf[0]
            col += 1
            for m in range(1, l + 1):
                out[i, col] = Q_buf[base + m] * C_buf[m]
                col += 1
    return out


def real_solid_harmonics_np(scaled_positions: np.ndarray, p: int) -> np.ndarray:
    """Exact polynomial real regular solid harmonics R_{lm}(u) = ||u||^l * Y_{lm}(u / ||u||) on CPU.

    Pure Cartesian polynomials (ZERO sqrt, ZERO acos/atan2/sin/cos). Uses Numba JIT when
    installed, with a fast vectorized NumPy fallback.
    """
    pts = np.ascontiguousarray(scaled_positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("scaled_positions must have shape (N, 3)")
    p = int(p)
    tab = _get_solid_np_tables(p)
    if _HAS_NUMBA:
        return _real_solid_harmonics_numba(pts, p, tab["q_diag"], tab["sqrt_sub"], tab["c1"], tab["c2"])

    # Pure vectorized NumPy fallback
    N = pts.shape[0]
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        return np.full((N, 1), tab["q_diag"][0] * inv_sqrt_2pi, dtype=np.float64)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r2 = x * x + y * y + z * z
    Phi_rho = np.empty((N, 2 * p + 1), dtype=np.float64)
    Phi_rho[:, p] = inv_sqrt_2pi
    cm = np.ones(N, dtype=np.float64)
    sm = np.zeros(N, dtype=np.float64)
    for m in range(1, p + 1):
        cm_n = x * cm - y * sm
        sm_n = y * cm + x * sm
        cm, sm = cm_n, sm_n
        Phi_rho[:, p + m] = cm * inv_sqrt_pi
        Phi_rho[:, p - m] = sm * inv_sqrt_pi

    Q_rows = [
        np.full((N, 1), tab["q_diag"][0], dtype=np.float64),
        np.column_stack((tab["sqrt_sub"][0] * z * tab["q_diag"][0], np.full(N, tab["q_diag"][1], dtype=np.float64))),
    ]
    z_col = z[:, None]
    r2_col = r2[:, None]
    for l in range(2, p + 1):
        base = l * (l + 1) // 2
        c1_l = tab["c1"][base : base + l - 1][None, :]
        c2_l = tab["c2"][base : base + l - 1][None, :]
        interior = c1_l * z_col * Q_rows[l - 1][:, : l - 1] - c2_l * r2_col * Q_rows[l - 2]
        sub = (tab["sqrt_sub"][l - 1] * z * tab["q_diag"][l - 1])[:, None]
        diag = np.full((N, 1), tab["q_diag"][l], dtype=np.float64)
        Q_rows.append(np.concatenate((interior, sub, diag), axis=1))
    Q_tri = np.concatenate(Q_rows, axis=1)
    tri_idx = [l * (l + 1) // 2 + abs(m) for l in range(p + 1) for m in range(-l, l + 1)]
    phi_idx = [p + m for l in range(p + 1) for m in range(-l, l + 1)]
    return Q_tri[:, tri_idx] * Phi_rho[:, phi_idx]


def real_spherical_harmonics_cartesian_np(directions: np.ndarray, p: int) -> np.ndarray:
    """Orthonormal real spherical harmonics on CPU via unit-vector Cartesian polynomials."""
    d = np.asarray(directions, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("directions must have shape (N, 3)")
    norm = np.linalg.norm(d, axis=1)
    safe = np.maximum(norm[:, None], 1.0e-30)
    unit = np.where(norm[:, None] > 1.0e-15, d / safe, np.array([0.0, 0.0, 1.0]))
    return real_solid_harmonics_np(unit, int(p))


def _get_ylm_torch_tables(p: int, device: "torch.device", dtype: "torch.dtype") -> dict[str, "torch.Tensor"]:
    """Precompute recurrence coefficients & index tables for O(p)-launch vectorized Y_lm."""
    assert torch is not None
    key = (int(p), str(device), str(dtype))
    if key in _YLM_TORCH_CACHE:
        return _YLM_TORCH_CACHE[key]

    p = int(p)
    m_vals = torch.arange(1, p + 1, device=device, dtype=dtype)
    sqrt_m_ratio = torch.tensor(
        [math.sqrt((2.0 * m + 1.0) / (2.0 * m)) for m in range(1, p + 1)],
        device=device,
        dtype=dtype,
    )
    sqrt_subdiag = torch.tensor(
        [math.sqrt(2.0 * l + 1.0) for l in range(1, p + 1)],
        device=device,
        dtype=dtype,
    )
    # Recurrence coefficients for l = 2..p, vectorized over m = 0..l-2
    c1_list: list[torch.Tensor] = []
    c2_list: list[torch.Tensor] = []
    for l in range(2, p + 1):
        c1_l = [math.sqrt((4.0 * l * l - 1.0) / (l * l - m * m)) for m in range(l - 1)]
        c2_l = [
            math.sqrt(
                ((2.0 * l + 1.0) * ((l - 1) ** 2 - m * m))
                / ((2.0 * l - 3.0) * (l * l - m * m))
            )
            for m in range(l - 1)
        ]
        c1_list.append(torch.tensor(c1_l, device=device, dtype=dtype))
        c2_list.append(torch.tensor(c2_l, device=device, dtype=dtype))

    # Map each of the L = (p+1)^2 real harmonics (l, m) -> (tri_idx, phi_idx)
    # where P_tri stores P_l^{|m|} packed by l=0..p, m=0..l (offset l*(l+1)//2 + |m|)
    # and Phi stores [sin(p*phi), ..., sin(1*phi), 1/sqrt(2*pi), cos(1*phi), ..., cos(p*phi)]
    # at index p + m (with sin/cos already divided by sqrt(pi)).
    tri_idx = []
    phi_idx = []
    for l in range(p + 1):
        tri_base = l * (l + 1) // 2
        for m in range(-l, l + 1):
            tri_idx.append(tri_base + abs(m))
            phi_idx.append(p + m)

    q00 = torch.full((1,), 1.0 / math.sqrt(2.0), device=device, dtype=dtype)
    q_diag_1d = torch.cumprod(torch.cat((q00, sqrt_m_ratio), dim=0), dim=0)

    table = {
        "m_vals": m_vals,
        "sqrt_m_ratio": sqrt_m_ratio,
        "sqrt_subdiag": sqrt_subdiag,
        "q_diag_1d": q_diag_1d,
        "c1_list": c1_list,
        "c2_list": c2_list,
        "tri_idx": torch.tensor(tri_idx, device=device, dtype=torch.int64),
        "phi_idx": torch.tensor(phi_idx, device=device, dtype=torch.int64),
    }
    _YLM_TORCH_CACHE[key] = table
    return table


def real_spherical_harmonics_torch(directions: "torch.Tensor", p: int) -> "torch.Tensor":
    """Vectorized-over-m orthonormal real spherical harmonics in PyTorch (float64 or float32).

    Uses ONLY O(p) kernel launches instead of O(p^2), computing all m = 0..l simultaneously
    at each degree l and finishing with a single vectorized gather-multiply!
    """
    assert torch is not None
    device = directions.device
    dtype = directions.dtype
    eps_zero = 1.0e-12 if dtype == torch.float64 else 1.0e-6
    eps_safe = 1.0e-30 if dtype == torch.float64 else 1.0e-12

    norm = torch.linalg.norm(directions, dim=1)
    unit = directions / torch.clamp(norm, min=eps_safe)[:, None]
    zero_mask = norm <= eps_zero
    if torch.any(zero_mask):
        unit = unit.clone()
        unit[zero_mask] = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)

    x, y, z = unit[:, 0], unit[:, 1], torch.clamp(unit[:, 2], -1.0, 1.0)
    s = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    phi = torch.atan2(y, x)

    p = int(p)
    N = directions.shape[0]
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        return torch.full((N, 1), (1.0 / math.sqrt(2.0)) * inv_sqrt_2pi, device=device, dtype=dtype)

    tab = _get_ylm_torch_tables(p, device, dtype)

    # 1. All azimuthal factors Phi of shape (N, 2p + 1) in ONE shot:
    #    cols 0..p-1: sin((p..1)*phi)/sqrt(pi), col p: 1/sqrt(2*pi), cols p+1..2p: cos((1..p)*phi)/sqrt(pi)
    angles = phi[:, None] * tab["m_vals"][None, :]  # (N, p)
    cos_m = torch.cos(angles) * inv_sqrt_pi
    sin_m_rev = torch.flip(torch.sin(angles) * inv_sqrt_pi, dims=[1])
    c0 = torch.full((N, 1), inv_sqrt_2pi, device=device, dtype=dtype)
    Phi = torch.cat((sin_m_rev, c0, cos_m), dim=1)  # (N, 2p + 1)

    # 2. All diagonal P_l^l (l = 0..p) in ONE cumprod
    p00 = torch.full((N, 1), 1.0 / math.sqrt(2.0), device=device, dtype=dtype)
    diag_steps = s[:, None] * tab["sqrt_m_ratio"][None, :]  # (N, p)
    P_diag = torch.cumprod(torch.cat((p00, diag_steps), dim=1), dim=1)  # (N, p + 1)

    # 3. All sub-diagonal P_l^{l-1} (l = 1..p) in ONE multiply
    P_sub = (z[:, None] * tab["sqrt_subdiag"][None, :]) * P_diag[:, :-1]  # (N, p)

    # 4. Vectorized recurrence over l = 2..p (ONLY p-1 loop iterations!)
    P_rows: list[torch.Tensor] = [
        P_diag[:, 0:1],                                         # l = 0: [P_0^0]
        torch.cat((P_sub[:, 0:1], P_diag[:, 1:2]), dim=1),      # l = 1: [P_1^0, P_1^1]
    ]
    z_col = z[:, None]
    for l in range(2, p + 1):
        c1 = tab["c1_list"][l - 2][None, :]  # (1, l - 1)
        c2 = tab["c2_list"][l - 2][None, :]  # (1, l - 1)
        prev1 = P_rows[l - 1][:, : l - 1]
        prev2 = P_rows[l - 2]
        interior = c1 * z_col * prev1 - c2 * prev2  # (N, l - 1)
        P_rows.append(torch.cat((interior, P_sub[:, l - 1 : l], P_diag[:, l : l + 1]), dim=1))

    P_tri = torch.cat(P_rows, dim=1)  # (N, (p+1)*(p+2)//2)
    return P_tri[:, tab["tri_idx"]] * Phi[:, tab["phi_idx"]]


def real_solid_harmonics_torch(scaled_positions: "torch.Tensor", p: int) -> "torch.Tensor":
    """Exact polynomial real regular solid harmonics R_{lm}(u) = ||u||^l * Y_{lm}(u / ||u||).

    Evaluated purely via Cartesian polynomials in u = (x, y, z) and r^2 = x^2 + y^2 + z^2
    with ZERO sqrt, ZERO atan2, and ZERO divisions -> C^infinity smooth autograd gradients
    everywhere in R^3 (including u = 0 and along the z-axis)!

    Matches ``real_spherical_harmonics_np(u, p) * ||u||^l`` to machine precision (~1e-15).
    """
    assert torch is not None
    if scaled_positions.ndim != 2 or scaled_positions.shape[1] != 3:
        raise ValueError("scaled_positions must have shape (N, 3)")
    device = scaled_positions.device
    dtype = scaled_positions.dtype
    N = scaled_positions.shape[0]
    p = int(p)

    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        return torch.full((N, 1), (1.0 / math.sqrt(2.0)) * inv_sqrt_2pi, device=device, dtype=dtype)

    x = scaled_positions[:, 0]
    y = scaled_positions[:, 1]
    z = scaled_positions[:, 2]
    r2 = x * x + y * y + z * z

    tab = _get_ylm_torch_tables(p, device, dtype)

    # 1. Azimuthal * rho^m polynomials: C_m + i*S_m = (x + i*y)^m in ONE vectorized cumprod!
    #    ZERO sqrt, ZERO atan2, ZERO sin/cos, exact smooth autograd even at x = y = 0!
    z_xy = torch.complex(x, y)[:, None].expand(N, p)
    zm = torch.cumprod(z_xy, dim=1)  # (N, p)
    c0 = torch.full((N, 1), inv_sqrt_2pi, device=device, dtype=dtype)
    sin_rev = torch.flip(zm.imag * inv_sqrt_pi, dims=[1])  # (N, p): m = -p .. -1
    cos_fwd = zm.real * inv_sqrt_pi                        # (N, p): m = +1 .. +p
    Phi_rho = torch.cat((sin_rev, c0, cos_fwd), dim=1)     # (N, 2p + 1)

    # 2. Constant diagonal factors Q_m^m (m = 0..p), cached and broadcast to (N, p + 1)
    Q_diag = tab["q_diag_1d"][None, :].expand(N, p + 1)

    # 3. Sub-diagonal Q_{m+1}^m = sqrt(2m + 3) * z * Q_m^m
    Q_sub = (z[:, None] * tab["sqrt_subdiag"][None, :]) * Q_diag[:, :-1]  # (N, p)

    # 4. General polynomial recurrence in z and r^2 for l = 2..p
    Q_rows: list[torch.Tensor] = [
        Q_diag[:, 0:1],                                         # l = 0
        torch.cat((Q_sub[:, 0:1], Q_diag[:, 1:2]), dim=1),      # l = 1
    ]
    z_col = z[:, None]
    r2_col = r2[:, None]
    for l in range(2, p + 1):
        c1 = tab["c1_list"][l - 2][None, :]  # (1, l - 1)
        c2 = tab["c2_list"][l - 2][None, :]  # (1, l - 1)
        prev1 = Q_rows[l - 1][:, : l - 1]
        prev2 = Q_rows[l - 2]
        interior = c1 * z_col * prev1 - c2 * r2_col * prev2
        Q_rows.append(torch.cat((interior, Q_sub[:, l - 1 : l], Q_diag[:, l : l + 1]), dim=1))

    Q_tri = torch.cat(Q_rows, dim=1)  # (N, (p+1)*(p+2)//2)
    return Q_tri[:, tab["tri_idx"]] * Phi_rho[:, tab["phi_idx"]]


def real_spherical_harmonics_cartesian_torch(directions: "torch.Tensor", p: int) -> "torch.Tensor":
    """Orthonormal real spherical harmonics in PyTorch via unit-vector Cartesian polynomials."""
    assert torch is not None
    device = directions.device
    dtype = directions.dtype
    eps_zero = 1.0e-12 if dtype == torch.float64 else 1.0e-6
    eps_safe = 1.0e-30 if dtype == torch.float64 else 1.0e-12
    norm = torch.linalg.norm(directions, dim=1)
    unit = directions / torch.clamp(norm, min=eps_safe)[:, None]
    zero_mask = norm <= eps_zero
    if torch.any(zero_mask):
        unit = unit.clone()
        unit[zero_mask] = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
    return real_solid_harmonics_torch(unit, int(p))


def spherical_kn_hat_torch(max_l: int, x: "torch.Tensor") -> "torch.Tensor":
    """Overflow-free dimensionless modified spherical Bessel functions k_hat_0(x)..k_hat_{max_l}(x).

    Defined by:
      k_l(x) = (pi / 2) * ((2l - 1)!! / x^{l+1}) * exp(-x) * k_hat_l(x),
    so k_hat_0 = 1, k_hat_1 = 1 + x, and
      k_hat_{l+1}(x) = k_hat_l(x) + x^2 / ((2l+1)(2l-1)) * k_hat_{l-1}(x).
    Strictly positive and O(1)..O(exp(x)) for ALL l -> ZERO overflow in float32!
    """
    assert torch is not None
    max_l = int(max_l)
    cols: list[torch.Tensor] = [torch.ones_like(x)]
    if max_l >= 1:
        cols.append(1.0 + x)
        x2 = x * x
        for l in range(1, max_l):
            cols.append(cols[l] + (x2 / ((2.0 * l + 1.0) * (2.0 * l - 1.0))) * cols[l - 1])
    return torch.stack(cols, dim=1)


def spherical_kn_torch(max_l: int, x: "torch.Tensor") -> "torch.Tensor":
    """Raw SciPy-convention modified spherical Bessel k_0(x)..k_{max_l}(x) (safe in float64)."""
    assert torch is not None
    N = x.shape[0]
    out = torch.empty((N, int(max_l) + 1), device=x.device, dtype=x.dtype)
    k0 = (0.5 * math.pi) * torch.exp(-x) / x
    out[:, 0] = k0
    if max_l >= 1:
        inv_x = 1.0 / x
        out[:, 1] = k0 * (1.0 + inv_x)
        for l in range(1, int(max_l)):
            out[:, l + 1] = out[:, l - 1] + (2.0 * l + 1.0) * inv_x * out[:, l]
    return out


def _get_solid_np_tables(p: int) -> dict[str, np.ndarray]:
    p = int(p)
    if p in _SOLID_NP_CACHE:
        return _SOLID_NP_CACHE[p]
    q_diag = np.empty(p + 1, dtype=np.float64)
    q_diag[0] = 1.0 / math.sqrt(2.0)
    for m in range(1, p + 1):
        q_diag[m] = q_diag[m - 1] * math.sqrt((2.0 * m + 1.0) / (2.0 * m))
    sqrt_sub = np.array([math.sqrt(2.0 * l + 1.0) for l in range(1, p + 1)], dtype=np.float64)
    # Flattened triangular c1, c2 for l = 2..p, m = 0..l-2 (indexed by l*(l+1)//2 + m)
    tri_sz = (p + 1) * (p + 2) // 2
    c1 = np.zeros(tri_sz, dtype=np.float64)
    c2 = np.zeros(tri_sz, dtype=np.float64)
    for l in range(2, p + 1):
        base = l * (l + 1) // 2
        for m in range(l - 1):
            c1[base + m] = math.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            c2[base + m] = math.sqrt(
                ((2.0 * l + 1.0) * ((l - 1) ** 2 - m * m)) / ((2.0 * l - 3.0) * (l * l - m * m))
            )
    tab = {
        "q_diag": q_diag,
        "sqrt_sub": sqrt_sub,
        "c1": c1,
        "c2": c2,
    }
    _SOLID_NP_CACHE[p] = tab
    return tab


@njit(cache=True)
def _real_solid_harmonics_numba(
    pts: np.ndarray,
    p: int,
    q_diag: np.ndarray,
    sqrt_sub: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
) -> np.ndarray:
    N = pts.shape[0]
    L = (p + 1) * (p + 1)
    out = np.empty((N, L), dtype=np.float64)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        val0 = q_diag[0] * inv_sqrt_2pi
        for i in range(N):
            out[i, 0] = val0
        return out

    tri_sz = (p + 1) * (p + 2) // 2
    Q_buf = np.empty(tri_sz, dtype=np.float64)
    C_buf = np.empty(p + 1, dtype=np.float64)
    S_buf = np.empty(p + 1, dtype=np.float64)

    for i in range(N):
        x = pts[i, 0]
        y = pts[i, 1]
        z = pts[i, 2]
        r2 = x * x + y * y + z * z

        # Azimuthal polynomials C_m = rho^m cos(m phi), S_m = rho^m sin(m phi)
        C_buf[0] = inv_sqrt_2pi
        S_buf[0] = 0.0
        cm = 1.0
        sm = 0.0
        for m in range(1, p + 1):
            cm_n = x * cm - y * sm
            sm_n = y * cm + x * sm
            cm = cm_n
            sm = sm_n
            C_buf[m] = cm * inv_sqrt_pi
            S_buf[m] = sm * inv_sqrt_pi

        # Diagonal & subdiagonal entries in triangular Q_l^m buffer
        Q_buf[0] = q_diag[0]
        for l in range(1, p + 1):
            base = l * (l + 1) // 2
            Q_buf[base + l] = q_diag[l]
            Q_buf[base + l - 1] = sqrt_sub[l - 1] * z * q_diag[l - 1]

        # Interior recurrence l = 2..p, m = 0..l-2
        for l in range(2, p + 1):
            base = l * (l + 1) // 2
            b1 = (l - 1) * l // 2
            b2 = (l - 2) * (l - 1) // 2
            for m in range(l - 1):
                Q_buf[base + m] = c1[base + m] * z * Q_buf[b1 + m] - c2[base + m] * r2 * Q_buf[b2 + m]

        # Assemble real solid harmonics in (l, m = -l..l) order
        col = 0
        for l in range(p + 1):
            base = l * (l + 1) // 2
            for m in range(-l, 0):
                out[i, col] = Q_buf[base - m] * S_buf[-m]
                col += 1
            out[i, col] = Q_buf[base] * C_buf[0]
            col += 1
            for m in range(1, l + 1):
                out[i, col] = Q_buf[base + m] * C_buf[m]
                col += 1
    return out


def real_solid_harmonics_np(scaled_positions: np.ndarray, p: int) -> np.ndarray:
    """Exact polynomial real regular solid harmonics R_{lm}(u) = ||u||^l * Y_{lm}(u / ||u||) on CPU.

    Pure Cartesian polynomials (ZERO sqrt, ZERO acos/atan2/sin/cos). Uses Numba JIT when
    installed, with a fast vectorized NumPy fallback.
    """
    pts = np.ascontiguousarray(scaled_positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("scaled_positions must have shape (N, 3)")
    p = int(p)
    tab = _get_solid_np_tables(p)
    if _HAS_NUMBA:
        return _real_solid_harmonics_numba(pts, p, tab["q_diag"], tab["sqrt_sub"], tab["c1"], tab["c2"])

    # Pure vectorized NumPy fallback
    N = pts.shape[0]
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    if p == 0:
        return np.full((N, 1), tab["q_diag"][0] * inv_sqrt_2pi, dtype=np.float64)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r2 = x * x + y * y + z * z
    Phi_rho = np.empty((N, 2 * p + 1), dtype=np.float64)
    Phi_rho[:, p] = inv_sqrt_2pi
    cm = np.ones(N, dtype=np.float64)
    sm = np.zeros(N, dtype=np.float64)
    for m in range(1, p + 1):
        cm_n = x * cm - y * sm
        sm_n = y * cm + x * sm
        cm, sm = cm_n, sm_n
        Phi_rho[:, p + m] = cm * inv_sqrt_pi
        Phi_rho[:, p - m] = sm * inv_sqrt_pi

    Q_rows = [
        np.full((N, 1), tab["q_diag"][0], dtype=np.float64),
        np.column_stack((tab["sqrt_sub"][0] * z * tab["q_diag"][0], np.full(N, tab["q_diag"][1], dtype=np.float64))),
    ]
    z_col = z[:, None]
    r2_col = r2[:, None]
    for l in range(2, p + 1):
        base = l * (l + 1) // 2
        c1_l = tab["c1"][base : base + l - 1][None, :]
        c2_l = tab["c2"][base : base + l - 1][None, :]
        interior = c1_l * z_col * Q_rows[l - 1][:, : l - 1] - c2_l * r2_col * Q_rows[l - 2]
        sub = (tab["sqrt_sub"][l - 1] * z * tab["q_diag"][l - 1])[:, None]
        diag = np.full((N, 1), tab["q_diag"][l], dtype=np.float64)
        Q_rows.append(np.concatenate((interior, sub, diag), axis=1))
    Q_tri = np.concatenate(Q_rows, axis=1)
    tri_idx = [l * (l + 1) // 2 + abs(m) for l in range(p + 1) for m in range(-l, l + 1)]
    phi_idx = [p + m for l in range(p + 1) for m in range(-l, l + 1)]
    return Q_tri[:, tri_idx] * Phi_rho[:, phi_idx]


def real_spherical_harmonics_cartesian_np(directions: np.ndarray, p: int) -> np.ndarray:
    """Orthonormal real spherical harmonics on CPU via unit-vector Cartesian polynomials."""
    d = np.asarray(directions, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("directions must have shape (N, 3)")
    norm = np.linalg.norm(d, axis=1)
    safe = np.maximum(norm[:, None], 1.0e-30)
    unit = np.where(norm[:, None] > 1.0e-15, d / safe, np.array([0.0, 0.0, 1.0]))
    return real_solid_harmonics_np(unit, int(p))


@dataclass
class RealGauntTable:
    """Sparse real Gaunt coupling matrix G and factorial-normalized G_hat of shape (L^2, (2p+1)^2).

    Both have O(p^5) nonzeros:
      - csr_cpu: raw G[(lm, l'm'), (lam, M)] including 4*pi * (-1)^l
      - csr_norm_cpu: G_hat = G * (2*lam - 1)!! / ((2*l + 1)!! * (2*l' - 1)!!),
        bounded by ~2^{2p} so overflow-free in BOTH float32 and float64!
    """

    p: int
    L: int
    L2p: int
    csr_cpu: sparse.csr_matrix
    csr_norm_cpu: sparse.csr_matrix
    nnz: int
    degrees_row: np.ndarray
    _csr_by_key: dict[tuple[str, str, bool], "torch.Tensor"]
    _dense_by_key: dict[tuple[str, str, bool], "torch.Tensor"]

    def get_torch_csr(
        self,
        device: str | "torch.device",
        dtype: "torch.dtype | None" = None,
        *,
        normalized: bool = True,
    ) -> "torch.Tensor":
        assert torch is not None
        dt = torch.float64 if dtype is None else dtype
        key = (str(torch.device(device)), str(dt), bool(normalized))
        if key not in self._csr_by_key:
            csr = (self.csr_norm_cpu if normalized else self.csr_cpu).tocsr()
            csr.sort_indices()
            self._csr_by_key[key] = torch.sparse_csr_tensor(
                torch.as_tensor(csr.indptr, dtype=torch.int64, device=key[0]),
                torch.as_tensor(csr.indices, dtype=torch.int64, device=key[0]),
                torch.as_tensor(csr.data, dtype=dt, device=key[0]),
                size=csr.shape,
                device=key[0],
                dtype=dt,
            )
        return self._csr_by_key[key]

    def get_torch_dense(
        self,
        device: str | "torch.device",
        dtype: "torch.dtype | None" = None,
        *,
        normalized: bool = True,
    ) -> "torch.Tensor":
        assert torch is not None
        dt = torch.float64 if dtype is None else dtype
        key = (str(torch.device(device)), str(dt), bool(normalized))
        if key not in self._dense_by_key:
            csr = self.csr_norm_cpu if normalized else self.csr_cpu
            self._dense_by_key[key] = torch.as_tensor(csr.toarray(), device=key[0], dtype=dt)
        return self._dense_by_key[key]


def build_real_gaunt_table(p: int) -> RealGauntTable:
    """Build exact sparse real Gaunt tensors G and factorial-normalized G_hat."""
    p = int(p)
    L = (p + 1) ** 2
    lam_max = 2 * p
    L2p = (lam_max + 1) ** 2

    n_theta = 2 * p + 2
    cos_t, w_theta = np.polynomial.legendre.leggauss(n_theta)
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))

    all_y0 = special.sph_harm_y_all(lam_max, lam_max, theta, np.zeros_like(theta))
    sqrt_2pi = math.sqrt(2.0 * math.pi)
    P_hat = np.zeros((lam_max + 1, lam_max + 1, n_theta), dtype=np.float64)
    for l in range(lam_max + 1):
        for absm in range(l + 1):
            P_hat[l, absm] = ((-1.0) ** absm) * sqrt_2pi * all_y0[l, absm].real

    n_phi = max(4 * p + 4, 8)
    phi = 2.0 * math.pi * np.arange(n_phi) / n_phi
    w_phi = 2.0 * math.pi / n_phi

    def phi_basis(m: int) -> np.ndarray:
        if m == 0:
            return np.full(n_phi, 1.0 / math.sqrt(2.0 * math.pi))
        if m > 0:
            return np.cos(m * phi) / math.sqrt(math.pi)
        return np.sin(abs(m) * phi) / math.sqrt(math.pi)

    phi_vals = {m: phi_basis(m) for m in range(-lam_max, lam_max + 1)}

    azimuthal_couplings: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for m in range(-p, p + 1):
        for mp in range(-p, p + 1):
            cand_abs = {abs(m) + abs(mp), abs(abs(m) - abs(mp))}
            cand_M = set()
            for a in cand_abs:
                cand_M.add(a)
                if a > 0:
                    cand_M.add(-a)
            entries = []
            prod_mm = phi_vals[m] * phi_vals[mp]
            for M in sorted(cand_M):
                val = float(np.sum(prod_mm * phi_vals[M]) * w_phi)
                if abs(val) > 1.0e-14:
                    entries.append((M, val))
            azimuthal_couplings[(m, mp)] = entries

    idx_p = harmonic_index_pairs(p)
    lam_M_to_col = {}
    c = 0
    for lam in range(lam_max + 1):
        for M in range(-lam, lam + 1):
            lam_M_to_col[(lam, M)] = c
            c += 1

    # Precompute log double factorials for exact overflow-free normalization
    log_df = {k: _double_factorial_log(k) for k in range(-1, 2 * lam_max + 3)}

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    data_norm: list[float] = []

    for i_idx, (l, m) in enumerate(idx_p):
        phase = FOUR_PI * ((-1.0) ** l)
        p_lm = P_hat[l, abs(m)] * w_theta
        for j_idx, (lp, mp) in enumerate(idx_p):
            couplings = azimuthal_couplings[(m, mp)]
            if not couplings:
                continue
            row_id = i_idx * L + j_idx
            p_prod = p_lm * P_hat[lp, abs(mp)]
            for lam in range(abs(l - lp), l + lp + 1, 2):
                df_ratio = math.exp(log_df[2 * lam - 1] - log_df[2 * l + 1] - log_df[2 * lp - 1])
                for M, iphi in couplings:
                    if abs(M) > lam:
                        continue
                    itheta = float(np.dot(p_prod, P_hat[lam, abs(M)]))
                    val = phase * iphi * itheta
                    if abs(val) > 1.0e-14:
                        rows.append(row_id)
                        cols.append(lam_M_to_col[(lam, M)])
                        data.append(val)
                        data_norm.append(val * df_ratio)

    r_arr = np.asarray(rows, dtype=np.int32)
    c_arr = np.asarray(cols, dtype=np.int32)
    csr = sparse.csr_matrix((np.asarray(data, dtype=np.float64), (r_arr, c_arr)), shape=(L * L, L2p))
    csr.sort_indices()
    csr_norm = sparse.csr_matrix((np.asarray(data_norm, dtype=np.float64), (r_arr, c_arr)), shape=(L * L, L2p))
    csr_norm.sort_indices()
    degrees_row = np.asarray([l for l, _ in idx_p], dtype=np.int64)
    return RealGauntTable(
        p=p,
        L=L,
        L2p=L2p,
        csr_cpu=csr,
        csr_norm_cpu=csr_norm,
        nnz=int(csr.nnz),
        degrees_row=degrees_row,
        _csr_by_key={},
        _dense_by_key={},
    )


def get_real_gaunt_table(p: int) -> RealGauntTable:
    """Return cached RealGauntTable for expansion order p."""
    p = int(p)
    if p not in _GAUNT_CACHE:
        _GAUNT_CACHE[p] = build_real_gaunt_table(p)
    return _GAUNT_CACHE[p]
