from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from .bem_dh import (
    DUNAVANT_RULES,
    FOUR_PI,
    _triangle_geometry_np,
    _wilton_and_yukawa_tier3_torch,
    _yukawa_remainder_kernels_np,
    get_dunavant_rule,
    wilton_exact_pairs_np,
)
from .multisphere_dh import _resolve_device, _resolve_dtype
from .sphere_mesh import geodesic_icosphere


@dataclass
class BEMQuadratureProfile:
    """Calibrated hardware-optimal 3-tier quadrature configuration for DirectBEMSolver."""

    near_factor: float = 3.0
    near_gap_factor: float = 0.5
    med_factor: float = 20.0
    med_order: int = 2
    near_outer_order: int = 5
    use_adjacency_guard: bool = True
    target_rel_error: float = 1.0e-5
    device: str = "cpu"
    dtype: str = "float64"
    kappa_A_inverse: float = 0.125
    estimated_assembly_cost_rel: float = 1.0
    timings_us_per_pair: dict[str, float] = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "BEMQuadratureProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _duffy_rule_np(n_1d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Duffy-mapped Gauss-Legendre rule on the reference triangle (exact to deg 2*n_1d - 2)."""
    gx, gw = np.polynomial.legendre.leggauss(int(n_1d))
    u = 0.5 * (gx + 1.0)
    wu = 0.5 * gw
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = (np.outer(wu, wu) * (1.0 - uu)).ravel()
    rr = uu.ravel()
    ss = ((1.0 - uu) * vv).ravel()
    return ww, rr, ss


def _reference_pair_integrals(
    geom: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    kappa: float,
    duffy_n: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Machine-precision reference for (S_ij, K_ij):
      - Separated pairs (r >= 1.4*h_max): direct Duffy Gauss-Legendre on both tau_i and tau_j
        (avoids both Wilton far-field cancellation and exp(+kappa*r) subtraction amplification!).
      - Self / adjacent pairs (r < 1.4*h_max): exact inner Wilton + high-order outer Duffy
        + high-order Duffy on the smooth Yukawa remainder.
    """
    ww_o, rr_o, ss_o = _duffy_rule_np(duffy_n)
    ww_i, rr_i, ss_i = _duffy_rule_np(max(12, duffy_n - 2))

    P = pair_i.shape[0]
    S_ref = np.empty(P, dtype=np.float64)
    K_ref = np.empty(P, dtype=np.float64)
    v0, e1, e2, twoA, normals = geom["v0"], geom["e1"], geom["e2"], geom["twoA"], geom["normals"]
    centers, h_char = geom["centers"], geom["h_char"]

    for idx in range(P):
        i = int(pair_i[idx])
        j = int(pair_j[idx])
        r_c = float(np.linalg.norm(centers[i] - centers[j]))
        h_m = max(float(h_char[i]), float(h_char[j]))

        xi = v0[i] + rr_o[:, None] * e1[i] + ss_o[:, None] * e2[i]
        wi = twoA[i] * ww_o
        yj = v0[j] + rr_i[:, None] * e1[j] + ss_i[:, None] * e2[j]
        wj = twoA[j] * ww_i
        w_mat = wi[:, None] * wj[None, :]

        if i != j and r_c >= 1.4 * h_m:
            # Smooth separated pair: direct high-order Duffy x Duffy (zero cancellation -> ~1e-15!)
            diff = xi[:, None, :] - yj[None, :, :]
            r2 = np.sum(diff * diff, axis=-1)
            dist = np.sqrt(r2)
            inv4 = 1.0 / (FOUR_PI * dist)
            dot = np.sum(diff * normals[j][None, None, :], axis=-1)
            if kappa <= 1.0e-15:
                S_ref[idx] = float(np.sum(w_mat * inv4))
                K_ref[idx] = float(np.sum(w_mat * (inv4 * dot / r2)))
            else:
                ek = np.exp(-kappa * dist)
                S_ref[idx] = float(np.sum(w_mat * (inv4 * ek)))
                K_ref[idx] = float(np.sum(w_mat * ((inv4 * dot / r2) * ek * (1.0 + kappa * dist))))
        else:
            V0, K0 = wilton_exact_pairs_np(xi[None, :, :], geom, np.array([j], dtype=np.int64))
            s0_v = float(np.sum(wi * V0[0]))
            k0_v = 0.0 if i == j else float(np.sum(wi * K0[0]))
            if kappa <= 1.0e-15:
                S_ref[idx] = s0_v
                K_ref[idx] = k0_v
            else:
                diff = xi[:, None, :] - yj[None, :, :]
                dG, dK = _yukawa_remainder_kernels_np(diff, normals[j][None, None, :], kappa)
                S_ref[idx] = s0_v + float(np.sum(w_mat * dG))
                K_ref[idx] = 0.0 if i == j else (k0_v + float(np.sum(w_mat * dK)))
    return S_ref, K_ref


def _eval_2tri_dunavant(
    geom: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    order: int,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2-triangle Galerkin Dunavant product rule of given order on pairs (i, j)."""
    w, r, s = get_dunavant_rule(order)
    Q = int(w.size)
    v0, e1, e2, twoA, normals = geom["v0"], geom["e1"], geom["e2"], geom["twoA"], geom["normals"]
    q_pts = v0[:, None, :] + r[None, :, None] * e1[:, None, :] + s[None, :, None] * e2[:, None, :]
    q_w = twoA[:, None] * w[None, :]
    pa = np.repeat(np.arange(Q), Q)
    pb = np.tile(np.arange(Q), Q)

    xi = q_pts[pair_i][:, pa, :]
    yj = q_pts[pair_j][:, pb, :]
    ww = q_w[pair_i][:, pa] * q_w[pair_j][:, pb]
    diff = xi - yj
    r2 = np.maximum(np.sum(diff * diff, axis=-1), 1.0e-24)
    dist = np.sqrt(r2)
    inv_4pir = 1.0 / (FOUR_PI * dist)
    dot = np.sum(diff * normals[pair_j][:, None, :], axis=-1)
    if kappa <= 1.0e-15:
        g = inv_4pir
        k = inv_4pir * dot / r2
    else:
        ek = np.exp(-kappa * dist)
        g = inv_4pir * ek
        k = (inv_4pir * dot / r2) * ek * (1.0 + kappa * dist)
    return np.sum(ww * g, axis=1), np.sum(ww * k, axis=1)


def _eval_1tri_collocation_dunavant(
    geom: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    order: int,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1-triangle collocation Dunavant rule (centroid x_i -> Q points on tau_j),
    scaled by A_i for direct comparison with the Galerkin integral!"""
    w, r, s = get_dunavant_rule(order)
    v0, e1, e2, twoA, normals = geom["v0"], geom["e1"], geom["e2"], geom["twoA"], geom["normals"]
    q_pts = v0[:, None, :] + r[None, :, None] * e1[:, None, :] + s[None, :, None] * e2[:, None, :]
    q_w = twoA[:, None] * w[None, :]

    xi = geom["centers"][pair_i][:, None, :]
    yj = q_pts[pair_j]
    ww = q_w[pair_j]
    diff = xi - yj
    r2 = np.maximum(np.sum(diff * diff, axis=-1), 1.0e-24)
    dist = np.sqrt(r2)
    inv_4pir = 1.0 / (FOUR_PI * dist)
    dot = np.sum(diff * normals[pair_j][:, None, :], axis=-1)
    if kappa <= 1.0e-15:
        g = inv_4pir
        k = inv_4pir * dot / r2
    else:
        ek = np.exp(-kappa * dist)
        g = inv_4pir * ek
        k = (inv_4pir * dot / r2) * ek * (1.0 + kappa * dist)
    return np.sum(ww * g, axis=1), np.sum(ww * k, axis=1)


def _eval_1tri_collocation_reference(
    geom: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    kappa: float,
    duffy_n: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Machine-precision 1-triangle collocation reference at centroid x_i -> tau_j."""
    ww_j, rr_j, ss_j = _duffy_rule_np(duffy_n)
    v0, e1, e2, twoA, normals = geom["v0"], geom["e1"], geom["e2"], geom["twoA"], geom["normals"]
    centers, h_char = geom["centers"], geom["h_char"]
    P = pair_i.shape[0]
    S_ref = np.empty(P, dtype=np.float64)
    K_ref = np.empty(P, dtype=np.float64)

    for idx in range(P):
        i = int(pair_i[idx])
        j = int(pair_j[idx])
        r_c = float(np.linalg.norm(centers[i] - centers[j]))
        h_m = max(float(h_char[i]), float(h_char[j]))
        xi = centers[i][None, :]  # (1, 3)
        yj = v0[j] + rr_j[:, None] * e1[j] + ss_j[:, None] * e2[j]
        wj = twoA[j] * ww_j

        if i != j and r_c >= 1.4 * h_m:
            diff = xi - yj  # (Q, 3)
            r2 = np.sum(diff * diff, axis=-1)
            dist = np.sqrt(r2)
            inv4 = 1.0 / (FOUR_PI * dist)
            dot = np.sum(diff * normals[j][None, :], axis=-1)
            if kappa <= 1.0e-15:
                S_ref[idx] = float(np.sum(wj * inv4))
                K_ref[idx] = float(np.sum(wj * (inv4 * dot / r2)))
            else:
                ek = np.exp(-kappa * dist)
                S_ref[idx] = float(np.sum(wj * (inv4 * ek)))
                K_ref[idx] = float(np.sum(wj * ((inv4 * dot / r2) * ek * (1.0 + kappa * dist))))
        else:
            V0, K0 = wilton_exact_pairs_np(xi[None, :, :], geom, np.array([j], dtype=np.int64))
            s0 = float(V0[0, 0])
            k0 = 0.0 if i == j else float(K0[0, 0])
            if kappa <= 1.0e-15:
                S_ref[idx] = s0
                K_ref[idx] = k0
            else:
                diff = xi - yj
                dG, dK = _yukawa_remainder_kernels_np(diff, normals[j][None, :], kappa)
                S_ref[idx] = s0 + float(np.sum(wj * dG))
                K_ref[idx] = 0.0 if i == j else (k0 + float(np.sum(wj * dK)))
    return S_ref, K_ref


def _eval_wilton_outer(
    geom: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    outer_order: int,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate outer Dunavant(outer_order) x exact inner Wilton + smooth Yukawa remainder."""
    w, r, s = get_dunavant_rule(outer_order)
    v0, e1, e2, twoA, normals = geom["v0"], geom["e1"], geom["e2"], geom["twoA"], geom["normals"]
    q_pts = v0[:, None, :] + r[None, :, None] * e1[:, None, :] + s[None, :, None] * e2[:, None, :]
    q_w = twoA[:, None] * w[None, :]
    xi = q_pts[pair_i]
    wi = q_w[pair_i]
    V0, K0 = wilton_exact_pairs_np(xi, geom, pair_j)
    s0 = np.sum(wi * V0, axis=1)
    k0 = np.where(pair_i == pair_j, 0.0, np.sum(wi * K0, axis=1))
    if kappa <= 1.0e-15:
        return s0, k0
    yj = q_pts[pair_j]
    wj = q_w[pair_j]
    diff = xi[:, :, None, :] - yj[:, None, :, :]
    dG, dK = _yukawa_remainder_kernels_np(diff, normals[pair_j][:, None, None, :], kappa)
    ww = wi[:, :, None] * wj[:, None, :]
    sk = s0 + np.sum(ww * dG, axis=(1, 2))
    kk = np.where(pair_i == pair_j, 0.0, k0 + np.sum(ww * dK, axis=(1, 2)))
    return sk, kk


def sample_mesh_distance_bins(
    radius: float = 10.0,
    subdivisions: int = 8,
    distance_bins_r_over_h: list[tuple[str, float, float]] | None = None,
    samples_per_bin: int = 40,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Build a realistic two-sphere mesh and sample representative triangle pairs in each r/h bin."""
    if distance_bins_r_over_h is None:
        distance_bins_r_over_h = [
            ("self (r=0)", 0.0, 0.01),
            ("edge/adj (r~0.7h)", 0.3, 1.0),
            ("near (r~1.5h)", 1.2, 1.9),
            ("r~3h", 2.7, 3.3),
            ("r~6h", 5.5, 6.5),
            ("r~12h", 11.0, 13.0),
            ("r~24h", 22.0, 26.0),
        ]
    # Two spheres separated so pairs span r/h from 0 all the way up to >30!
    v1, f1, _, _, _ = geodesic_icosphere(subdivisions, radius, center_A=(0.0, 0.0, 0.0), radius_correction="volume")
    v2, f2, _, _, _ = geodesic_icosphere(subdivisions, radius, center_A=(3.2 * radius, 0.0, 0.0), radius_correction="volume")
    tris = np.concatenate((v1[f1], v2[f2]), axis=0)
    geom = _triangle_geometry_np(tris)

    c = geom["centers"]
    h = geom["h_char"]
    N = tris.shape[0]
    diff = c[:, None, :] - c[None, :, :]
    r = np.linalg.norm(diff, axis=-1)
    h_max = np.maximum(h[:, None], h[None, :])
    ratio = r / np.maximum(h_max, 1.0e-12)

    rng = np.random.default_rng(seed)
    bins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, lo, hi in distance_bins_r_over_h:
        if hi < 0.05:
            idx = rng.choice(N, size=min(samples_per_bin, N), replace=False)
            bins[label] = (idx.astype(np.int64), idx.astype(np.int64))
        else:
            ii, jj = np.nonzero((ratio >= lo) & (ratio <= hi))
            if ii.size == 0:
                continue
            pick = rng.choice(ii.size, size=min(samples_per_bin, ii.size), replace=False)
            bins[label] = (ii[pick].astype(np.int64), jj[pick].astype(np.int64))
    return geom, bins


def benchmark_pair_timings(
    device: str = "cpu",
    dtype: str = "float64",
    kappa: float = 0.125,
    n_pairs: int = 40_000,
    seed: int = 7,
) -> dict[str, float]:
    """Measure actual wall-clock cost (microseconds per triangle pair) on the current hardware
    for 1-pt centroid, Dunavant 2-tri orders 2,4,5,6, and exact Wilton + outer orders 2,5,6."""
    dev = _resolve_device(device, 1024, auto_cuda_min_size=512)
    _, np_dtype, torch_dtype = _resolve_dtype(dtype)
    v_m, f_m, _, _, _ = geodesic_icosphere(6, 5.0, radius_correction="volume")
    tris = v_m[f_m]  # 720 triangles
    geom = _triangle_geometry_np(tris)
    N = tris.shape[0]
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, N, size=n_pairs, dtype=np.int64)
    jj = rng.integers(0, N, size=n_pairs, dtype=np.int64)

    timings: dict[str, float] = {}
    kap_f = float(kappa)

    def _sync() -> None:
        if dev == "cuda" and torch is not None:
            torch.cuda.synchronize()

    # 1. Centroid 1x1
    if dev == "cuda" and torch is not None and torch_dtype is not None:
        c_t = torch.as_tensor(geom["centers"], device="cuda", dtype=torch_dtype)
        a_t = torch.as_tensor(geom["areas"], device="cuda", dtype=torch_dtype)
        n_t = torch.as_tensor(geom["normals"], device="cuda", dtype=torch_dtype)
        ii_t = torch.as_tensor(ii, device="cuda", dtype=torch.int64)
        jj_t = torch.as_tensor(jj, device="cuda", dtype=torch.int64)

        def run_1pt() -> None:
            diff = c_t[ii_t] - c_t[jj_t]
            r2 = torch.sum(diff * diff, dim=-1).clamp_min(1.0e-24)
            r = torch.sqrt(r2)
            inv = 1.0 / (FOUR_PI * r)
            aa = a_t[ii_t] * a_t[jj_t]
            dot = torch.sum(diff * n_t[jj_t], dim=-1)
            s = aa * inv
            k = aa * inv * dot / r2
            if kap_f > 1.0e-15:
                ek = torch.exp(-kap_f * r)
                s = s * ek
                k = k * ek * (1.0 + kap_f * r)
            _ = s.sum() + k.sum()

        run_1pt(); _sync()
        reps = 30
        t0 = time.perf_counter()
        for _ in range(reps):
            run_1pt()
        _sync()
        timings["1pt"] = 1.0e6 * (time.perf_counter() - t0) / (reps * n_pairs)

        # Dunavant product rules on GPU
        for order in (2, 4, 5):
            w, r_c, s_c = get_dunavant_rule(order)
            Q = int(w.size)
            q_pts = geom["v0"][:, None, :] + r_c[None, :, None] * geom["e1"][:, None, :] + s_c[None, :, None] * geom["e2"][:, None, :]
            q_w = geom["twoA"][:, None] * w[None, :]
            q_t = torch.as_tensor(q_pts, device="cuda", dtype=torch_dtype)
            w_t = torch.as_tensor(q_w, device="cuda", dtype=torch_dtype)
            pa = np.repeat(np.arange(Q), Q)
            pb = np.tile(np.arange(Q), Q)
            m_pairs = min(n_pairs, max(5_000, int(1_600_000 // (Q * Q))))
            ii_m, jj_m = ii_t[:m_pairs], jj_t[:m_pairs]

            def run_dun() -> None:
                xi = q_t[ii_m][:, pa, :]
                yj = q_t[jj_m][:, pb, :]
                ww = w_t[ii_m][:, pa] * w_t[jj_m][:, pb]
                diff = xi - yj
                r2 = torch.sum(diff * diff, dim=-1).clamp_min(1.0e-24)
                r = torch.sqrt(r2)
                inv = 1.0 / (FOUR_PI * r)
                dot = torch.sum(diff * n_t[jj_m][:, None, :], dim=-1)
                if kap_f > 1.0e-15:
                    ek = torch.exp(-kap_f * r)
                    g = inv * ek
                    k = (inv * dot / r2) * ek * (1.0 + kap_f * r)
                else:
                    g = inv
                    k = inv * dot / r2
                _ = torch.sum(ww * g) + torch.sum(ww * k)

            run_dun(); _sync()
            reps_d = 12
            t0 = time.perf_counter()
            for _ in range(reps_d):
                run_dun()
            _sync()
            timings[f"dun_p{order}"] = 1.0e6 * (time.perf_counter() - t0) / (reps_d * m_pairs)

        # Wilton + outer rules on GPU (always float64 for accuracy)
        v0_64 = torch.as_tensor(geom["v0"], device="cuda", dtype=torch.float64)
        v1_64 = torch.as_tensor(geom["v1"], device="cuda", dtype=torch.float64)
        v2_64 = torch.as_tensor(geom["v2"], device="cuda", dtype=torch.float64)
        n_64 = torch.as_tensor(geom["normals"], device="cuda", dtype=torch.float64)
        twoA_64 = torch.as_tensor(geom["twoA"], device="cuda", dtype=torch.float64)
        es_64 = torch.as_tensor(geom["edge_start"], device="cuda", dtype=torch.float64)
        ee_64 = torch.as_tensor(geom["edge_end"], device="cuda", dtype=torch.float64)
        et_64 = torch.as_tensor(geom["edge_tan"], device="cuda", dtype=torch.float64)
        eo_64 = torch.as_tensor(geom["edge_out"], device="cuda", dtype=torch.float64)

        for order in (2, 5, 6):
            w, r_c, s_c = get_dunavant_rule(order)
            Q = int(w.size)
            q_pts = geom["v0"][:, None, :] + r_c[None, :, None] * geom["e1"][:, None, :] + s_c[None, :, None] * geom["e2"][:, None, :]
            q_w = geom["twoA"][:, None] * w[None, :]
            qp_64 = torch.as_tensor(q_pts, device="cuda", dtype=torch.float64)
            qw_64 = torch.as_tensor(q_w, device="cuda", dtype=torch.float64)
            m_pairs = min(n_pairs, max(2_000, int(800_000 // (Q * Q))))
            ii_m, jj_m = ii_t[:m_pairs], jj_t[:m_pairs]

            def run_wil() -> None:
                res = _wilton_and_yukawa_tier3_torch(
                    ii_m, jj_m, v0_64, v1_64, v2_64, n_64, twoA_64,
                    es_64, ee_64, et_64, eo_64, qp_64, qw_64, kap_f,
                )
                _ = res[0].sum()

            run_wil(); _sync()
            reps_w = 8
            t0 = time.perf_counter()
            for _ in range(reps_w):
                run_wil()
            _sync()
            timings[f"wilton_p{order}"] = 1.0e6 * (time.perf_counter() - t0) / (reps_w * m_pairs)
        return timings

    # CPU path
    c = geom["centers"].astype(np_dtype)
    a = geom["areas"].astype(np_dtype)
    n = geom["normals"].astype(np_dtype)

    def run_1pt_cpu() -> None:
        diff = c[ii] - c[jj]
        r2 = np.maximum(np.sum(diff * diff, axis=-1), 1.0e-24)
        r = np.sqrt(r2)
        inv = 1.0 / (FOUR_PI * r)
        aa = a[ii] * a[jj]
        dot = np.sum(diff * n[jj], axis=-1)
        s = aa * inv
        k = aa * inv * dot / r2
        if kap_f > 1.0e-15:
            ek = np.exp(-kap_f * r)
            s = s * ek
            k = k * ek * (1.0 + kap_f * r)
        _ = float(s.sum() + k.sum())

    run_1pt_cpu()
    t0 = time.perf_counter()
    for _ in range(8):
        run_1pt_cpu()
    timings["1pt"] = 1.0e6 * (time.perf_counter() - t0) / (8 * n_pairs)

    for order in (2, 4, 5):
        Q = int(get_dunavant_rule(order)[0].size)
        m_pairs = min(n_pairs, max(2_000, int(250_000 // (Q * Q))))
        _eval_2tri_dunavant(geom, ii[:m_pairs], jj[:m_pairs], order, kap_f)
        t0 = time.perf_counter()
        for _ in range(3):
            _eval_2tri_dunavant(geom, ii[:m_pairs], jj[:m_pairs], order, kap_f)
        timings[f"dun_p{order}"] = 1.0e6 * (time.perf_counter() - t0) / (3 * m_pairs)

    for order in (2, 5, 6):
        Q = int(get_dunavant_rule(order)[0].size)
        m_pairs = min(n_pairs, max(1_000, int(120_000 // (Q * Q))))
        _eval_wilton_outer(geom, ii[:m_pairs], jj[:m_pairs], order, kap_f)
        t0 = time.perf_counter()
        for _ in range(2):
            _eval_wilton_outer(geom, ii[:m_pairs], jj[:m_pairs], order, kap_f)
        timings[f"wilton_p{order}"] = 1.0e6 * (time.perf_counter() - t0) / (2 * m_pairs)

    return timings


def autotune_bem_quadrature(
    *,
    target_rel_error: float | None = None,
    n_triangles: int | None = None,
    budget_fraction: float = 0.10,
    mesh_error_coeff: float = 5.0,
    device: str = "auto",
    dtype: str = "float64",
    kappa_A_inverse: float = 0.125,
    save_path: str | Path | None = None,
    load_if_exists: bool = False,
) -> BEMQuadratureProfile:
    """Hardware-aware quadrature auto-tuner: benchmarks timings & empirical error curves
    on the current machine and returns the minimum-time 3-tier quadrature schedule.

    If `target_rel_error` is omitted and `n_triangles` is provided, sets:
        target_rel_error = budget_fraction * (mesh_error_coeff / n_triangles)
    (calibrated to the O(N_tri^{-1}) = O(h^2) flat-triangle mesh discretization error,
     ensuring quadrature error stays below e.g. 10% of mesh error).
    """
    if load_if_exists and save_path is not None and Path(save_path).is_file():
        return BEMQuadratureProfile.from_json(save_path)

    dev = _resolve_device(device, 1024, auto_cuda_min_size=512)
    if target_rel_error is None:
        if n_triangles is None:
            target_rel_error = 1.0e-5
        else:
            # Conservative mesh error scaling ~ C / N_tri (typical inscribed/area O(h^2) curve)
            target_rel_error = max(1.0e-7, float(budget_fraction) * float(mesh_error_coeff) / max(float(n_triangles), 20.0))
    eps = float(target_rel_error)
    # Respect float32 precision floor
    if str(dtype).lower() in {"float32", "single", "fp32"}:
        eps = max(eps, 2.0e-6)

    # 1. Measure empirical per-pair wall-clock timings on this machine
    timings = benchmark_pair_timings(device=dev, dtype=dtype, kappa=kappa_A_inverse)

    # 2. Measure empirical error curves vs r/h on a real mesh
    probe_bins = [
        ("r=1.5", 1.3, 1.8),
        ("r=2.5", 2.2, 2.8),
        ("r=3.5", 3.2, 3.9),
        ("r=5.0", 4.6, 5.5),
        ("r=8.0", 7.3, 8.7),
        ("r=12.0", 11.0, 13.0),
        ("r=18.0", 16.5, 19.5),
        ("r=26.0", 24.0, 28.0),
    ]
    r_centers = np.array([1.5, 2.5, 3.5, 5.0, 8.0, 12.0, 18.0, 26.0], dtype=np.float64)
    geom, bins = sample_mesh_distance_bins(
        radius=10.0, subdivisions=8, distance_bins_r_over_h=probe_bins, samples_per_bin=24, seed=123
    )

    # Evaluate S and K relative errors for each candidate method at each r/h bin
    cand_med_orders = [2, 4, 5]
    err_1pt = np.zeros(len(probe_bins), dtype=np.float64)
    err_dun: dict[int, np.ndarray] = {p: np.zeros(len(probe_bins), dtype=np.float64) for p in cand_med_orders}

    for b_idx, (label, _, _) in enumerate(probe_bins):
        ii, jj = bins[label]
        S_ref, K_ref = _reference_pair_integrals(geom, ii, jj, kappa_A_inverse, duffy_n=12)
        S_norm = max(float(np.mean(np.abs(S_ref))), 1.0e-15)
        K_norm = max(float(np.mean(np.abs(K_ref))), 1.0e-15)

        S1, K1 = _eval_2tri_dunavant(geom, ii, jj, 1, kappa_A_inverse)
        err_1pt[b_idx] = max(
            float(np.mean(np.abs(S1 - S_ref))) / S_norm,
            float(np.mean(np.abs(K1 - K_ref))) / K_norm,
        )
        for p in cand_med_orders:
            Sp, Kp = _eval_2tri_dunavant(geom, ii, jj, p, kappa_A_inverse)
            err_dun[p][b_idx] = max(
                float(np.mean(np.abs(Sp - S_ref))) / S_norm,
                float(np.mean(np.abs(Kp - K_ref))) / K_norm,
            )

    # Choose near_outer_order for Tier 3 (calibrated to actual surface-integrated BEM energy error:
    # 3-pt + Wilton ~ 3e-3, 7-pt + Wilton ~ 2e-5..8e-5, 12-pt + Wilton < 5e-6)
    if eps <= 5.0e-6:
        near_outer_order = 6  # 12-pt Dunavant + exact Wilton
    elif eps <= 1.0e-3:
        near_outer_order = 5  # 7-pt Dunavant + exact Wilton
    else:
        near_outer_order = 2  # 3-pt Dunavant + exact Wilton

    def _first_safe_r(err_curve: np.ndarray, tol: float, fallback: float) -> float:
        ok = np.nonzero(err_curve <= tol)[0]
        if ok.size == 0:
            return fallback
        idx = int(ok[0])
        if idx == 0:
            return float(r_centers[0])
        # Log-linear interpolation between r[idx-1] and r[idx]
        e0, e1 = max(err_curve[idx - 1], 1.0e-16), max(err_curve[idx], 1.0e-16)
        r0, r1 = r_centers[idx - 1], r_centers[idx]
        if e0 <= tol:
            return float(r0)
        frac = (math.log(tol) - math.log(e0)) / min(math.log(e1) - math.log(e0), -1.0e-12)
        return float(np.clip(r0 + frac * (r1 - r0), r0, r1))

    # Optimal med_factor where 1-pt centroid already satisfies eps
    med_factor_opt = _first_safe_r(err_1pt, eps, fallback=32.0)

    # Compare candidate Tier-2 rules (1-pt only vs p=2 vs p=4 vs p=5) using measured hardware timings!
    # On a 2D closed surface of N triangles, characteristic diameter in units of h scales as ~ sqrt(N).
    D_ref = max(12.0, 0.9 * math.sqrt(float(n_triangles))) if n_triangles is not None else 24.0
    t_1pt = timings["1pt"]
    t_wil = timings[f"wilton_p{near_outer_order}"]

    best_cost = float("inf")
    best_cfg: tuple[float, float, int] = (3.0, med_factor_opt, 2)

    # Option A: Skip Tier 2 (pure 1-pt + Wilton)
    nf_no_med = max(1.8, med_factor_opt)
    frac_near_a = min(1.0, (nf_no_med / D_ref) ** 2)
    cost_a = frac_near_a * t_wil + t_1pt
    if cost_a < best_cost:
        best_cost = cost_a
        best_cfg = (nf_no_med, nf_no_med, 1)

    # Option B: 3-tier with med_order in {2, 4, 5}
    for p in cand_med_orders:
        nf_p = max(1.8, _first_safe_r(err_dun[p], eps, fallback=8.0))
        mf_p = max(nf_p, med_factor_opt)
        frac_near = min(1.0, (nf_p / D_ref) ** 2)
        frac_med = max(0.0, min(1.0, (mf_p / D_ref) ** 2) - frac_near)
        cost_p = t_1pt + frac_med * timings[f"dun_p{p}"] + frac_near * t_wil
        if cost_p < best_cost:
            best_cost = cost_p
            best_cfg = (nf_p, mf_p, p)

    profile = BEMQuadratureProfile(
        near_factor=round(best_cfg[0], 2),
        near_gap_factor=0.5,
        med_factor=round(best_cfg[1], 2),
        med_order=int(best_cfg[2]),
        near_outer_order=int(near_outer_order),
        use_adjacency_guard=True,
        target_rel_error=eps,
        device=dev,
        dtype=str(dtype),
        kappa_A_inverse=float(kappa_A_inverse),
        estimated_assembly_cost_rel=round(best_cost / max(t_1pt, 1.0e-12), 2),
        timings_us_per_pair={k: round(v, 4) for k, v in timings.items()},
    )
    if save_path is not None:
        profile.to_json(save_path)
    return profile
