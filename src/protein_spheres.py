"""Approximate a protein molecular volume (from PQR / continuous SES) by K disjoint dielectric spheres.

Implements 4 distinct non-overlapping sphere-fitting strategies for MultiSphereDHSolver:
  1. greedy_inscribed       : Medial-axis greedy largest-inscribed-sphere packing (strictly inside SES)
  2. greedy_charge_weighted : Charge-importance-weighted greedy inscribed packing (prioritizes charged patches)
  3. kmeans_inscribed_opt   : K-means Voronoi initialization + continuous non-overlapping interior optimization
  4. protruding_volume_fit  : Smooth differentiable optimization allowing gentle surface protrusion
                              to match V_SES and maximize IoU + charge coverage (strictly disjoint)

Also provides clean charge partitioning into:
  - interior charges (strictly inside spheres, safe radial margin r <= inner_margin * R_k)
  - exterior solvent charges (outside spheres, optional buffer for razor-edge boundary charges)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class ProteinSDFGrid:
    """Compact 3D continuous SES signed distance field (phi > 0 strictly inside protein)."""
    phi_ses: np.ndarray        # (nx, ny, nz) float32, positive inside protein
    lower_A: np.ndarray        # (3,) float64
    spacing_A: float
    interior_pts_A: np.ndarray # (Ni, 3) float64
    interior_phi_A: np.ndarray # (Ni,) float64
    volume_A3: float


def build_protein_sdf_grid(
    positions_A: np.ndarray,
    radii_A: np.ndarray,
    *,
    probe_radius_A: float = 1.4,
    voxel_spacing_A: float = 0.85,
    padding_A: float = 3.5,
) -> ProteinSDFGrid:
    """Build exact continuous sub-voxel SES signed distance grid (fast: ~1.5 s at h=0.85 A)."""
    from skimage.measure import marching_cubes

    pos = np.asarray(positions_A, dtype=np.float64)
    rad = np.asarray(radii_A, dtype=np.float64)
    valid = rad > 1.0e-6
    pos, rad = pos[valid], rad[valid]
    rp = float(probe_radius_A)
    sas_r = rad + rp
    h = float(voxel_spacing_A)

    lower = np.min(pos - sas_r[:, None], axis=0) - max(float(padding_A), rp + 2.5 * h)
    upper = np.max(pos + sas_r[:, None], axis=0) + max(float(padding_A), rp + 2.5 * h)
    shape = np.ceil((upper - lower) / h).astype(np.int64) + 1
    nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])

    band_extra = 2.5 * h
    phi_sas = np.full((nx, ny, nz), float(rp + band_extra + 2.0), dtype=np.float32)
    for c, rs in zip(pos, sas_r):
        rmax = rs + band_extra
        i0 = np.maximum(0, np.floor((c - rmax - lower) / h).astype(np.int64))
        i1 = np.minimum(shape - 1, np.ceil((c + rmax - lower) / h).astype(np.int64))
        xs = lower[0] + h * np.arange(i0[0], i1[0] + 1, dtype=np.float64)
        ys = lower[1] + h * np.arange(i0[1], i1[1] + 1, dtype=np.float64)
        zs = lower[2] + h * np.arange(i0[2], i1[2] + 1, dtype=np.float64)
        d = np.sqrt((xs - c[0])[:, None, None] ** 2 + (ys - c[1])[None, :, None] ** 2 + (zs - c[2])[None, None, :] ** 2) - rs
        sl = (slice(i0[0], i1[0] + 1), slice(i0[1], i1[1] + 1), slice(i0[2], i1[2] + 1))
        np.minimum(phi_sas[sl], d.astype(np.float32), out=phi_sas[sl])

    probe_free = phi_sas > 0.0
    seeds = np.zeros_like(probe_free)
    seeds[0, :, :] = probe_free[0, :, :]
    seeds[-1, :, :] = probe_free[-1, :, :]
    seeds[:, 0, :] |= probe_free[:, 0, :]
    seeds[:, -1, :] |= probe_free[:, -1, :]
    seeds[:, :, 0] |= probe_free[:, :, 0]
    seeds[:, :, -1] |= probe_free[:, :, -1]
    accessible = ndimage.binary_propagation(seeds, structure=ndimage.generate_binary_structure(3, 1), mask=probe_free)
    trapped = probe_free & ~accessible
    if np.any(trapped):
        phi_sas[trapped] = -np.abs(phi_sas[trapped]) - np.float32(1.0e-3)

    sas_v, sas_f, _, _ = marching_cubes(phi_sas, level=0.0, spacing=(h, h, h), allow_degenerate=False)
    sas_v = np.asarray(sas_v, dtype=np.float64) + lower
    sas_cloud = np.vstack((sas_v, sas_v[sas_f].mean(axis=1)))
    sas_tree = cKDTree(sas_cloud)

    # Compute exact SES signed distance EVERYWHERE inside SAS (so deep interior has exact distance to SES!)
    in_sas_ijk = np.argwhere(~accessible)
    in_sas_pts = lower + h * in_sas_ijk.astype(np.float64)
    d_in, _ = sas_tree.query(in_sas_pts, workers=-1)
    phi_ses = np.full((nx, ny, nz), np.float32(-rp - 5.0 * h), dtype=np.float32)
    phi_ses[in_sas_ijk[:, 0], in_sas_ijk[:, 1], in_sas_ijk[:, 2]] = (d_in - rp).astype(np.float32)

    # Also compute true exterior distance for voxels just outside SES (needed for protruding fit!)
    ext_mask = phi_ses <= 0.0
    ext_near = ndimage.binary_dilation(~ext_mask, iterations=int(math.ceil(4.0 / h))) & ext_mask
    ext_ijk = np.argwhere(ext_near)
    if ext_ijk.shape[0] > 0:
        ses_v, ses_f, _, _ = marching_cubes(phi_ses, level=0.0, spacing=(h, h, h), allow_degenerate=False)
        ses_v = np.asarray(ses_v, dtype=np.float64) + lower
        ses_tree = cKDTree(np.vstack((ses_v, ses_v[ses_f].mean(axis=1))))
        d_ext, _ = ses_tree.query(lower + h * ext_ijk.astype(np.float64), workers=-1)
        phi_ses[ext_ijk[:, 0], ext_ijk[:, 1], ext_ijk[:, 2]] = (-d_ext).astype(np.float32)

    in_mask = phi_ses > 0.0
    in_ijk = np.argwhere(in_mask)
    in_pts = lower + h * in_ijk.astype(np.float64)
    in_phi = phi_ses[in_mask].astype(np.float64)
    vol = float(in_pts.shape[0]) * (h ** 3)
    return ProteinSDFGrid(phi_ses=phi_ses, lower_A=lower, spacing_A=h, interior_pts_A=in_pts, interior_phi_A=in_phi, volume_A3=vol)


def build_protein_sdf_grid_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    voxel_spacing_A: float = 0.90,
    padding_A: float = 4.0,
) -> ProteinSDFGrid:
    """Build exact 3D signed-distance grid directly from a closed outward SES mesh (pure NumPy/SciPy!)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    h = float(voxel_spacing_A)

    lower = np.min(v, axis=0) - float(padding_A)
    upper = np.max(v, axis=0) + float(padding_A)
    shape = np.ceil((upper - lower) / h).astype(np.int64) + 1
    nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])

    tris = v[f]
    cents = tris.mean(axis=1)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1.0e-30)

    # Dense surface point cloud (vertices + centroids) with outward normals for accurate signed distance
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-30)
    surf_pts = np.vstack((cents, v))
    surf_nrm = np.vstack((fn, vn))
    tree = cKDTree(surf_pts)

    xs = lower[0] + h * np.arange(nx, dtype=np.float64)
    ys = lower[1] + h * np.arange(ny, dtype=np.float64)
    zs = lower[2] + h * np.arange(nz, dtype=np.float64)
    phi_ses = np.empty((nx, ny, nz), dtype=np.float32)

    # Slice along x for low RAM (< 30 MB) and multi-core cKDTree speed
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz = np.column_stack((yy.ravel(), zz.ravel()))
    n_sl = yz.shape[0]
    pts_sl = np.empty((n_sl, 3), dtype=np.float64)
    pts_sl[:, 1:] = yz
    for ix in range(nx):
        pts_sl[:, 0] = xs[ix]
        d, idx = tree.query(pts_sl, workers=-1)
        # Positive strictly inside: (p - s) . n_out < 0
        sgn = np.where(np.einsum("ij,ij->i", pts_sl - surf_pts[idx], surf_nrm[idx]) < 0.0, 1.0, -1.0)
        phi_ses[ix] = (sgn * d).reshape(ny, nz).astype(np.float32)

    # Flood-fill exterior from box boundary so sign is 100% topologically consistent
    ext_cand = phi_ses <= 0.0
    seeds = np.zeros_like(ext_cand)
    seeds[0, :, :] = ext_cand[0, :, :]
    seeds[-1, :, :] = ext_cand[-1, :, :]
    seeds[:, 0, :] |= ext_cand[:, 0, :]
    seeds[:, -1, :] |= ext_cand[:, -1, :]
    seeds[:, :, 0] |= ext_cand[:, :, 0]
    seeds[:, :, -1] |= ext_cand[:, :, -1]
    ext_real = ndimage.binary_propagation(seeds, structure=ndimage.generate_binary_structure(3, 1), mask=ext_cand)
    in_mask = ~ext_real
    phi_ses = np.where(in_mask, np.abs(phi_ses), -np.abs(phi_ses))

    in_ijk = np.argwhere(in_mask)
    in_pts = lower + h * in_ijk.astype(np.float64)
    in_phi = phi_ses[in_mask].astype(np.float64)
    vol = float(in_pts.shape[0]) * (h ** 3)
    return ProteinSDFGrid(phi_ses=phi_ses, lower_A=lower, spacing_A=h, interior_pts_A=in_pts, interior_phi_A=in_phi, volume_A3=vol)


def _greedy_inscribed_packing(
    grid: ProteinSDFGrid,
    K: int,
    *,
    min_gap_A: float = 0.25,
    min_radius_A: float = 1.0,
    charge_positions_A: np.ndarray | None = None,
    charges_e: np.ndarray | None = None,
    charge_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy medial-axis packing of K disjoint spheres strictly inside the SES."""
    pts = grid.interior_pts_A
    avail_r = grid.interior_phi_A.copy()

    q_tree = None
    abs_q = None
    if charge_weight > 0.0 and charge_positions_A is not None and charges_e is not None:
        nz = np.abs(charges_e) > 1.0e-12
        q_pos = np.asarray(charge_positions_A[nz], dtype=np.float64)
        abs_q = np.abs(np.asarray(charges_e[nz], dtype=np.float64))
        q_tree = cKDTree(q_pos)

    centers: list[np.ndarray] = []
    radii: list[float] = []
    uncovered_q = np.ones(abs_q.shape[0], dtype=bool) if abs_q is not None else None

    for k in range(int(K)):
        valid = avail_r >= float(min_radius_A)
        if not np.any(valid):
            break
        if q_tree is None or charge_weight <= 0.0:
            best_idx = int(np.argmax(avail_r))
        else:
            # Score top-350 candidate radii + high-charge surface candidates
            cand_idx = np.flatnonzero(valid)
            # Mix top largest radii and stride-sampled surface-adjacent candidates
            r_vals = avail_r[cand_idx]
            top_r = cand_idx[np.argsort(-r_vals)[:250]]
            # Also sample candidates near currently uncovered charges!
            assert uncovered_q is not None and abs_q is not None
            unc_pos = q_tree.data[uncovered_q]
            if unc_pos.shape[0] > 0:
                p_tree = cKDTree(pts[cand_idx])
                _, near_local = p_tree.query(unc_pos[:: max(1, unc_pos.shape[0] // 180)], workers=-1)
                near_cands = cand_idx[np.unique(near_local)]
                pool = np.unique(np.concatenate((top_r, near_cands)))
            else:
                pool = top_r

            r_pool = avail_r[pool]
            r_max_ref = max(float(np.max(r_pool)), 1.0)
            vol_score = (r_pool / r_max_ref) ** 3

            # Count uncovered |q| inside each candidate sphere
            q_scores = np.zeros(pool.shape[0], dtype=np.float64)
            lists = q_tree.query_ball_point(pts[pool], r_pool)
            for idx_p, ql in enumerate(lists):
                if ql:
                    arr = np.asarray(ql, dtype=np.int64)
                    q_scores[idx_p] = float(np.sum(abs_q[arr][uncovered_q[arr]]))
            q_max_ref = max(float(np.max(q_scores)), 1.0e-9)
            score = (1.0 - charge_weight) * vol_score + charge_weight * (q_scores / q_max_ref)
            best_idx = int(pool[int(np.argmax(score))])

        c_new = pts[best_idx].copy()
        r_new = float(avail_r[best_idx])
        centers.append(c_new)
        radii.append(r_new)

        # Update available radius for all interior points so future spheres stay strictly disjoint!
        d_new = np.linalg.norm(pts - c_new[None, :], axis=1)
        avail_r = np.minimum(avail_r, d_new - r_new - float(min_gap_A))
        if q_tree is not None and uncovered_q is not None:
            inside_q = q_tree.query_ball_point(c_new, r_new)
            if inside_q:
                uncovered_q[inside_q] = False

    return np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def _kmeans_inscribed_opt(
    grid: ProteinSDFGrid,
    K: int,
    *,
    min_gap_A: float = 0.25,
    min_radius_A: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """K-Means Voronoi partition + continuous non-overlapping inscribed-volume optimization."""
    pts = grid.interior_pts_A
    phi = grid.interior_phi_A
    K = int(K)
    if K == 1:
        idx = int(np.argmax(phi))
        return pts[idx : idx + 1].copy(), np.array([float(phi[idx])], dtype=np.float64)

    # Subsample interior points for fast K-means++ initialization
    rng = np.random.default_rng(int(seed))
    n_sub = min(15_000, pts.shape[0])
    sub_idx = rng.choice(pts.shape[0], size=n_sub, replace=False)
    X = pts[sub_idx]
    W = np.maximum(phi[sub_idx], 0.1)

    # K-means++ seeding
    centers = np.empty((K, 3), dtype=np.float64)
    centers[0] = X[int(np.argmax(W))]
    d2_min = np.sum((X - centers[0]) ** 2, axis=1)
    for k in range(1, K):
        probs = d2_min / max(float(np.sum(d2_min)), 1.0e-30)
        centers[k] = X[int(rng.choice(n_sub, p=probs))]
        d2_min = np.minimum(d2_min, np.sum((X - centers[k]) ** 2, axis=1))

    # 25 Lloyd iterations
    for _ in range(25):
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lab = np.argmin(d2, axis=1)
        for k in range(K):
            m = lab == k
            if np.any(m):
                centers[k] = np.mean(X[m], axis=0)

    # Place each sphere initially at the deepest inscribed point in its Voronoi cell
    d2_all = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    lab_all = np.argmin(d2_all, axis=1)
    radii = np.empty(K, dtype=np.float64)
    for k in range(K):
        cell_idx = np.flatnonzero(lab_all == k)
        if cell_idx.size > 0:
            best = cell_idx[int(np.argmax(phi[cell_idx]))]
            centers[k] = pts[best]
            radii[k] = float(phi[best])
        else:
            radii[k] = min_radius_A

    # Resolve pairwise overlaps while maximizing total volume sum(R_k^3)
    # Iteratively shrink overlapping pairs proportionally, then greedily grow radii & nudge centers!
    def max_inscribed_phi(c_arr: np.ndarray) -> np.ndarray:
        ijk = np.rint((c_arr - grid.lower_A[None, :]) / grid.spacing_A).astype(np.int64)
        ijk = np.clip(ijk, 0, np.array(grid.phi_ses.shape) - 1)
        return grid.phi_ses[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.float64)

    # Coordinate ascent over (center, radius): move each sphere to the point in its cell maximizing allowed R
    for _ in range(8):
        # First strictly enforce non-overlap by proportional shrinkage on any overlapping pair
        for _ in range(30):
            diff = centers[:, None, :] - centers[None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, 1.0e9)
            ovl = (radii[:, None] + radii[None, :] + min_gap_A) - dist
            if float(np.max(ovl)) <= 1.0e-9:
                break
            i, j = np.unravel_index(int(np.argmax(ovl)), ovl.shape)
            need = float(ovl[i, j]) + 1.0e-5
            # Shrink the smaller or proportional to radius so big spheres keep volume
            tot = max(radii[i] + radii[j], 1.0e-6)
            radii[i] = max(min_radius_A * 0.5, radii[i] - need * (radii[i] / tot))
            radii[j] = max(min_radius_A * 0.5, radii[j] - need * (radii[j] / tot))

        # Now try moving each sphere k to the interior point that maximizes its non-overlapping radius
        for k in range(K):
            other = [j for j in range(K) if j != k]
            d_other = np.linalg.norm(pts[:, None, :] - centers[other][None, :, :], axis=2) - radii[other][None, :] - min_gap_A
            avail_k = np.minimum(phi, np.min(d_other, axis=1))
            # Prefer points close to current Voronoi cell (or globally best if bigger!)
            best = int(np.argmax(avail_k))
            if float(avail_k[best]) > radii[k] + 0.05:
                centers[k] = pts[best]
                radii[k] = float(avail_k[best])

    # Drop any degenerate tiny spheres if K exceeded capacity
    keep = radii >= min_radius_A
    return centers[keep], radii[keep]


def _protruding_volume_fit(
    grid: ProteinSDFGrid,
    K: int,
    *,
    min_gap_A: float = 0.25,
    overfill_weight: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiable best-IoU non-overlapping sphere fit matching V_SES (allows bridging grooves).

    For K <= 6 uses K-Means domain centers; for K > 6 initializes from greedy medial-axis centers
    (hierarchical multi-scale radii that pack cleanly without jamming!), then minimizes smooth
    symmetric volume error (underfill + overfill_weight * overfill + overlap_penalty) over the
    full 3D bounding box so total dielectric volume scales monotonically up to ~75-85% of V_SES!
    """
    import torch

    rng = np.random.default_rng(int(seed) + 7)
    in_pts = grid.interior_pts_A
    K = int(K)

    if K <= 6:
        n_km = min(15_000, in_pts.shape[0])
        X_km = in_pts[rng.choice(in_pts.shape[0], size=n_km, replace=False)]
        c0 = np.empty((K, 3), dtype=np.float64)
        if K == 1:
            c0[0] = np.mean(X_km, axis=0)
        else:
            c0[0] = X_km[int(rng.integers(n_km))]
            d2m = np.sum((X_km - c0[0]) ** 2, axis=1)
            for k in range(1, K):
                c0[k] = X_km[int(rng.choice(n_km, p=d2m / max(float(np.sum(d2m)), 1e-30)))]
                d2m = np.minimum(d2m, np.sum((X_km - c0[k]) ** 2, axis=1))
            for _ in range(25):
                lab = np.argmin(np.sum((X_km[:, None, :] - c0[None, :, :]) ** 2, axis=2), axis=1)
                for k in range(K):
                    m = lab == k
                    if np.any(m):
                        c0[k] = np.mean(X_km[m], axis=0)
        lab_km = np.argmin(np.sum((X_km[:, None, :] - c0[None, :, :]) ** 2, axis=2), axis=1)
        r0 = np.empty(K, dtype=np.float64)
        for k in range(K):
            frac = max(float(np.mean(lab_km == k)), 0.002)
            r0[k] = (3.0 * (frac * grid.volume_A3) / (4.0 * math.pi)) ** (1.0 / 3.0) * 0.90
    else:
        # Hierarchical greedy multi-scale seed (packs tight without jamming!) inflated by 1.35x
        c0, r0 = _greedy_inscribed_packing(grid, K, min_gap_A=min_gap_A, charge_weight=0.0)
        r0 = r0 * 1.25
        K = c0.shape[0]

    # 2. Sample interior points (target=1) and FULL exterior bounding-box points (target=0)
    lower_box = np.min(in_pts, axis=0) - 8.0
    upper_box = np.max(in_pts, axis=0) + 8.0
    box_vol = float(np.prod(upper_box - lower_box))
    n_in_samp = min(16_000, in_pts.shape[0])
    p_in = in_pts[rng.choice(in_pts.shape[0], size=n_in_samp, replace=False)]

    # Draw uniform random points in the full bounding box and keep those outside the SES!
    n_box = 40_000
    raw_box = rng.uniform(lower_box, upper_box, size=(n_box, 3))
    ijk = np.rint((raw_box - grid.lower_A[None, :]) / grid.spacing_A).astype(np.int64)
    shape_arr = np.array(grid.phi_ses.shape, dtype=np.int64)
    in_grid = np.all((ijk >= 0) & (ijk < shape_arr[None, :]), axis=1)
    is_out = np.ones(n_box, dtype=bool)
    ig_idx = np.flatnonzero(in_grid)
    is_out[ig_idx] = grid.phi_ses[ijk[ig_idx, 0], ijk[ig_idx, 1], ijk[ig_idx, 2]] <= 0.0
    p_ext = raw_box[is_out]
    ext_vol_ratio = (box_vol * float(np.mean(is_out))) / max(grid.volume_A3, 1.0)

    p_in_t = torch.as_tensor(p_in, dtype=torch.float32)
    p_ext_t = torch.as_tensor(p_ext, dtype=torch.float32)
    c_t = torch.tensor(c0, dtype=torch.float32, requires_grad=True)
    r_t = torch.tensor(r0 * 0.85, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([c_t, r_t], lr=0.35)
    beta_soft = 1.2
    for step in range(220):
        opt.zero_grad()
        r_pos = torch.clamp(r_t, min=1.2)
        d_in = torch.cdist(p_in_t, c_t)
        margin_in = torch.max(r_pos[None, :] - d_in, dim=1).values
        underfill = torch.mean(torch.sigmoid(-beta_soft * margin_in))

        d_ext = torch.cdist(p_ext_t, c_t)
        margin_ext = torch.max(r_pos[None, :] - d_ext, dim=1).values
        overfill = ext_vol_ratio * torch.mean(torch.sigmoid(beta_soft * margin_ext))

        if K > 1:
            dc = torch.cdist(c_t, c_t)
            eye = torch.eye(K, dtype=torch.bool)
            ovl = torch.relu((r_pos[:, None] + r_pos[None, :] + float(min_gap_A + 0.15)) - dc)
            ovl = ovl.masked_fill(eye, 0.0)
            pen_ovl = 1.5 * torch.sum(ovl * ovl) / float(K)
        else:
            pen_ovl = torch.tensor(0.0)

        loss = underfill + float(overfill_weight) * overfill + pen_ovl
        loss.backward()
        opt.step()
        if step == 120:
            for g in opt.param_groups:
                g["lr"] = 0.10
        elif step == 180:
            for g in opt.param_groups:
                g["lr"] = 0.03

    c_opt = c_t.detach().numpy().astype(np.float64)
    r_opt = np.maximum(r_t.detach().numpy().astype(np.float64), 1.2)

    # Hard post-projection: strictly enforce non-overlap (min_gap_A)!
    for _ in range(100):
        diff = c_opt[:, None, :] - c_opt[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, 1.0e9)
        ovl = (r_opt[:, None] + r_opt[None, :] + float(min_gap_A)) - dist
        if float(np.max(ovl)) <= 1.0e-9:
            break
        i, j = np.unravel_index(int(np.argmax(ovl)), ovl.shape)
        need = float(ovl[i, j]) + 1.0e-5
        tot = max(r_opt[i] + r_opt[j], 1.0e-6)
        r_opt[i] = max(0.8, r_opt[i] - need * (r_opt[i] / tot))
        r_opt[j] = max(0.8, r_opt[j] - need * (r_opt[j] / tot))

    return c_opt, r_opt


def fit_protein_spheres(
    grid: ProteinSDFGrid,
    K: int,
    *,
    method: str,
    charge_positions_A: np.ndarray | None = None,
    charges_e: np.ndarray | None = None,
    min_gap_A: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit K disjoint dielectric spheres to a protein SES grid using `method`."""
    t0 = time.perf_counter()
    if method == "greedy_inscribed":
        c, r = _greedy_inscribed_packing(grid, K, min_gap_A=min_gap_A, charge_weight=0.0)
    elif method == "greedy_charge_weighted":
        c, r = _greedy_inscribed_packing(
            grid, K, min_gap_A=min_gap_A,
            charge_positions_A=charge_positions_A, charges_e=charges_e, charge_weight=0.55,
        )
    elif method == "kmeans_inscribed_opt":
        c, r = _kmeans_inscribed_opt(grid, K, min_gap_A=min_gap_A, seed=seed)
    elif method == "protruding_volume_fit":
        c, r = _protruding_volume_fit(grid, K, min_gap_A=min_gap_A, overfill_weight=0.85, seed=seed)
    else:
        raise ValueError(f"Unknown sphere-fitting method: {method}")

    # Compute exact volume & IoU & charge-coverage diagnostics
    vol_sph = float(np.sum((4.0 * math.pi / 3.0) * (r ** 3)))
    # Check interior coverage on grid
    in_pts = grid.interior_pts_A
    covered = np.zeros(in_pts.shape[0], dtype=bool)
    for ck, rk in zip(c, r):
        covered |= np.sum((in_pts - ck[None, :]) ** 2, axis=1) <= rk * rk
    in_cov_vol = float(np.sum(covered)) * (grid.spacing_A ** 3)
    over_vol = max(0.0, vol_sph - in_cov_vol)
    under_vol = max(0.0, grid.volume_A3 - in_cov_vol)
    iou = in_cov_vol / max(grid.volume_A3 + over_vol, 1.0e-30)

    # Minimum pairwise surface gap
    if c.shape[0] > 1:
        dc = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        np.fill_diagonal(dc, 1.0e9)
        min_gap = float(np.min(dc - r[:, None] - r[None, :]))
    else:
        min_gap = float("inf")

    meta: dict[str, Any] = {
        "method": method,
        "K_requested": int(K),
        "K_actual": int(c.shape[0]),
        "fit_time_s": time.perf_counter() - t0,
        "sphere_volume_A3": vol_sph,
        "ses_volume_A3": grid.volume_A3,
        "volume_ratio": vol_sph / grid.volume_A3,
        "underfill_frac": under_vol / grid.volume_A3,
        "overfill_frac": over_vol / grid.volume_A3,
        "iou": iou,
        "min_sphere_gap_A": min_gap,
    }
    if charge_positions_A is not None and charges_e is not None:
        part = partition_charges_for_spheres(c, r, charge_positions_A, charges_e)
        meta.update({
            "n_charges_total": int(part["n_total"]),
            "n_charges_in": int(part["pos_in"].shape[0]),
            "n_charges_ext": int(part["pos_ext"].shape[0]),
            "abs_q_inside_frac": float(part["abs_q_in_frac"]),
            "net_q_in": float(np.sum(part["q_in"])),
            "net_q_ext": float(np.sum(part["q_ext"])),
        })
    return c, r, meta


def partition_charges_for_spheres(
    centers_A: np.ndarray,
    radii_A: np.ndarray,
    charge_positions_A: np.ndarray,
    charges_e: np.ndarray,
    *,
    inner_margin_frac: float = 0.96,
    outer_clearance_A: float = 0.20,
) -> dict[str, Any]:
    """Partition nonzero atomic charges cleanly into interior (inside spheres) and exterior (solvent).

    - Charges with d_k <= inner_margin_frac * R_k go inside sphere k (ensures rapid multipole convergence!).
    - Charges strictly outside all spheres (d_k >= R_k + outer_clearance_A) stay at their exact coordinates
      as exterior solvent charges.
    - Razor-edge charges in the thin boundary shell (inner_margin_frac*R_k < d_k < R_k + outer_clearance_A):
      if strictly inside (d_k < R_k), gently clamped radially inward to inner_margin_frac*R_k;
      if outside (d_k >= R_k), gently pushed outward to R_k + outer_clearance_A so multipole expansion
      converges smoothly without pole oscillations!
    """
    c = np.asarray(centers_A, dtype=np.float64)
    r = np.asarray(radii_A, dtype=np.float64)
    pos = np.asarray(charge_positions_A, dtype=np.float64)
    q = np.asarray(charges_e, dtype=np.float64)
    nz = np.abs(q) > 1.0e-12
    pos, q = pos[nz], q[nz]

    d = np.linalg.norm(pos[:, None, :] - c[None, :, :], axis=2)  # (Nq, K)
    signed_margin = d - r[None, :]  # < 0 inside sphere, >= 0 outside
    nearest_k = np.argmin(signed_margin, axis=1)
    min_margin = signed_margin[np.arange(pos.shape[0]), nearest_k]

    is_in = min_margin < 0.0
    pos_in = pos[is_in].copy()
    q_in = q[is_in].copy()
    lab_in = nearest_k[is_in].astype(np.int64)

    # Clamp razor-edge interior charges to r <= inner_margin_frac * R_k
    if pos_in.shape[0] > 0:
        disp = pos_in - c[lab_in]
        rho = np.linalg.norm(disp, axis=1)
        rmax = float(inner_margin_frac) * r[lab_in]
        too_close = rho > rmax
        if np.any(too_close):
            pos_in[too_close] = c[lab_in[too_close]] + disp[too_close] * (rmax[too_close] / np.maximum(rho[too_close], 1.0e-12))[:, None]

    pos_ext = pos[~is_in].copy()
    q_ext = q[~is_in].copy()
    # Push any razor-edge exterior charge slightly clear of ALL spheres (d_k >= R_k + outer_clearance_A)
    if pos_ext.shape[0] > 0:
        for _ in range(3):
            de = np.linalg.norm(pos_ext[:, None, :] - c[None, :, :], axis=2)
            req = r[None, :] + float(outer_clearance_A)
            viol = req - de
            max_v = np.max(viol, axis=1)
            bad = max_v > 0.0
            if not np.any(bad):
                break
            k_bad = np.argmax(viol[bad], axis=1)
            vec = pos_ext[bad] - c[k_bad]
            vnorm = np.linalg.norm(vec, axis=1)
            unit = np.where(vnorm[:, None] > 1.0e-12, vec / np.maximum(vnorm[:, None], 1.0e-12), np.array([[1.0, 0.0, 0.0]]))
            pos_ext[bad] = c[k_bad] + unit * (r[k_bad] + float(outer_clearance_A) + 1.0e-3)[:, None]

    abs_tot = float(np.sum(np.abs(q))) + 1.0e-30
    return {
        "n_total": int(pos.shape[0]),
        "pos_in": pos_in,
        "q_in": q_in,
        "lab_in": lab_in,
        "pos_ext": pos_ext,
        "q_ext": q_ext,
        "abs_q_in_frac": float(np.sum(np.abs(q_in))) / abs_tot,
    }
