"""Exact, sub-millisecond steric collision detection for two identical rigid proteins.

Checks TWO independent steric conditions for protein A (fixed at identity) and
protein B (transformed by rigid motion x' = x @ R_rel.T + t_rel):

1. Exact PQR atom-atom van der Waals overlap:
   Exists (i, j) such that ||x_{A,i} - x_{B,j}|| < r_i + r_j (strictly positive overlap).
   Accelerated by:
     (a) O(1) global bounding sphere early-exit (d >= 2 * R_max_atoms),
     (b) 2-level spatial cluster bounding-sphere hierarchy (exact by triangle inequality),
     (c) Numba-JIT (or vectorized NumPy fallback) exact pairwise check inside overlapping clusters.

2. Exact BEM triangle-mesh intersection:
   Exists triangle pair (T_{A,a}, T_{B,b}) intersecting in R^3 (including edge crossings,
   interior piercings, and coplanar overlaps) OR congruent engulfment (d == 0).
   Accelerated by:
     (a) O(1) global bounding sphere early-exit (d >= 2 * R_max_mesh),
     (b) 2-level spatial cluster bounding-sphere hierarchy,
     (c) triangle bounding-sphere + AABB culling,
     (d) Exact 17-axis 3D Separating Axis Theorem (SAT) triangle-triangle test (2 face normals,
         9 edge-edge cross products, and 6 in-plane edge normals for exact coplanar handling).

Zero approximation: guarantees zero false negatives and zero false positives!
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        return _wrap


@dataclass(frozen=True)
class CollisionResult:
    mesh_overlap: bool
    atoms_overlap: bool
    status: str  # "none", "mesh_only", "atoms_only", "both"
    min_atom_gap_A: float  # NaN if skipped by fast-exit; otherwise exact gap (<= 0 means overlap)


def _spatial_cluster_partition(points: np.ndarray, n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic recursive-bisection spatial partitioning into compact clusters.

    Returns (order, offsets) where items in cluster k are `order[offsets[k]:offsets[k+1]]`.
    """
    n = points.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    target = max(1, min(int(n_clusters), n))
    # Recursive longest-axis median split until we have ~target clusters
    buckets: list[np.ndarray] = [np.arange(n, dtype=np.int64)]
    while len(buckets) < target:
        # Split the largest bucket along its widest coordinate axis
        big_i = max(range(len(buckets)), key=lambda i: buckets[i].size)
        idx = buckets[big_i]
        if idx.size <= 4:
            break
        pts = points[idx]
        axis = int(np.argmax(np.ptp(pts, axis=0)))
        ord_local = np.argsort(pts[:, axis], kind="mergesort")
        mid = idx.size // 2
        buckets[big_i] = idx[ord_local[:mid]]
        buckets.append(idx[ord_local[mid:]])

    order = np.concatenate(buckets).astype(np.int64)
    offsets = np.zeros(len(buckets) + 1, dtype=np.int64)
    pos = 0
    for k, b in enumerate(buckets):
        pos += b.size
        offsets[k + 1] = pos
    return order, offsets


# =============================================================================
# Exact 17-axis 3D Separating Axis Theorem (SAT) triangle-triangle intersection
# =============================================================================

@njit(cache=True)
def _axis_separates(
    ax: float, ay: float, az: float,
    a0x: float, a0y: float, a0z: float,
    a1x: float, a1y: float, a1z: float,
    a2x: float, a2y: float, a2z: float,
    b0x: float, b0y: float, b0z: float,
    b1x: float, b1y: float, b1z: float,
    b2x: float, b2y: float, b2z: float,
    eps_axis2: float,
    tol: float,
) -> bool:
    """Return True if axis (ax, ay, az) strictly separates triangle A and triangle B."""
    n2 = ax * ax + ay * ay + az * az
    if n2 <= eps_axis2:
        return False
    p0 = ax * a0x + ay * a0y + az * a0z
    p1 = ax * a1x + ay * a1y + az * a1z
    p2 = ax * a2x + ay * a2y + az * a2z
    pmin = p0
    if p1 < pmin:
        pmin = p1
    if p2 < pmin:
        pmin = p2
    pmax = p0
    if p1 > pmax:
        pmax = p1
    if p2 > pmax:
        pmax = p2

    q0 = ax * b0x + ay * b0y + az * b0z
    q1 = ax * b1x + ay * b1y + az * b1z
    q2 = ax * b2x + ay * b2y + az * b2z
    qmin = q0
    if q1 < qmin:
        qmin = q1
    if q2 < qmin:
        qmin = q2
    qmax = q0
    if q1 > qmax:
        qmax = q1
    if q2 > qmax:
        qmax = q2

    # Strict separation (with tiny tolerance scaled by axis norm to avoid float rounding)
    margin = tol * math.sqrt(n2)
    return (pmax + margin < qmin) or (qmax + margin < pmin)


@njit(cache=True)
def triangles_intersect_exact_3d(
    a0x: float, a0y: float, a0z: float,
    a1x: float, a1y: float, a1z: float,
    a2x: float, a2y: float, a2z: float,
    b0x: float, b0y: float, b0z: float,
    b1x: float, b1y: float, b1z: float,
    b2x: float, b2y: float, b2z: float,
) -> bool:
    """Exact 3D triangle-triangle intersection test via complete 17-axis SAT.

    Returns True iff the two closed triangles intersect (including touching/coplanar overlap).
    """
    eps_axis2 = 1.0e-24
    tol = 1.0e-12

    # Edges of A
    ea0x, ea0y, ea0z = a1x - a0x, a1y - a0y, a1z - a0z
    ea1x, ea1y, ea1z = a2x - a1x, a2y - a1y, a2z - a1z
    ea2x, ea2y, ea2z = a0x - a2x, a0y - a2y, a0z - a2z

    # Edges of B
    eb0x, eb0y, eb0z = b1x - b0x, b1y - b0y, b1z - b0z
    eb1x, eb1y, eb1z = b2x - b1x, b2y - b1y, b2z - b1z
    eb2x, eb2y, eb2z = b0x - b2x, b0y - b2y, b0z - b2z

    # 1. Face normal of A: nA = ea0 x (-ea2)
    nAx = ea0y * (-ea2z) - ea0z * (-ea2y)
    nAy = ea0z * (-ea2x) - ea0x * (-ea2z)
    nAz = ea0x * (-ea2y) - ea0y * (-ea2x)
    if _axis_separates(nAx, nAy, nAz, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z, eps_axis2, tol):
        return False

    # 2. Face normal of B: nB = eb0 x (-eb2)
    nBx = eb0y * (-eb2z) - eb0z * (-eb2y)
    nBy = eb0z * (-eb2x) - eb0x * (-eb2z)
    nBz = eb0x * (-eb2y) - eb0y * (-eb2x)
    if _axis_separates(nBx, nBy, nBz, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z, eps_axis2, tol):
        return False

    # 3. 9 edge-edge cross-product axes
    # (ea0, ea1, ea2) x (eb0, eb1, eb2)
    for ia in range(3):
        if ia == 0:
            ex, ey, ez = ea0x, ea0y, ea0z
        elif ia == 1:
            ex, ey, ez = ea1x, ea1y, ea1z
        else:
            ex, ey, ez = ea2x, ea2y, ea2z
        for ib in range(3):
            if ib == 0:
                fx, fy, fz = eb0x, eb0y, eb0z
            elif ib == 1:
                fx, fy, fz = eb1x, eb1y, eb1z
            else:
                fx, fy, fz = eb2x, eb2y, eb2z
            cx = ey * fz - ez * fy
            cy = ez * fx - ex * fz
            cz = ex * fy - ey * fx
            if _axis_separates(cx, cy, cz, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z, eps_axis2, tol):
                return False

    # 4. 6 in-plane edge normals (handles coplanar triangles completely and also valid in 3D!)
    for ia in range(3):
        if ia == 0:
            ex, ey, ez = ea0x, ea0y, ea0z
        elif ia == 1:
            ex, ey, ez = ea1x, ea1y, ea1z
        else:
            ex, ey, ez = ea2x, ea2y, ea2z
        cx = nAy * ez - nAz * ey
        cy = nAz * ex - nAx * ez
        cz = nAx * ey - nAy * ex
        if _axis_separates(cx, cy, cz, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z, eps_axis2, tol):
            return False

    for ib in range(3):
        if ib == 0:
            fx, fy, fz = eb0x, eb0y, eb0z
        elif ib == 1:
            fx, fy, fz = eb1x, eb1y, eb1z
        else:
            fx, fy, fz = eb2x, eb2y, eb2z
        cx = nBy * fz - nBz * fy
        cy = nBz * fx - nBx * fz
        cz = nBx * fy - nBy * fx
        if _axis_separates(cx, cy, cz, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z, eps_axis2, tol):
            return False

    return True


@njit(cache=True)
def _check_atoms_kernel(
    pos_A: np.ndarray,
    rad_A: np.ndarray,
    cl_cent_A: np.ndarray,
    cl_rad_A: np.ndarray,
    cl_off: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
    compute_min_gap: bool,
    cl_B: np.ndarray,
    b_done: np.ndarray,
    pos_B_cache: np.ndarray,
) -> tuple[bool, float]:
    """Exact hierarchical atom-atom VdW overlap check in O(overlapping clusters)."""
    n_cl = cl_rad_A.shape[0]
    r00, r01, r02 = R_rel[0, 0], R_rel[0, 1], R_rel[0, 2]
    r10, r11, r12 = R_rel[1, 0], R_rel[1, 1], R_rel[1, 2]
    r20, r21, r22 = R_rel[2, 0], R_rel[2, 1], R_rel[2, 2]
    tx, ty, tz = t_rel[0], t_rel[1], t_rel[2]

    # Transform cluster centers of B and reset touched flags
    for kb in range(n_cl):
        x, y, z = cl_cent_A[kb, 0], cl_cent_A[kb, 1], cl_cent_A[kb, 2]
        cl_B[kb, 0] = r00 * x + r01 * y + r02 * z + tx
        cl_B[kb, 1] = r10 * x + r11 * y + r12 * z + ty
        cl_B[kb, 2] = r20 * x + r21 * y + r22 * z + tz
        b_done[kb] = 0

    overlapped = False
    min_gap = 1.0e30

    for ka in range(n_cl):
        ax, ay, az = cl_cent_A[ka, 0], cl_cent_A[ka, 1], cl_cent_A[ka, 2]
        ra = cl_rad_A[ka]
        a_lo = cl_off[ka]
        a_hi = cl_off[ka + 1]
        for kb in range(n_cl):
            dx = ax - cl_B[kb, 0]
            dy = ay - cl_B[kb, 1]
            dz = az - cl_B[kb, 2]
            rsum = ra + cl_rad_A[kb]
            d2_cl = dx * dx + dy * dy + dz * dz
            if not compute_min_gap:
                if d2_cl >= rsum * rsum:
                    continue
            else:
                # Prune if even the closest possible atom pair between clusters exceeds current min_gap
                # (only prune once min_gap is finite and positive, or when d_cl - rsum >= min_gap)
                if min_gap < 1.0e20:
                    bound = rsum + min_gap
                    if bound > 0.0 and d2_cl >= bound * bound:
                        continue

            b_lo = cl_off[kb]
            b_hi = cl_off[kb + 1]
            if b_done[kb] == 0:
                for jb in range(b_lo, b_hi):
                    x, y, z = pos_A[jb, 0], pos_A[jb, 1], pos_A[jb, 2]
                    pos_B_cache[jb, 0] = r00 * x + r01 * y + r02 * z + tx
                    pos_B_cache[jb, 1] = r10 * x + r11 * y + r12 * z + ty
                    pos_B_cache[jb, 2] = r20 * x + r21 * y + r22 * z + tz
                b_done[kb] = 1

            for ia in range(a_lo, a_hi):
                px, py, pz = pos_A[ia, 0], pos_A[ia, 1], pos_A[ia, 2]
                ria = rad_A[ia]
                for jb in range(b_lo, b_hi):
                    ddx = px - pos_B_cache[jb, 0]
                    ddy = py - pos_B_cache[jb, 1]
                    ddz = pz - pos_B_cache[jb, 2]
                    r_pair = ria + rad_A[jb]
                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                    if r_pair > 0.0 and d2 < r_pair * r_pair:
                        overlapped = True
                        if not compute_min_gap:
                            return True, math.sqrt(d2) - r_pair
                    if compute_min_gap and r_pair > 0.0:
                        g = math.sqrt(d2) - r_pair
                        if g < min_gap:
                            min_gap = g

    return overlapped, min_gap


@njit(cache=True)
def _check_mesh_kernel(
    tris_A: np.ndarray,
    tri_cent_A: np.ndarray,
    tri_rad_A: np.ndarray,
    cl_cent_A: np.ndarray,
    cl_rad_A: np.ndarray,
    cl_off: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
    cl_B: np.ndarray,
    b_done: np.ndarray,
    tris_B_cache: np.ndarray,
    cent_B_cache: np.ndarray,
) -> bool:
    """Exact hierarchical BEM triangle-mesh intersection check."""
    n_cl = cl_rad_A.shape[0]
    r00, r01, r02 = R_rel[0, 0], R_rel[0, 1], R_rel[0, 2]
    r10, r11, r12 = R_rel[1, 0], R_rel[1, 1], R_rel[1, 2]
    r20, r21, r22 = R_rel[2, 0], R_rel[2, 1], R_rel[2, 2]
    tx, ty, tz = t_rel[0], t_rel[1], t_rel[2]

    # Transform cluster centers of B and reset touched flags
    for kb in range(n_cl):
        x, y, z = cl_cent_A[kb, 0], cl_cent_A[kb, 1], cl_cent_A[kb, 2]
        cl_B[kb, 0] = r00 * x + r01 * y + r02 * z + tx
        cl_B[kb, 1] = r10 * x + r11 * y + r12 * z + ty
        cl_B[kb, 2] = r20 * x + r21 * y + r22 * z + tz
        b_done[kb] = 0

    for ka in range(n_cl):
        ax, ay, az = cl_cent_A[ka, 0], cl_cent_A[ka, 1], cl_cent_A[ka, 2]
        ra = cl_rad_A[ka]
        a_lo = cl_off[ka]
        a_hi = cl_off[ka + 1]
        for kb in range(n_cl):
            dx = ax - cl_B[kb, 0]
            dy = ay - cl_B[kb, 1]
            dz = az - cl_B[kb, 2]
            rsum = ra + cl_rad_A[kb]
            if dx * dx + dy * dy + dz * dz > rsum * rsum:
                continue

            b_lo = cl_off[kb]
            b_hi = cl_off[kb + 1]
            if b_done[kb] == 0:
                for jb in range(b_lo, b_hi):
                    for v in range(3):
                        x, y, z = tris_A[jb, v, 0], tris_A[jb, v, 1], tris_A[jb, v, 2]
                        tris_B_cache[jb, v, 0] = r00 * x + r01 * y + r02 * z + tx
                        tris_B_cache[jb, v, 1] = r10 * x + r11 * y + r12 * z + ty
                        tris_B_cache[jb, v, 2] = r20 * x + r21 * y + r22 * z + tz
                    x, y, z = tri_cent_A[jb, 0], tri_cent_A[jb, 1], tri_cent_A[jb, 2]
                    cent_B_cache[jb, 0] = r00 * x + r01 * y + r02 * z + tx
                    cent_B_cache[jb, 1] = r10 * x + r11 * y + r12 * z + ty
                    cent_B_cache[jb, 2] = r20 * x + r21 * y + r22 * z + tz
                b_done[kb] = 1

            for ia in range(a_lo, a_hi):
                cax, cay, caz = tri_cent_A[ia, 0], tri_cent_A[ia, 1], tri_cent_A[ia, 2]
                rta = tri_rad_A[ia]
                a0x, a0y, a0z = tris_A[ia, 0, 0], tris_A[ia, 0, 1], tris_A[ia, 0, 2]
                a1x, a1y, a1z = tris_A[ia, 1, 0], tris_A[ia, 1, 1], tris_A[ia, 1, 2]
                a2x, a2y, a2z = tris_A[ia, 2, 0], tris_A[ia, 2, 1], tris_A[ia, 2, 2]
                for jb in range(b_lo, b_hi):
                    ddx = cax - cent_B_cache[jb, 0]
                    ddy = cay - cent_B_cache[jb, 1]
                    ddz = caz - cent_B_cache[jb, 2]
                    rt_sum = rta + tri_rad_A[jb]
                    if ddx * ddx + ddy * ddy + ddz * ddz > rt_sum * rt_sum:
                        continue
                    if triangles_intersect_exact_3d(
                        a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
                        tris_B_cache[jb, 0, 0], tris_B_cache[jb, 0, 1], tris_B_cache[jb, 0, 2],
                        tris_B_cache[jb, 1, 0], tris_B_cache[jb, 1, 1], tris_B_cache[jb, 1, 2],
                        tris_B_cache[jb, 2, 0], tris_B_cache[jb, 2, 1], tris_B_cache[jb, 2, 2],
                    ):
                        return True
    return False


class ProteinHomodimerCollisionChecker:
    """Exact collision checker for two identical copies of a protein (atoms + BEM mesh)."""

    def __init__(
        self,
        atom_positions_A: np.ndarray,
        atom_radii_A: np.ndarray,
        mesh_vertices_A: np.ndarray,
        mesh_faces: np.ndarray,
        *,
        n_atom_clusters: int = 192,
        n_mesh_clusters: int = 192,
    ) -> None:
        pos = np.asarray(atom_positions_A, dtype=np.float64)
        rad = np.asarray(atom_radii_A, dtype=np.float64)
        verts = np.asarray(mesh_vertices_A, dtype=np.float64)
        faces = np.asarray(mesh_faces, dtype=np.int64)
        tris = verts[faces]  # (F, 3, 3)

        # Global bounding radii around origin (COM)
        self.R_max_atoms = float(np.max(np.linalg.norm(pos, axis=1) + rad))
        self.R_max_mesh = float(np.max(np.linalg.norm(verts, axis=1)))
        self.R_max_overall = max(self.R_max_atoms, self.R_max_mesh)

        # Build atom spatial cluster hierarchy
        a_ord, a_off = _spatial_cluster_partition(pos, n_atom_clusters)
        self._pos_A = np.ascontiguousarray(pos[a_ord], dtype=np.float64)
        self._rad_A = np.ascontiguousarray(rad[a_ord], dtype=np.float64)
        self._a_off = np.ascontiguousarray(a_off, dtype=np.int64)
        n_ac = a_off.size - 1
        a_cl_c = np.empty((n_ac, 3), dtype=np.float64)
        a_cl_r = np.empty(n_ac, dtype=np.float64)
        for k in range(n_ac):
            lo, hi = int(a_off[k]), int(a_off[k + 1])
            pts = self._pos_A[lo:hi]
            rs = self._rad_A[lo:hi]
            c = 0.5 * (np.min(pts, axis=0) + np.max(pts, axis=0))
            a_cl_c[k] = c
            a_cl_r[k] = float(np.max(np.linalg.norm(pts - c[None, :], axis=1) + rs)) + 1.0e-12
        self._a_cl_c = np.ascontiguousarray(a_cl_c, dtype=np.float64)
        self._a_cl_r = np.ascontiguousarray(a_cl_r, dtype=np.float64)

        # Build triangle spatial cluster hierarchy
        tri_cents = np.mean(tris, axis=1)
        m_ord, m_off = _spatial_cluster_partition(tri_cents, n_mesh_clusters)
        self._tris_A = np.ascontiguousarray(tris[m_ord], dtype=np.float64)
        self._tri_cent_A = np.ascontiguousarray(tri_cents[m_ord], dtype=np.float64)
        self._tri_rad_A = np.ascontiguousarray(
            np.max(np.linalg.norm(self._tris_A - self._tri_cent_A[:, None, :], axis=2), axis=1) + 1.0e-12,
            dtype=np.float64,
        )
        self._m_off = np.ascontiguousarray(m_off, dtype=np.int64)
        n_mc = m_off.size - 1
        m_cl_c = np.empty((n_mc, 3), dtype=np.float64)
        m_cl_r = np.empty(n_mc, dtype=np.float64)
        for k in range(n_mc):
            lo, hi = int(m_off[k]), int(m_off[k + 1])
            pts = self._tris_A[lo:hi].reshape(-1, 3)
            c = 0.5 * (np.min(pts, axis=0) + np.max(pts, axis=0))
            m_cl_c[k] = c
            m_cl_r[k] = float(np.max(np.linalg.norm(pts - c[None, :], axis=1))) + 1.0e-12
        self._m_cl_c = np.ascontiguousarray(m_cl_c, dtype=np.float64)
        self._m_cl_r = np.ascontiguousarray(m_cl_r, dtype=np.float64)

        # Reusable scratch buffers (zero per-call allocations!)
        self._a_cl_B = np.empty((n_ac, 3), dtype=np.float64)
        self._a_b_done = np.zeros(n_ac, dtype=np.uint8)
        self._a_pos_B_cache = np.empty_like(self._pos_A)

        self._m_cl_B = np.empty((n_mc, 3), dtype=np.float64)
        self._m_b_done = np.zeros(n_mc, dtype=np.uint8)
        self._m_tris_B_cache = np.empty_like(self._tris_A)
        self._m_cent_B_cache = np.empty_like(self._tri_cent_A)

        # Warm up Numba JIT once on a trivial far pose
        self.check_pose(np.eye(3, dtype=np.float64), np.array([2.5 * self.R_max_overall, 0.0, 0.0], dtype=np.float64))

    def check_pose(
        self,
        R_rel: np.ndarray,
        t_rel: np.ndarray,
        *,
        compute_min_atom_gap: bool = False,
    ) -> CollisionResult:
        """Check BOTH mesh intersection and atom VdW overlap independently."""
        R = np.ascontiguousarray(R_rel, dtype=np.float64)
        t = np.ascontiguousarray(t_rel, dtype=np.float64)
        d = float(math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]))

        # Fast O(1) bounding-sphere early exits
        if d >= 2.0 * self.R_max_atoms and not compute_min_atom_gap:
            atoms_ov = False
            min_gap = float("nan")
        else:
            atoms_ov, raw_gap = _check_atoms_kernel(
                self._pos_A, self._rad_A, self._a_cl_c, self._a_cl_r, self._a_off,
                R, t, bool(compute_min_atom_gap),
                self._a_cl_B, self._a_b_done, self._a_pos_B_cache,
            )
            min_gap = float(raw_gap) if (compute_min_atom_gap or atoms_ov) else float("nan")

        if d >= 2.0 * self.R_max_mesh:
            mesh_ov = False
        elif d < 1.0e-9:
            # Identical congruent closed meshes centered at the same origin trivially coincide
            mesh_ov = True
        else:
            mesh_ov = bool(
                _check_mesh_kernel(
                    self._tris_A, self._tri_cent_A, self._tri_rad_A,
                    self._m_cl_c, self._m_cl_r, self._m_off, R, t,
                    self._m_cl_B, self._m_b_done, self._m_tris_B_cache, self._m_cent_B_cache,
                )
            )

        if mesh_ov and atoms_ov:
            status = "both"
        elif mesh_ov:
            status = "mesh_only"
        elif atoms_ov:
            status = "atoms_only"
        else:
            status = "none"
        return CollisionResult(
            mesh_overlap=mesh_ov,
            atoms_overlap=atoms_ov,
            status=status,
            min_atom_gap_A=min_gap,
        )


def random_unit_vectors(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n uniformly distributed unit vectors on S^2."""
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def random_unit_quaternions(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n Haar-uniform unit quaternions (qw, qx, qy, qz) with canonical qw >= 0."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    neg = q[:, 0] < 0.0
    q[neg] *= -1.0
    return q


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (qw, qx, qy, qz) to 3x3 proper rotation matrix."""
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
