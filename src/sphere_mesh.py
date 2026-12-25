from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .geometry import DielectricSphere


@dataclass(frozen=True)
class SphereMesh:
    """Watertight triangulated surface mesh for one or more disjoint dielectric spheres."""

    vertices: np.ndarray        # (V, 3) float64
    faces: np.ndarray           # (F, 3) int64
    triangles: np.ndarray       # (F, 3, 3) float64
    component_labels: np.ndarray  # (F,) int64 — sphere index for each triangle
    effective_radii: np.ndarray   # (N,) float64 — actual vertex radius used per sphere
    surface_areas: np.ndarray     # (N,) float64 — triangulated area per sphere
    volumes: np.ndarray           # (N,) float64 — triangulated signed volume per sphere


def _icosahedron_unit() -> tuple[np.ndarray, np.ndarray]:
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.asarray(
        [
            [-1.0,  phi,  0.0], [ 1.0,  phi,  0.0], [-1.0, -phi,  0.0], [ 1.0, -phi,  0.0],
            [ 0.0, -1.0,  phi], [ 0.0,  1.0,  phi], [ 0.0, -1.0, -phi], [ 0.0,  1.0, -phi],
            [ phi,  0.0, -1.0], [ phi,  0.0,  1.0], [-phi,  0.0, -1.0], [-phi,  0.0,  1.0],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.asarray(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _mesh_area_and_volume(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    tris = vertices[faces]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * float(np.sum(np.linalg.norm(cross, axis=1)))
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    return area, vol


def geodesic_icosphere(
    frequency: int,
    radius_A: float = 1.0,
    *,
    center_A: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    radius_correction: str = "volume",
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Generate a frequency-k geodesic icosphere with 20 * k^2 nearly equilateral triangles.

    Parameters
    ----------
    frequency : int
        Edge subdivision frequency k >= 1. Produces exactly 20 * k^2 faces and 10 * k^2 + 2 vertices.
    radius_A : float
        Target sphere radius in Angstroms.
    center_A : array-like of shape (3,)
        Sphere center coordinates.
    radius_correction : {'volume', 'area', 'none'}
        - 'volume': scales vertex radius so polyhedron volume equals (4/3) pi R^3 (eliminates O(h^2) inward bias).
        - 'area':   scales vertex radius so polyhedron area equals 4 pi R^2.
        - 'none':   vertices lie directly on sphere of radius R (inscribed polyhedron).

    Returns
    -------
    vertices, faces, effective_radius, area, volume
    """
    k = int(frequency)
    if k < 1:
        raise ValueError("frequency must be >= 1")
    R = float(radius_A)
    if R <= 0.0:
        raise ValueError("radius_A must be positive")
    corr = str(radius_correction).lower()
    if corr not in {"volume", "area", "none"}:
        raise ValueError("radius_correction must be 'volume', 'area', or 'none'")

    base_v, base_f = _icosahedron_unit()
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_list: list[np.ndarray] = []
    faces_list: list[tuple[int, int, int]] = []

    def get_vertex(p: np.ndarray) -> int:
        p_unit = p / np.linalg.norm(p)
        key = (int(round(p_unit[0] * 1e9)), int(round(p_unit[1] * 1e9)), int(round(p_unit[2] * 1e9)))
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts_list)
            verts_list.append(p_unit)
            vert_map[key] = idx
        return idx

    for f in base_f:
        v0, v1, v2 = base_v[f[0]], base_v[f[1]], base_v[f[2]]
        # Barycentric grid (i, j) with i >= 0, j >= 0, i + j <= k
        grid: dict[tuple[int, int], int] = {}
        for i in range(k + 1):
            for j in range(k + 1 - i):
                w0 = (k - i - j) / k
                w1 = i / k
                w2 = j / k
                p = w0 * v0 + w1 * v1 + w2 * v2
                grid[(i, j)] = get_vertex(p)
        for i in range(k):
            for j in range(k - i):
                a = grid[(i, j)]
                b = grid[(i + 1, j)]
                c = grid[(i, j + 1)]
                faces_list.append((a, b, c))
                if i + j < k - 1:
                    d = grid[(i + 1, j + 1)]
                    faces_list.append((b, d, c))

    verts_unit = np.asarray(verts_list, dtype=np.float64)
    faces = np.asarray(faces_list, dtype=np.int64)

    # Ensure strictly outward face orientation
    tris_u = verts_unit[faces]
    normals_u = np.cross(tris_u[:, 1] - tris_u[:, 0], tris_u[:, 2] - tris_u[:, 0])
    centroids_u = np.mean(tris_u, axis=1)
    flip = np.einsum("ij,ij->i", normals_u, centroids_u) < 0.0
    if np.any(flip):
        faces[flip] = faces[flip][:, [0, 2, 1]]

    unit_area, unit_vol = _mesh_area_and_volume(verts_unit, faces)
    if corr == "volume":
        scale = ((4.0 * math.pi / 3.0) / unit_vol) ** (1.0 / 3.0)
    elif corr == "area":
        scale = math.sqrt((4.0 * math.pi) / unit_area)
    else:
        scale = 1.0

    r_eff = R * scale
    center = np.asarray(center_A, dtype=np.float64).reshape(1, 3)
    verts = center + r_eff * verts_unit
    area = unit_area * (r_eff ** 2)
    vol = unit_vol * (r_eff ** 3)
    return verts, faces, r_eff, area, vol


def build_multisphere_mesh(
    spheres: Iterable[DielectricSphere],
    frequency: int | Iterable[int],
    *,
    radius_correction: str = "volume",
    check_disjoint: bool = True,
) -> SphereMesh:
    """Triangulate a collection of disjoint dielectric spheres into a unified multi-component mesh.

    Parameters
    ----------
    spheres : iterable of DielectricSphere
    frequency : int or sequence of int
        Either one uniform frequency k for all spheres (20*k^2 faces each), or per-sphere frequencies
        (e.g. proportional to sphere radius for uniform triangle edge length h across heterogeneous spheres!).
    radius_correction : {'volume', 'area', 'none'}
    check_disjoint : bool
        Verifies that effective bounding radii remain strictly non-overlapping.
    """
    sp_list = list(spheres)
    N = len(sp_list)
    if isinstance(frequency, (int, np.integer)):
        freqs = [int(frequency)] * N
    else:
        freqs = [int(f) for f in frequency]
        if len(freqs) != N:
            raise ValueError("frequency sequence must match number of spheres")

    verts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    eff_radii = np.empty(N, dtype=np.float64)
    areas = np.empty(N, dtype=np.float64)
    vols = np.empty(N, dtype=np.float64)

    v_offset = 0
    for j, sp in enumerate(sp_list):
        v, f, r_eff, area, vol = geodesic_icosphere(
            freqs[j],
            sp.radius_A,
            center_A=sp.center_A,
            radius_correction=radius_correction,
        )
        verts_all.append(v)
        faces_all.append(f + v_offset)
        labels_all.append(np.full(f.shape[0], j, dtype=np.int64))
        eff_radii[j] = r_eff
        areas[j] = area
        vols[j] = vol
        v_offset += v.shape[0]

    if check_disjoint and N > 1:
        centers = np.asarray([s.center_A for s in sp_list], dtype=np.float64)
        for i in range(N):
            for j in range(i + 1, N):
                dist = float(np.linalg.norm(centers[i] - centers[j]))
                if dist <= eff_radii[i] + eff_radii[j]:
                    raise ValueError(
                        f"Triangulated spheres {i} and {j} overlap after radius correction "
                        f"(dist={dist:.4f} <= r_eff_i + r_eff_j = {eff_radii[i] + eff_radii[j]:.4f}). "
                        "Use higher frequency or radius_correction='none'."
                    )

    vertices = np.vstack(verts_all)
    faces = np.vstack(faces_all)
    triangles = vertices[faces]
    labels = np.concatenate(labels_all)
    return SphereMesh(
        vertices=vertices,
        faces=faces,
        triangles=triangles,
        component_labels=labels,
        effective_radii=eff_radii,
        surface_areas=areas,
        volumes=vols,
    )
