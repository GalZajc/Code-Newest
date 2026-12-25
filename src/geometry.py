from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DielectricSphere:
    center_A: tuple[float, float, float]
    radius_A: float
    epsilon_in: float
    name: str = "sphere"


@dataclass(frozen=True)
class FixedCharge:
    position_A: tuple[float, float, float]
    value_e: float
    sphere_index: int


def validate_disjoint_spheres(
    spheres: Iterable[DielectricSphere],
    *,
    minimum_gap_A: float = 0.0,
) -> list[DielectricSphere]:
    items = list(spheres)
    if not items:
        raise ValueError("at least one sphere is required")
    for idx, sphere in enumerate(items):
        if float(sphere.radius_A) <= 0.0:
            raise ValueError(f"sphere {idx} must have positive radius")
        if float(sphere.epsilon_in) <= 0.0:
            raise ValueError(f"sphere {idx} must have positive epsilon_in")
    centers = np.asarray([s.center_A for s in items], dtype=np.float64)
    radii = np.asarray([s.radius_A for s in items], dtype=np.float64)
    if centers.shape != (len(items), 3):
        raise ValueError("each sphere center must be a 3-vector")
    if len(items) > 1:
        diff = centers[:, None, :] - centers[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        min_req = radii[:, None] + radii[None, :] + float(minimum_gap_A)
        i_idx, j_idx = np.triu_indices(len(items), k=1)
        violations = np.flatnonzero(dist[i_idx, j_idx] <= min_req[i_idx, j_idx])
        if violations.size:
            k = int(violations[0])
            a, b = int(i_idx[k]), int(j_idx[k])
            raise ValueError(
                f"spheres {a} and {b} overlap or violate minimum gap: "
                f"d={dist[a, b]:.6g} <= R_a+R_b+gap={min_req[a, b]:.6g}"
            )
    return items


def charges_to_arrays(
    charges: Iterable[FixedCharge],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    items = list(charges)
    if not items:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.asarray([c.position_A for c in items], dtype=np.float64),
        np.asarray([c.value_e for c in items], dtype=np.float64),
        np.asarray([c.sphere_index for c in items], dtype=np.int64),
    )


def make_3d_sphere_cluster(
    N: int,
    radius_A: float,
    spacing_A: float,
    rng: np.random.Generator,
    jitter_fraction: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate N disjoint spheres on a compact 3D cubic lattice with slight jitter."""
    side = int(math.ceil(N ** (1.0 / 3.0)))
    pts = [
        [ix * spacing_A, iy * spacing_A, iz * spacing_A]
        for ix in range(side)
        for iy in range(side)
        for iz in range(side)
    ]
    pts_arr = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(pts_arr, axis=0)
    order = np.argsort(np.linalg.norm(pts_arr - centroid, axis=1))
    centers = pts_arr[order[:N]].copy()
    centers -= np.mean(centers, axis=0)
    max_jitter = jitter_fraction * (spacing_A - 2.0 * radius_A)
    if max_jitter > 0.0 and N > 1:
        centers += rng.uniform(-max_jitter, max_jitter, size=centers.shape)
    radii = np.full(N, float(radius_A), dtype=np.float64)
    return centers, radii


def make_random_charges(
    centers: np.ndarray,
    radii: np.ndarray,
    Nq: int,
    radius_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Nq point charges distributed uniformly inside the given spheres."""
    N = centers.shape[0]
    labels = np.arange(Nq, dtype=np.int64) % N
    dirs = rng.normal(size=(Nq, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    r_vals = float(radius_fraction) * radii[labels] * (rng.random(Nq) ** (1.0 / 3.0))
    positions = centers[labels] + dirs * r_vals[:, None]
    values = rng.normal(scale=0.8, size=(Nq,))
    return positions, values, labels
