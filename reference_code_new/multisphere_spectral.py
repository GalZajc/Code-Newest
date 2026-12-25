from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import linalg, special

from .pb_reference_fvm import DielectricSphere, FixedCharge, validate_disjoint_spheres

try:
	import torch
except ImportError:  # pragma: no cover - the NumPy/SciPy backend remains usable
	torch = None


FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True)
class HarmonicIndex:
	degree: int
	order: int


@dataclass
class SpectralSolution:
	exterior_coefficients: np.ndarray
	interior_reaction_coefficients: np.ndarray
	relative_projected_residual: np.ndarray


@dataclass
class InteractionCorrection:
	"""Change from isolated spheres caused only by their mutual polarization."""

	solution: SpectralSolution
	incident_response_matrix: np.ndarray


def harmonic_indices(maximum_order: int) -> list[HarmonicIndex]:
	if int(maximum_order) < 0:
		raise ValueError("maximum_order must be nonnegative")
	return [
		HarmonicIndex(degree, order)
		for degree in range(int(maximum_order) + 1)
		for order in range(-degree, degree + 1)
	]


def angular_quadrature(
	maximum_order: int,
	*,
	polar_points: int | None = None,
	azimuthal_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Tensor-product Gauss--Legendre/periodic rule on the unit sphere."""
	order = int(maximum_order)
	n_polar = int(polar_points or max(2 * order + 3, 8))
	n_azimuthal = int(azimuthal_points or max(4 * order + 6, 16))
	cos_polar, polar_weights = np.polynomial.legendre.leggauss(n_polar)
	azimuth = 2.0 * math.pi * np.arange(n_azimuthal) / n_azimuthal
	radial_xy = np.sqrt(np.maximum(0.0, 1.0 - cos_polar * cos_polar))
	directions = np.stack(
		(
			(radial_xy[:, None] * np.cos(azimuth)[None, :]).reshape(-1),
			(radial_xy[:, None] * np.sin(azimuth)[None, :]).reshape(-1),
			np.repeat(cos_polar, n_azimuthal),
		),
		axis=1,
	)
	weights = np.repeat(polar_weights, n_azimuthal) * (2.0 * math.pi / n_azimuthal)
	return directions, weights


def real_spherical_harmonics(
	directions: np.ndarray,
	indices: Iterable[HarmonicIndex],
) -> np.ndarray:
	index_list = list(indices)
	direction = np.asarray(directions, dtype=np.float64)
	if direction.ndim != 2 or direction.shape[1] != 3:
		raise ValueError("directions must have shape (points, 3)")
	norm = np.linalg.norm(direction, axis=1)
	if np.any(norm <= 0.0):
		raise ValueError("spherical-harmonic directions must be nonzero")
	unit = direction / norm[:, None]
	polar = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
	azimuth = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2.0 * math.pi)
	maximum_degree = max((index.degree for index in index_list), default=0)
	complete_basis = index_list == harmonic_indices(maximum_degree)
	all_values = None
	if complete_basis and hasattr(special, "sph_harm_y_all"):
		all_values = special.sph_harm_y_all(
			maximum_degree,
			maximum_degree,
			polar,
			azimuth,
		)
	columns: list[np.ndarray] = []
	for index in index_list:
		degree = int(index.degree)
		order = int(index.order)
		if all_values is not None:
			complex_value = all_values[degree, abs(order)]
		elif order == 0:
			complex_value = special.sph_harm_y(degree, 0, polar, azimuth)
		else:
			complex_value = special.sph_harm_y(degree, abs(order), polar, azimuth)
		if order == 0:
			value = complex_value.real
		elif order > 0:
			value = math.sqrt(2.0) * ((-1.0) ** order) * complex_value.real
		else:
			value = math.sqrt(2.0) * ((-1.0) ** order) * complex_value.imag
		columns.append(np.asarray(value, dtype=np.float64))
	return np.column_stack(columns)


def _outgoing_radial_ratio(
	degree: int,
	radius_A: np.ndarray,
	source_radius_A: float,
	kappa_A_inverse: float,
) -> np.ndarray:
	radius = np.asarray(radius_A, dtype=np.float64)
	if float(kappa_A_inverse) <= 1.0e-14:
		return (float(source_radius_A) / radius) ** (int(degree) + 1)
	numerator = special.spherical_kn(int(degree), float(kappa_A_inverse) * radius)
	denominator = special.spherical_kn(
		int(degree),
		float(kappa_A_inverse) * float(source_radius_A),
	)
	return numerator / denominator


def _outgoing_self_normal_derivative(
	degree: int,
	radius_A: float,
	kappa_A_inverse: float,
) -> float:
	if float(kappa_A_inverse) <= 1.0e-14:
		return -(int(degree) + 1.0) / float(radius_A)
	x = float(kappa_A_inverse) * float(radius_A)
	return float(kappa_A_inverse) * float(
		special.spherical_kn(int(degree), x, derivative=True)
		/ special.spherical_kn(int(degree), x)
	)


def outgoing_basis(
	points_A: np.ndarray,
	center_A: np.ndarray,
	radius_A: float,
	kappa_A_inverse: float,
	indices: list[HarmonicIndex],
) -> np.ndarray:
	displacement = np.asarray(points_A, dtype=np.float64) - np.asarray(center_A)[None, :]
	distance = np.linalg.norm(displacement, axis=1)
	if np.any(distance <= 0.0):
		raise ValueError("outgoing basis is singular at its expansion center")
	angular = real_spherical_harmonics(displacement, indices)
	result = np.empty_like(angular)
	degrees = np.asarray([index.degree for index in indices], dtype=np.int64)
	for degree in np.unique(degrees):
		selected = degrees == degree
		result[:, selected] = angular[:, selected] * _outgoing_radial_ratio(
			int(degree),
			distance,
			radius_A,
			kappa_A_inverse,
		)[:, None]
	return result


def regular_basis(
	points_A: np.ndarray,
	center_A: np.ndarray,
	radius_A: float,
	indices: list[HarmonicIndex],
) -> np.ndarray:
	displacement = np.asarray(points_A, dtype=np.float64) - np.asarray(center_A)[None, :]
	distance = np.linalg.norm(displacement, axis=1)
	directions = displacement.copy()
	zero = distance <= 1.0e-15
	directions[zero] = np.asarray([0.0, 0.0, 1.0])
	angular = real_spherical_harmonics(directions, indices)
	result = np.empty_like(angular)
	degrees = np.asarray([index.degree for index in indices], dtype=np.int64)
	for degree in np.unique(degrees):
		selected = degrees == degree
		if degree == 0:
			result[:, selected] = angular[:, selected]
		else:
			result[:, selected] = angular[:, selected] * (
				(distance / float(radius_A)) ** int(degree)
			)[:, None]
	return result


def isolated_exterior_coefficient_matrix(
	charge_positions_A: np.ndarray,
	sphere: DielectricSphere,
	*,
	epsilon_out: float,
	kappa_A_inverse: float,
	coulomb_prefactor_kJ_mol_A_e2: float,
	maximum_order: int,
) -> np.ndarray:
	"""Analytic isolated-sphere outgoing coefficients for unit point charges.

	The returned matrix has one column per charge.  It avoids surface
	quadrature of the singular near-boundary Coulomb field and can therefore be
	computed to a substantially higher source order than the coupled response.
	"""
	positions = np.asarray(charge_positions_A, dtype=np.float64)
	if positions.ndim != 2 or positions.shape[1] != 3:
		raise ValueError("charge_positions_A must have shape (charges, 3)")
	center = np.asarray(sphere.center_A, dtype=np.float64)
	displacement = positions - center[None, :]
	radial_distance = np.linalg.norm(displacement, axis=1)
	if np.any(radial_distance >= float(sphere.radius_A)):
		raise ValueError("every fixed charge must lie strictly inside its sphere")
	indices = harmonic_indices(int(maximum_order))
	angular = np.zeros((positions.shape[0], len(indices)), dtype=np.float64)
	noncentral = radial_distance > 1.0e-15
	if np.any(noncentral):
		angular[noncentral] = real_spherical_harmonics(displacement[noncentral], indices)
	central = ~noncentral
	if np.any(central):
		angular[central, 0] = 1.0 / math.sqrt(FOUR_PI)
	radius = float(sphere.radius_A)
	coefficients = np.empty((len(indices), positions.shape[0]), dtype=np.float64)
	for column, index in enumerate(indices):
		degree = int(index.degree)
		coulomb_boundary = (
			float(coulomb_prefactor_kJ_mol_A_e2)
			/ float(sphere.epsilon_in)
			* FOUR_PI
			/ (2 * degree + 1)
			* radial_distance**degree
			/ radius ** (degree + 1)
			* angular[:, column]
		)
		outgoing_derivative = _outgoing_self_normal_derivative(
			degree,
			radius,
			float(kappa_A_inverse),
		)
		denominator = (
			float(epsilon_out) * outgoing_derivative
			- float(sphere.epsilon_in) * degree / radius
		)
		coefficients[column] = (
			-float(sphere.epsilon_in)
			* (2 * degree + 1)
			/ radius
			* coulomb_boundary
			/ denominator
		)
	return coefficients


class MultiSphereSpectralSolver:
	"""Coupled spherical-harmonic LPB solver for disjoint dielectric spheres.

	The exterior field is a sum of outgoing Yukawa multipoles. Each sphere has
	an independent regular Laplace reaction expansion inside. Projected
	continuity of potential and dielectric displacement produces one dense,
	geometry-only matrix. Reusing its LU factorization makes new charge vectors
	very cheap.
	"""

	def __init__(
		self,
		spheres: Iterable[DielectricSphere],
		*,
		epsilon_out: float,
		kappa_A_inverse: float,
		coulomb_prefactor_kJ_mol_A_e2: float,
		maximum_order: int = 5,
		polar_points: int | None = None,
		azimuthal_points: int | None = None,
		cross_derivative_step_fraction: float = 2.0e-5,
		device: str = "auto",
		auto_cuda_minimum_system_size: int = 500,
	) -> None:
		self.spheres = list(spheres)
		if not self.spheres:
			raise ValueError("at least one sphere is required")
		validate_disjoint_spheres(self.spheres)
		self.epsilon_out = float(epsilon_out)
		self.kappa = float(kappa_A_inverse)
		self.coulomb_prefactor = float(coulomb_prefactor_kJ_mol_A_e2)
		if self.epsilon_out <= 0.0 or self.kappa < 0.0 or self.coulomb_prefactor <= 0.0:
			raise ValueError("invalid physical parameters")
		self.maximum_order = int(maximum_order)
		self.indices = harmonic_indices(self.maximum_order)
		self.harmonics_per_sphere = len(self.indices)
		self.coefficient_count = len(self.spheres) * self.harmonics_per_sphere
		self.system_size = 2 * self.coefficient_count
		self.degrees = np.asarray([index.degree for index in self.indices], dtype=np.float64)
		self.directions, self.angular_weights = angular_quadrature(
			self.maximum_order,
			polar_points=polar_points,
			azimuthal_points=azimuthal_points,
		)
		self.angular_values = real_spherical_harmonics(self.directions, self.indices)
		self.projector = self.angular_values.T * self.angular_weights[None, :]
		gram = self.projector @ self.angular_values
		self.maximum_angular_orthogonality_error = float(
			np.max(np.abs(gram - np.eye(self.harmonics_per_sphere)))
		)
		if self.maximum_angular_orthogonality_error > 5.0e-11:
			raise FloatingPointError("angular quadrature does not resolve the harmonic basis")
		self.cross_derivative_step = float(cross_derivative_step_fraction) * min(
			sphere.radius_A for sphere in self.spheres
		)
		if self.cross_derivative_step <= 0.0:
			raise ValueError("cross_derivative_step_fraction must be positive")
		assembly_start = time.perf_counter()
		self.system_matrix, self.surface_evaluation = self._assemble_system()
		self.assembly_seconds = time.perf_counter() - assembly_start
		self._configure_backend(device, int(auto_cuda_minimum_system_size))
		factor_start = time.perf_counter()
		self._factorize()
		self.factorization_seconds = time.perf_counter() - factor_start

	def _coefficient_slice(self, sphere_index: int) -> slice:
		start = int(sphere_index) * self.harmonics_per_sphere
		return slice(start, start + self.harmonics_per_sphere)

	def _assemble_system(self) -> tuple[np.ndarray, list[np.ndarray]]:
		matrix = np.zeros((self.system_size, self.system_size), dtype=np.float64)
		surface_evaluation: list[np.ndarray] = []
		identity = np.eye(self.harmonics_per_sphere)
		for target_index, target in enumerate(self.spheres):
			row = self._coefficient_slice(target_index)
			flux_row = slice(
				self.coefficient_count + row.start,
				self.coefficient_count + row.stop,
			)
			points = np.asarray(target.center_A)[None, :] + target.radius_A * self.directions
			normals = self.directions
			target_surface_matrix = np.zeros(
				(self.directions.shape[0], self.coefficient_count),
				dtype=np.float64,
			)
			for source_index, source in enumerate(self.spheres):
				column = self._coefficient_slice(source_index)
				if source_index == target_index:
					potential_projection = identity
					derivative_values = self.angular_values * np.asarray(
						[
							_outgoing_self_normal_derivative(
								index.degree,
								source.radius_A,
								self.kappa,
							)
							for index in self.indices
						],
						dtype=np.float64,
					)[None, :]
					derivative_projection = self.projector @ derivative_values
					values = self.angular_values
				else:
					values = outgoing_basis(
						points,
						np.asarray(source.center_A),
						source.radius_A,
						self.kappa,
						self.indices,
					)
					step = self.cross_derivative_step
					plus = outgoing_basis(
						points + step * normals,
						np.asarray(source.center_A),
						source.radius_A,
						self.kappa,
						self.indices,
					)
					minus = outgoing_basis(
						points - step * normals,
						np.asarray(source.center_A),
						source.radius_A,
						self.kappa,
						self.indices,
					)
					potential_projection = self.projector @ values
					derivative_projection = self.projector @ ((plus - minus) / (2.0 * step))
				matrix[row, column] = potential_projection
				matrix[flux_row, column] = self.epsilon_out * derivative_projection
				target_surface_matrix[:, column] = values
			interior_column = slice(
				self.coefficient_count + row.start,
				self.coefficient_count + row.stop,
			)
			matrix[row, interior_column] = -identity
			matrix[flux_row, interior_column] = -target.epsilon_in * np.diag(
				self.degrees / target.radius_A
			)
			surface_evaluation.append(target_surface_matrix)
		return matrix, surface_evaluation

	def _configure_backend(self, requested: str, auto_cuda_minimum_system_size: int) -> None:
		name = str(requested).lower()
		if name == "auto":
			use_cuda = bool(
				torch is not None
				and torch.cuda.is_available()
				and self.system_size >= int(auto_cuda_minimum_system_size)
			)
			name = "cuda" if use_cuda else "cpu"
		if name not in {"cpu", "cuda"}:
			raise ValueError("device must be cpu, cuda, or auto")
		if name == "cuda" and (torch is None or not torch.cuda.is_available()):
			raise RuntimeError("CUDA was requested but is unavailable")
		self.device = name

	def _factorize(self) -> None:
		tiny = np.finfo(np.float64).eps
		column_norm = np.maximum(np.linalg.norm(self.system_matrix, axis=0), tiny)
		self.column_scale = 1.0 / column_norm
		column_scaled = self.system_matrix * self.column_scale[None, :]
		row_norm = np.maximum(np.linalg.norm(column_scaled, axis=1), tiny)
		self.row_scale = 1.0 / row_norm
		self.scaled_system_matrix = self.row_scale[:, None] * column_scaled
		if self.device == "cuda":
			assert torch is not None
			self._torch_matrix = torch.as_tensor(
				self.scaled_system_matrix,
				device="cuda",
				dtype=torch.float64,
			)
			self._torch_lu, self._torch_pivots = torch.linalg.lu_factor(self._torch_matrix)
			torch.cuda.synchronize()
		else:
			self._scipy_lu = linalg.lu_factor(self.scaled_system_matrix)

	@property
	def scaled_condition_number(self) -> float:
		if not hasattr(self, "_scaled_condition_number"):
			self._scaled_condition_number = float(np.linalg.cond(self.scaled_system_matrix))
		return self._scaled_condition_number

	def solve_linear(self, right_hand_side: np.ndarray) -> np.ndarray:
		rhs = np.asarray(right_hand_side, dtype=np.float64)
		vector_input = rhs.ndim == 1
		if vector_input:
			rhs = rhs[None, :]
		if rhs.ndim != 2 or rhs.shape[1] != self.system_size:
			raise ValueError(f"right_hand_side must have shape (batch, {self.system_size})")
		scaled_rhs = self.row_scale[:, None] * rhs.T
		if self.device == "cuda":
			assert torch is not None
			tensor_rhs = torch.as_tensor(scaled_rhs, device="cuda", dtype=torch.float64)
			solved = torch.linalg.lu_solve(self._torch_lu, self._torch_pivots, tensor_rhs)
			result = (torch.as_tensor(self.column_scale, device="cuda")[:, None] * solved).T
			torch.cuda.synchronize()
			output = result.detach().cpu().numpy()
		else:
			solved = linalg.lu_solve(self._scipy_lu, scaled_rhs)
			output = (self.column_scale[:, None] * solved).T
		return output[0] if vector_input else output

	def source_response_matrix(
		self,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
	) -> np.ndarray:
		positions = np.asarray(charge_positions_A, dtype=np.float64)
		labels = np.asarray(charge_sphere_indices, dtype=np.int64)
		if positions.ndim != 2 or positions.shape[1] != 3:
			raise ValueError("charge_positions_A must have shape (charges, 3)")
		if labels.shape != (positions.shape[0],):
			raise ValueError("charge_sphere_indices must have one entry per charge")
		response = np.zeros((self.system_size, positions.shape[0]), dtype=np.float64)
		for sphere_index, sphere in enumerate(self.spheres):
			charge_indices = np.flatnonzero(labels == sphere_index)
			if charge_indices.size == 0:
				continue
			local_positions = positions[charge_indices]
			center = np.asarray(sphere.center_A)
			if np.any(np.linalg.norm(local_positions - center[None, :], axis=1) >= sphere.radius_A):
				raise ValueError("every fixed charge must lie strictly inside its sphere")
			points = center[None, :] + sphere.radius_A * self.directions
			difference = points[:, None, :] - local_positions[None, :, :]
			distance = np.linalg.norm(difference, axis=2)
			potential = self.coulomb_prefactor / (sphere.epsilon_in * distance)
			normal_derivative = -self.coulomb_prefactor / sphere.epsilon_in * (
				np.einsum("pqi,pi->pq", difference, self.directions) / distance ** 3
			)
			row = self._coefficient_slice(sphere_index)
			flux_row = slice(
				self.coefficient_count + row.start,
				self.coefficient_count + row.stop,
			)
			response[row, charge_indices] = self.projector @ potential
			response[flux_row, charge_indices] = (
				sphere.epsilon_in * self.projector @ normal_derivative
			)
		unknown = np.setdiff1d(np.unique(labels), np.arange(len(self.spheres)))
		if unknown.size:
			raise ValueError(f"charge sphere indices are invalid: {unknown.tolist()}")
		return response

	def solve_charges(
		self,
		charge_positions_A: np.ndarray,
		charge_values_e: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		response_matrix: np.ndarray | None = None,
	) -> SpectralSolution:
		values = np.asarray(charge_values_e, dtype=np.float64)
		vector_input = values.ndim == 1
		if vector_input:
			values = values[None, :]
		if values.ndim != 2 or values.shape[1] != np.asarray(charge_positions_A).shape[0]:
			raise ValueError("charge_values_e must have shape (charges,) or (batch, charges)")
		response = response_matrix
		if response is None:
			response = self.source_response_matrix(charge_positions_A, charge_sphere_indices)
		rhs = values @ np.asarray(response).T
		solved = self.solve_linear(rhs)
		if solved.ndim == 1:
			solved = solved[None, :]
		exterior = solved[:, : self.coefficient_count]
		interior = solved[:, self.coefficient_count :]
		residual = solved @ self.system_matrix.T - rhs
		relative = np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(rhs, axis=1), 1.0e-30)
		if vector_input:
			return SpectralSolution(exterior[0], interior[0], relative[0:1])
		return SpectralSolution(exterior, interior, relative)

	def reaction_evaluation_matrix(
		self,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
	) -> np.ndarray:
		positions = np.asarray(charge_positions_A, dtype=np.float64)
		labels = np.asarray(charge_sphere_indices, dtype=np.int64)
		matrix = np.zeros((positions.shape[0], self.coefficient_count), dtype=np.float64)
		for sphere_index, sphere in enumerate(self.spheres):
			selected = np.flatnonzero(labels == sphere_index)
			if selected.size == 0:
				continue
			matrix[selected, self._coefficient_slice(sphere_index)] = regular_basis(
				positions[selected],
				np.asarray(sphere.center_A),
				sphere.radius_A,
				self.indices,
			)
		return matrix

	def reaction_potential_at_charges(
		self,
		solution: SpectralSolution,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
	) -> np.ndarray:
		evaluation = self.reaction_evaluation_matrix(charge_positions_A, charge_sphere_indices)
		coefficients = np.asarray(solution.interior_reaction_coefficients)
		if coefficients.ndim == 1:
			return evaluation @ coefficients
		return coefficients @ evaluation.T

	def reaction_energy_kJ_mol(
		self,
		solution: SpectralSolution,
		charge_positions_A: np.ndarray,
		charge_values_e: np.ndarray,
		charge_sphere_indices: np.ndarray,
	) -> np.ndarray | float:
		potential = self.reaction_potential_at_charges(
			solution,
			charge_positions_A,
			charge_sphere_indices,
		)
		values = np.asarray(charge_values_e, dtype=np.float64)
		if values.ndim == 1:
			return 0.5 * float(np.dot(values, potential))
		return 0.5 * np.einsum("bq,bq->b", values, potential)

	def reaction_energy_quadratic_matrix(
		self,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		response_matrix: np.ndarray | None = None,
	) -> np.ndarray:
		"""Return symmetric K such that the reaction energy is q.T K q."""
		positions = np.asarray(charge_positions_A, dtype=np.float64)
		labels = np.asarray(charge_sphere_indices, dtype=np.int64)
		count = positions.shape[0]
		response = response_matrix
		if response is None:
			response = self.source_response_matrix(positions, labels)
		basis_solution = self.solve_charges(
			positions,
			np.eye(count, dtype=np.float64),
			labels,
			response_matrix=response,
		)
		evaluation = self.reaction_evaluation_matrix(positions, labels)
		potential_response = basis_solution.interior_reaction_coefficients @ evaluation.T
		return 0.25 * (potential_response + potential_response.T)

	def isolated_incident_response_matrix(
		self,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		source_maximum_order: int | None = None,
	) -> np.ndarray:
		"""Map charge values to the boundary defect of isolated spheres.

		Only fields emitted by *other* isolated spheres are included.  The source
		expansion may be much finer than the coupled response expansion, which is
		important for charges close to a dielectric boundary.
		"""
		positions = np.asarray(charge_positions_A, dtype=np.float64)
		labels = np.asarray(charge_sphere_indices, dtype=np.int64)
		if positions.ndim != 2 or positions.shape[1] != 3:
			raise ValueError("charge_positions_A must have shape (charges, 3)")
		if labels.shape != (positions.shape[0],):
			raise ValueError("charge_sphere_indices must have one entry per charge")
		unknown = np.setdiff1d(np.unique(labels), np.arange(len(self.spheres)))
		if unknown.size:
			raise ValueError(f"charge sphere indices are invalid: {unknown.tolist()}")
		source_order = int(
			self.maximum_order if source_maximum_order is None else source_maximum_order
		)
		if source_order < self.maximum_order:
			raise ValueError("source_maximum_order must be at least maximum_order")
		source_indices = harmonic_indices(source_order)
		response = np.zeros((self.system_size, positions.shape[0]), dtype=np.float64)
		for source_index, source in enumerate(self.spheres):
			selected = np.flatnonzero(labels == source_index)
			if selected.size == 0:
				continue
			coefficients = isolated_exterior_coefficient_matrix(
				positions[selected],
				source,
				epsilon_out=self.epsilon_out,
				kappa_A_inverse=self.kappa,
				coulomb_prefactor_kJ_mol_A_e2=self.coulomb_prefactor,
				maximum_order=source_order,
			)
			coefficient_scale = max(float(np.max(np.abs(coefficients))), 1.0)
			active_rows = np.any(
				np.abs(coefficients) > 32.0 * np.finfo(np.float64).eps * coefficient_scale,
				axis=1,
			)
			pair_source_indices = [
				index for index, active in zip(source_indices, active_rows) if active
			]
			pair_coefficients = coefficients[active_rows]
			for target_index, target in enumerate(self.spheres):
				if target_index == source_index:
					continue
				points = np.asarray(target.center_A)[None, :] + target.radius_A * self.directions
				normals = self.directions
				incident = outgoing_basis(
					points,
					np.asarray(source.center_A),
					source.radius_A,
					self.kappa,
					pair_source_indices,
				) @ pair_coefficients
				step = self.cross_derivative_step
				incident_plus = outgoing_basis(
					points + step * normals,
					np.asarray(source.center_A),
					source.radius_A,
					self.kappa,
					pair_source_indices,
				) @ pair_coefficients
				incident_minus = outgoing_basis(
					points - step * normals,
					np.asarray(source.center_A),
					source.radius_A,
					self.kappa,
					pair_source_indices,
				) @ pair_coefficients
				incident_derivative = (incident_plus - incident_minus) / (2.0 * step)
				row = self._coefficient_slice(target_index)
				flux_row = slice(
					self.coefficient_count + row.start,
					self.coefficient_count + row.stop,
				)
				response[row, selected] -= self.projector @ incident
				response[flux_row, selected] -= (
					self.epsilon_out * self.projector @ incident_derivative
				)
		return response

	def solve_interaction_correction(
		self,
		charge_positions_A: np.ndarray,
		charge_values_e: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		source_maximum_order: int | None = None,
		incident_response_matrix: np.ndarray | None = None,
	) -> InteractionCorrection:
		"""Solve the mutual-polarization correction relative to isolated spheres."""
		values = np.asarray(charge_values_e, dtype=np.float64)
		vector_input = values.ndim == 1
		if vector_input:
			values = values[None, :]
		response = incident_response_matrix
		if response is None:
			response = self.isolated_incident_response_matrix(
				charge_positions_A,
				charge_sphere_indices,
				source_maximum_order=source_maximum_order,
			)
		rhs = values @ np.asarray(response, dtype=np.float64).T
		solved = self.solve_linear(rhs)
		if solved.ndim == 1:
			solved = solved[None, :]
		residual = solved @ self.system_matrix.T - rhs
		relative = np.linalg.norm(residual, axis=1) / np.maximum(
			np.linalg.norm(rhs, axis=1),
			1.0e-30,
		)
		solution = SpectralSolution(
			solved[:, : self.coefficient_count],
			solved[:, self.coefficient_count :],
			relative,
		)
		if vector_input:
			solution = SpectralSolution(
				solution.exterior_coefficients[0],
				solution.interior_reaction_coefficients[0],
				solution.relative_projected_residual,
			)
		return InteractionCorrection(solution=solution, incident_response_matrix=response)

	def interaction_reaction_energy_kJ_mol(
		self,
		charge_positions_A: np.ndarray,
		charge_values_e: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		source_maximum_order: int | None = None,
		incident_response_matrix: np.ndarray | None = None,
	) -> np.ndarray | float:
		correction = self.solve_interaction_correction(
			charge_positions_A,
			charge_values_e,
			charge_sphere_indices,
			source_maximum_order=source_maximum_order,
			incident_response_matrix=incident_response_matrix,
		)
		return self.reaction_energy_kJ_mol(
			correction.solution,
			charge_positions_A,
			charge_values_e,
			charge_sphere_indices,
		)

	def interaction_energy_quadratic_matrix(
		self,
		charge_positions_A: np.ndarray,
		charge_sphere_indices: np.ndarray,
		*,
		source_maximum_order: int | None = None,
		incident_response_matrix: np.ndarray | None = None,
	) -> np.ndarray:
		"""Return symmetric K for mutual-polarization energy ``q.T K q``."""
		positions = np.asarray(charge_positions_A, dtype=np.float64)
		labels = np.asarray(charge_sphere_indices, dtype=np.int64)
		count = positions.shape[0]
		response = incident_response_matrix
		if response is None:
			response = self.isolated_incident_response_matrix(
				positions,
				labels,
				source_maximum_order=source_maximum_order,
			)
		correction = self.solve_interaction_correction(
			positions,
			np.eye(count, dtype=np.float64),
			labels,
			incident_response_matrix=response,
		)
		evaluation = self.reaction_evaluation_matrix(positions, labels)
		potential_response = correction.solution.interior_reaction_coefficients @ evaluation.T
		return 0.25 * (potential_response + potential_response.T)

	@staticmethod
	def energies_from_quadratic_matrix(
		quadratic_matrix: np.ndarray,
		charge_values_e: np.ndarray,
	) -> np.ndarray | float:
		matrix = np.asarray(quadratic_matrix, dtype=np.float64)
		values = np.asarray(charge_values_e, dtype=np.float64)
		if values.ndim == 1:
			return float(values @ matrix @ values)
		return np.einsum("bi,ij,bj->b", values, matrix, values)

	def surface_potentials_kJ_mol_e(self, solution: SpectralSolution) -> list[np.ndarray]:
		coefficients = np.asarray(solution.exterior_coefficients)
		if coefficients.ndim == 1:
			return [evaluation @ coefficients for evaluation in self.surface_evaluation]
		return [coefficients @ evaluation.T for evaluation in self.surface_evaluation]

	@property
	def matrix_storage_bytes(self) -> int:
		return int(
			self.system_matrix.nbytes
			+ self.scaled_system_matrix.nbytes
			+ sum(value.nbytes for value in self.surface_evaluation)
		)


def charges_to_arrays(
	charges: Iterable[FixedCharge],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	items = list(charges)
	return (
		np.asarray([charge.position_A for charge in items], dtype=np.float64),
		np.asarray([charge.value_e for charge in items], dtype=np.float64),
		np.asarray([charge.sphere_index for charge in items], dtype=np.int64),
	)


def subgroup_system(
	spheres: list[DielectricSphere],
	charges: list[FixedCharge],
	selected_sphere_indices: Iterable[int],
) -> tuple[list[DielectricSphere], list[FixedCharge]]:
	selected = list(int(value) for value in selected_sphere_indices)
	index_map = {old: new for new, old in enumerate(selected)}
	result_spheres = [spheres[index] for index in selected]
	result_charges = [
		FixedCharge(charge.position_A, charge.value_e, index_map[charge.sphere_index])
		for charge in charges
		if charge.sphere_index in index_map
	]
	return result_spheres, result_charges


def interaction_energy_between_sphere_groups(
	spheres: list[DielectricSphere],
	charges: list[FixedCharge],
	sphere_group_indices: Iterable[int],
	**solver_arguments: object,
) -> tuple[float, dict[str, float]]:
	"""Full reaction-energy difference between any number of rigid groups."""
	groups = np.asarray(list(sphere_group_indices), dtype=np.int64)
	if groups.shape != (len(spheres),):
		raise ValueError("sphere_group_indices must have one entry per sphere")
	combined_solver = MultiSphereSpectralSolver(spheres, **solver_arguments)
	positions, values, labels = charges_to_arrays(charges)
	combined_solution = combined_solver.solve_charges(positions, values, labels)
	combined_energy = float(
		combined_solver.reaction_energy_kJ_mol(
			combined_solution,
			positions,
			values,
			labels,
		)
	)
	isolated_total = 0.0
	group_energies: dict[str, float] = {}
	for group in np.unique(groups):
		selected = np.flatnonzero(groups == group)
		group_spheres, group_charges = subgroup_system(spheres, charges, selected)
		group_solver = MultiSphereSpectralSolver(group_spheres, **solver_arguments)
		group_positions, group_values, group_labels = charges_to_arrays(group_charges)
		group_solution = group_solver.solve_charges(
			group_positions,
			group_values,
			group_labels,
		)
		energy = float(
			group_solver.reaction_energy_kJ_mol(
				group_solution,
				group_positions,
				group_values,
				group_labels,
			)
		)
		group_energies[str(int(group))] = energy
		isolated_total += energy
	return combined_energy - isolated_total, {
		"combined_reaction_energy_kJ_mol": combined_energy,
		"isolated_reaction_energy_sum_kJ_mol": isolated_total,
		**{f"group_{key}_reaction_energy_kJ_mol": value for key, value in group_energies.items()},
	}
