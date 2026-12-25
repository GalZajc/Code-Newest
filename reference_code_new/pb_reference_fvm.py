from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

try:
	import torch
except ImportError:  # pragma: no cover - reported when the reference solver is requested
	torch = None


FOUR_PI = 4.0 * math.pi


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


@dataclass(frozen=True)
class PBGrid:
	lower_A: tuple[float, float, float]
	upper_A: tuple[float, float, float]
	spacing_A: float
	shape: tuple[int, int, int]


@dataclass
class PBReferenceResult:
	potential_kBT_e: "torch.Tensor"
	residual_history: list[float]
	newton_step_history: list[float]
	converged: bool
	newton_iterations: int
	grid: PBGrid
	device: str
	dtype: str
	maximum_absolute_potential: float
	maximum_ion_accessible_potential: float
	variational_functional_kBT: float


@dataclass(frozen=True)
class ChargingResult:
	free_energy_kJ_mol: float
	free_energy_kBT: float
	lambda_nodes: np.ndarray
	integrand_kBT: np.ndarray
	converged: bool
	method: str = "newton"


@dataclass
class PBApproximationResult:
	potential_kBT_e: "torch.Tensor"
	residual_history: list[float]
	converged: bool
	iterations: int
	method: str


def _require_torch() -> None:
	if torch is None:
		raise RuntimeError(
			"PyTorch is required for the 3D nonlinear PB reference solver. "
			"Install the packages listed in requirements.txt."
		)


def _resolve_dtype(name: str) -> "torch.dtype":
	_require_torch()
	if str(name).lower() in {"float64", "double", "torch.float64"}:
		return torch.float64
	if str(name).lower() in {"float32", "single", "torch.float32"}:
		return torch.float32
	raise ValueError(f"unsupported dtype: {name}")


def _resolve_device(
	requested: str,
	*,
	grid_points: int,
	auto_cuda_min_grid_points: int,
) -> "torch.device":
	_require_torch()
	name = str(requested).lower()
	if name == "auto":
		use_cuda = (
			torch.cuda.is_available()
			and int(grid_points) >= int(auto_cuda_min_grid_points)
		)
		return torch.device("cuda" if use_cuda else "cpu")
	device = torch.device(name)
	if device.type == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested but is unavailable")
	return device


def validate_disjoint_spheres(spheres: Iterable[DielectricSphere]) -> None:
	items = list(spheres)
	for index, sphere in enumerate(items):
		if sphere.radius_A <= 0.0 or sphere.epsilon_in <= 0.0:
			raise ValueError("sphere radii and dielectric constants must be positive")
		center = np.asarray(sphere.center_A, dtype=np.float64)
		for other in items[index + 1 :]:
			distance = float(
				np.linalg.norm(center - np.asarray(other.center_A, dtype=np.float64))
			)
			if distance <= sphere.radius_A + other.radius_A:
				raise ValueError(
					f"spheres '{sphere.name}' and '{other.name}' overlap or touch"
				)


def make_grid(
	spheres: Iterable[DielectricSphere],
	*,
	spacing_A: float,
	padding_A: float,
	bounds_A: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> PBGrid:
	items = list(spheres)
	if not items:
		raise ValueError("at least one sphere is required")
	h = float(spacing_A)
	if h <= 0.0 or padding_A <= 0.0:
		raise ValueError("spacing and padding must be positive")
	if bounds_A is None:
		lower = np.full(3, np.inf, dtype=np.float64)
		upper = np.full(3, -np.inf, dtype=np.float64)
		for sphere in items:
			center = np.asarray(sphere.center_A, dtype=np.float64)
			lower = np.minimum(lower, center - sphere.radius_A)
			upper = np.maximum(upper, center + sphere.radius_A)
		lower -= float(padding_A)
		upper += float(padding_A)
	else:
		lower = np.asarray(bounds_A[0], dtype=np.float64)
		upper = np.asarray(bounds_A[1], dtype=np.float64)
	if np.any(upper <= lower):
		raise ValueError("invalid grid bounds")
	center = 0.5 * (lower + upper)
	shape = np.ceil((upper - lower) / h).astype(int) + 1
	shape += (shape + 1) % 2
	# Expand both sides equally.  Keeping the requested lower corner fixed would
	# shift the grid centre whenever the extent is not an integer multiple of h.
	# That breaks mirror symmetry and leaves an unmatched grid self-energy in
	# dimer-minus-monomer charging-energy differences.
	half_extent = 0.5 * h * (shape - 1)
	lower = center - half_extent
	upper = center + half_extent
	return PBGrid(
		lower_A=tuple(float(value) for value in lower),
		upper_A=tuple(float(value) for value in upper),
		spacing_A=h,
		shape=tuple(int(value) for value in shape),
	)


class NonlinearPBFiniteVolume:
	"""Minimal GPU-capable finite-volume nonlinear PB reference.

	The normalized equation is

		-div((epsilon/epsilon_out) grad u) + kappa^2 chi sinh(u)
			= 4*pi*l_B*sum_i q_i delta(r-r_i).

	The grid is deliberately simple. It is an independent reference for sphere
	tests, not a replacement for APBS on production protein surfaces. Grid
	spacing and padding convergence are mandatory before using its energies.
	"""

	def __init__(
		self,
		spheres: Iterable[DielectricSphere],
		charges: Iterable[FixedCharge],
		*,
		epsilon_out: float,
		kappa_A_inverse: float,
		bjerrum_length_A: float,
		grid: PBGrid,
		device: str = "auto",
		dtype: str = "float64",
		auto_cuda_min_grid_points: int = 750000,
		maximum_grid_points: int = 12000000,
		maximum_memory_GB: float = 5.0,
		potential_clip: float = 24.0,
	) -> None:
		_require_torch()
		self.spheres = list(spheres)
		self.charges = list(charges)
		validate_disjoint_spheres(self.spheres)
		self.epsilon_out = float(epsilon_out)
		self.kappa = float(kappa_A_inverse)
		self.bjerrum_length = float(bjerrum_length_A)
		self.grid = grid
		self.potential_clip = abs(float(potential_clip))
		if self.epsilon_out <= 0.0 or self.kappa < 0.0 or self.bjerrum_length <= 0.0:
			raise ValueError("invalid physical parameters")
		grid_points = int(np.prod(grid.shape, dtype=np.int64))
		if grid_points > int(maximum_grid_points):
			raise MemoryError(
				f"grid has {grid_points:,} points, above configured limit "
				f"{int(maximum_grid_points):,}"
			)
		self.dtype = _resolve_dtype(dtype)
		self.device = _resolve_device(
			device,
			grid_points=grid_points,
			auto_cuda_min_grid_points=auto_cuda_min_grid_points,
		)
		bytes_per_value = torch.tensor([], dtype=self.dtype).element_size()
		estimated_bytes = grid_points * bytes_per_value * 22
		if estimated_bytes > float(maximum_memory_GB) * 1.0e9:
			raise MemoryError(
				"estimated nonlinear PB working memory is "
				f"{estimated_bytes / 1.0e9:.2f} GB, above the configured limit"
			)
		self.h = float(grid.spacing_A)
		self.coordinates = tuple(
			torch.linspace(
				float(grid.lower_A[axis]),
				float(grid.upper_A[axis]),
				int(grid.shape[axis]),
				device=self.device,
				dtype=self.dtype,
			)
			for axis in range(3)
		)
		self.boundary_mask = self._make_boundary_mask()
		self.dielectric_ratio, self.ion_accessibility = self._make_material_fields()
		self.face_coefficients = tuple(
			self._harmonic_faces(self.dielectric_ratio, axis)
			for axis in range(3)
		)
		self.fixed_source = self._deposit_charges(self.charges)

	def _make_boundary_mask(self) -> "torch.Tensor":
		mask = torch.zeros(self.grid.shape, device=self.device, dtype=torch.bool)
		mask[0, :, :] = True
		mask[-1, :, :] = True
		mask[:, 0, :] = True
		mask[:, -1, :] = True
		mask[:, :, 0] = True
		mask[:, :, -1] = True
		return mask

	def _make_material_fields(self) -> tuple["torch.Tensor", "torch.Tensor"]:
		ratio = torch.ones(self.grid.shape, device=self.device, dtype=self.dtype)
		accessibility = torch.ones_like(ratio)
		x, y, z = self.coordinates
		for sphere in self.spheres:
			center = sphere.center_A
			distance2 = (
				(x[:, None, None] - float(center[0])) ** 2
				+ (y[None, :, None] - float(center[1])) ** 2
				+ (z[None, None, :] - float(center[2])) ** 2
			)
			inside = distance2 <= float(sphere.radius_A) ** 2
			ratio = torch.where(
				inside,
				torch.as_tensor(
					float(sphere.epsilon_in) / self.epsilon_out,
					device=self.device,
					dtype=self.dtype,
				),
				ratio,
			)
			accessibility = torch.where(inside, torch.zeros_like(accessibility), accessibility)
		return ratio, accessibility

	@staticmethod
	def _harmonic_faces(field: "torch.Tensor", axis: int) -> "torch.Tensor":
		left = [slice(None)] * 3
		right = [slice(None)] * 3
		left[axis] = slice(0, -1)
		right[axis] = slice(1, None)
		a = field[tuple(left)]
		b = field[tuple(right)]
		return 2.0 * a * b / (a + b).clamp_min(torch.finfo(field.dtype).tiny)

	def _deposit_charges(self, charges: Iterable[FixedCharge]) -> "torch.Tensor":
		rhs = torch.zeros(self.grid.shape, device=self.device, dtype=self.dtype)
		lower = np.asarray(self.grid.lower_A, dtype=np.float64)
		shape = np.asarray(self.grid.shape, dtype=int)
		for charge in charges:
			if charge.sphere_index < 0 or charge.sphere_index >= len(self.spheres):
				raise ValueError("charge sphere_index is out of range")
			position = np.asarray(charge.position_A, dtype=np.float64)
			sphere = self.spheres[charge.sphere_index]
			if np.linalg.norm(position - np.asarray(sphere.center_A)) >= sphere.radius_A:
				raise ValueError("every fixed charge must lie strictly inside its sphere")
			coordinate = (position - lower) / self.h
			base = np.floor(coordinate).astype(int)
			fraction = coordinate - base
			if np.any(base < 1) or np.any(base + 1 >= shape - 1):
				raise ValueError("a charge is too close to the outer grid boundary")
			coefficient = FOUR_PI * self.bjerrum_length * float(charge.value_e) / self.h ** 3
			for dx in (0, 1):
				for dy in (0, 1):
					for dz in (0, 1):
						weight = (
							(fraction[0] if dx else 1.0 - fraction[0])
							* (fraction[1] if dy else 1.0 - fraction[1])
							* (fraction[2] if dz else 1.0 - fraction[2])
						)
						rhs[
							base[0] + dx,
							base[1] + dy,
							base[2] + dz,
						] += coefficient * weight
		return rhs

	def diffusion(self, value: "torch.Tensor") -> "torch.Tensor":
		u = value.clone()
		u[self.boundary_mask] = 0.0
		result = torch.zeros_like(u)
		for axis, coefficient in enumerate(self.face_coefficients):
			left = [slice(None)] * 3
			right = [slice(None)] * 3
			left[axis] = slice(0, -1)
			right[axis] = slice(1, None)
			difference = u[tuple(right)] - u[tuple(left)]
			flux_contribution = coefficient * difference / self.h ** 2
			result[tuple(left)] -= flux_contribution
			result[tuple(right)] += flux_contribution
		result[self.boundary_mask] = value[self.boundary_mask]
		return result

	def residual(
		self,
		potential: "torch.Tensor",
		*,
		charge_scale: float = 1.0,
	) -> "torch.Tensor":
		u = potential
		limited = torch.clamp(u, -self.potential_clip, self.potential_clip)
		result = (
			self.diffusion(u)
			+ self.kappa ** 2 * self.ion_accessibility * torch.sinh(limited)
			- float(charge_scale) * self.fixed_source
		)
		result[self.boundary_mask] = u[self.boundary_mask]
		return result

	def jacobian_apply(
		self,
		vector: "torch.Tensor",
		potential: "torch.Tensor",
	) -> "torch.Tensor":
		limited = torch.clamp(potential, -self.potential_clip, self.potential_clip)
		result = (
			self.diffusion(vector)
			+ self.kappa ** 2
			* self.ion_accessibility
			* torch.cosh(limited)
			* vector
		)
		result[self.boundary_mask] = vector[self.boundary_mask]
		return result

	def jacobian_diagonal(self, potential: "torch.Tensor") -> "torch.Tensor":
		diagonal = torch.zeros_like(potential)
		for axis, coefficient in enumerate(self.face_coefficients):
			left = [slice(None)] * 3
			right = [slice(None)] * 3
			left[axis] = slice(0, -1)
			right[axis] = slice(1, None)
			contribution = coefficient / self.h ** 2
			diagonal[tuple(left)] += contribution
			diagonal[tuple(right)] += contribution
		limited = torch.clamp(potential, -self.potential_clip, self.potential_clip)
		diagonal += self.kappa ** 2 * self.ion_accessibility * torch.cosh(limited)
		diagonal[self.boundary_mask] = 1.0
		return diagonal.clamp_min(torch.finfo(self.dtype).tiny)

	def linear_apply(self, vector: "torch.Tensor") -> "torch.Tensor":
		result = self.diffusion(vector) + self.kappa ** 2 * self.ion_accessibility * vector
		result[self.boundary_mask] = vector[self.boundary_mask]
		return result

	def linear_diagonal(self) -> "torch.Tensor":
		diagonal = torch.zeros(self.grid.shape, device=self.device, dtype=self.dtype)
		for axis, coefficient in enumerate(self.face_coefficients):
			left = [slice(None)] * 3
			right = [slice(None)] * 3
			left[axis] = slice(0, -1)
			right[axis] = slice(1, None)
			contribution = coefficient / self.h ** 2
			diagonal[tuple(left)] += contribution
			diagonal[tuple(right)] += contribution
		diagonal += self.kappa ** 2 * self.ion_accessibility
		diagonal[self.boundary_mask] = 1.0
		return diagonal.clamp_min(torch.finfo(self.dtype).tiny)

	def _interior_norm(self, value: "torch.Tensor") -> "torch.Tensor":
		return torch.linalg.vector_norm(value[~self.boundary_mask])

	def _preconditioned_cg(
		self,
		right_hand_side: "torch.Tensor",
		potential: "torch.Tensor",
		*,
		maximum_iterations: int,
		relative_tolerance: float,
	) -> tuple["torch.Tensor", int, float]:
		x = torch.zeros_like(right_hand_side)
		b = right_hand_side.clone()
		b[self.boundary_mask] = 0.0
		r = b.clone()
		diagonal = self.jacobian_diagonal(potential)
		z = r / diagonal
		p = z.clone()
		rz = torch.sum(r * z)
		b_norm = max(float(self._interior_norm(b).detach().cpu()), 1.0e-30)
		final_relative = float(self._interior_norm(r).detach().cpu()) / b_norm
		for iteration in range(1, int(maximum_iterations) + 1):
			ap = self.jacobian_apply(p, potential)
			denominator = torch.sum(p * ap)
			if float(denominator.detach().cpu()) <= 0.0:
				raise FloatingPointError("Newton Jacobian lost positive definiteness")
			alpha = rz / denominator
			x += alpha * p
			r -= alpha * ap
			r[self.boundary_mask] = 0.0
			final_relative = float(self._interior_norm(r).detach().cpu()) / b_norm
			if final_relative <= float(relative_tolerance):
				return x, iteration, final_relative
			z = r / diagonal
			new_rz = torch.sum(r * z)
			beta = new_rz / rz
			p = z + beta * p
			rz = new_rz
		return x, int(maximum_iterations), final_relative

	def _preconditioned_cg_linear(
		self,
		right_hand_side: "torch.Tensor",
		*,
		maximum_iterations: int,
		relative_tolerance: float,
		initial: "torch.Tensor | None" = None,
	) -> tuple["torch.Tensor", int, float]:
		if initial is None:
			x = torch.zeros_like(right_hand_side)
		else:
			x = initial.clone()
		x[self.boundary_mask] = 0.0
		b = right_hand_side.clone()
		b[self.boundary_mask] = 0.0
		r = b - self.linear_apply(x)
		r[self.boundary_mask] = 0.0
		diagonal = self.linear_diagonal()
		z = r / diagonal
		p = z.clone()
		rz = torch.sum(r * z)
		b_norm = max(float(self._interior_norm(b).detach().cpu()), 1.0e-30)
		final_relative = float(self._interior_norm(r).detach().cpu()) / b_norm
		if final_relative <= float(relative_tolerance):
			return x, 0, final_relative
		for iteration in range(1, int(maximum_iterations) + 1):
			ap = self.linear_apply(p)
			denominator = torch.sum(p * ap)
			if float(denominator.detach().cpu()) <= 0.0:
				raise FloatingPointError("linear PB operator lost positive definiteness")
			alpha = rz / denominator
			x += alpha * p
			r -= alpha * ap
			r[self.boundary_mask] = 0.0
			final_relative = float(self._interior_norm(r).detach().cpu()) / b_norm
			if final_relative <= float(relative_tolerance):
				return x, iteration, final_relative
			z = r / diagonal
			new_rz = torch.sum(r * z)
			beta = new_rz / rz
			p = z + beta * p
			rz = new_rz
		return x, int(maximum_iterations), final_relative

	def solve_linear_pb(
		self,
		*,
		charge_scale: float = 1.0,
		extra_source: "torch.Tensor | None" = None,
		initial_potential: "torch.Tensor | None" = None,
		cg_max_iterations: int = 1200,
		cg_relative_tolerance: float = 2.0e-7,
	) -> PBApproximationResult:
		right_hand_side = float(charge_scale) * self.fixed_source
		if extra_source is not None:
			right_hand_side = right_hand_side + extra_source.to(
				device=self.device,
				dtype=self.dtype,
			)
		right_hand_side = right_hand_side.clone()
		right_hand_side[self.boundary_mask] = 0.0
		potential, iterations, relative = self._preconditioned_cg_linear(
			right_hand_side,
			maximum_iterations=cg_max_iterations,
			relative_tolerance=cg_relative_tolerance,
			initial=initial_potential,
		)
		return PBApproximationResult(
			potential_kBT_e=potential,
			residual_history=[relative],
			converged=relative <= float(cg_relative_tolerance),
			iterations=iterations,
			method="linear",
		)

	def solve_approximation(
		self,
		*,
		method: str,
		charge_scale: float = 1.0,
		initial_potential: "torch.Tensor | None" = None,
		newton_max_iterations: int = 25,
		newton_relative_tolerance: float = 1.0e-8,
		cg_max_iterations: int = 1200,
		cg_relative_tolerance: float = 2.0e-7,
		line_search_minimum_step: float = 0.0009765625,
		picard_max_iterations: int = 8,
		picard_damping: float = 0.5,
		picard_relative_tolerance: float = 1.0e-7,
	) -> PBApproximationResult:
		name = str(method).lower()
		if name == "newton":
			result = self.solve(
				charge_scale=charge_scale,
				initial_potential=initial_potential,
				newton_max_iterations=newton_max_iterations,
				newton_relative_tolerance=newton_relative_tolerance,
				cg_max_iterations=cg_max_iterations,
				cg_relative_tolerance=cg_relative_tolerance,
				line_search_minimum_step=line_search_minimum_step,
			)
			return PBApproximationResult(
				potential_kBT_e=result.potential_kBT_e,
				residual_history=result.residual_history,
				converged=result.converged,
				iterations=result.newton_iterations,
				method=name,
			)
		linear = self.solve_linear_pb(
			charge_scale=charge_scale,
			initial_potential=initial_potential,
			cg_max_iterations=cg_max_iterations,
			cg_relative_tolerance=cg_relative_tolerance,
		)
		if name == "linear":
			return linear
		if name == "cubic":
			defect = -self.kappa ** 2 * self.ion_accessibility * linear.potential_kBT_e ** 3 / 6.0
			corrected = self.solve_linear_pb(
				charge_scale=charge_scale,
				extra_source=defect,
				initial_potential=linear.potential_kBT_e,
				cg_max_iterations=cg_max_iterations,
				cg_relative_tolerance=cg_relative_tolerance,
			)
			full_residual = self.residual(corrected.potential_kBT_e, charge_scale=charge_scale)
			source_norm = max(
				float(self._interior_norm(float(charge_scale) * self.fixed_source).detach().cpu()),
				1.0e-30,
			)
			relative = float(self._interior_norm(full_residual).detach().cpu()) / source_norm
			return PBApproximationResult(
				potential_kBT_e=corrected.potential_kBT_e,
				residual_history=[relative],
				converged=corrected.converged,
				iterations=1,
				method=name,
			)
		if name != "picard":
			raise ValueError("method must be linear, cubic, picard, or newton")
		if not 0.0 < float(picard_damping) <= 1.0:
			raise ValueError("picard_damping must lie in (0,1]")
		potential = linear.potential_kBT_e
		history: list[float] = []
		source_norm = max(
			float(self._interior_norm(float(charge_scale) * self.fixed_source).detach().cpu()),
			1.0e-30,
		)
		converged = False
		for _ in range(int(picard_max_iterations)):
			limited = torch.clamp(potential, -self.potential_clip, self.potential_clip)
			defect = -self.kappa ** 2 * self.ion_accessibility * (
				torch.sinh(limited) - limited
			)
			fixed_point = self.solve_linear_pb(
				charge_scale=charge_scale,
				extra_source=defect,
				initial_potential=potential,
				cg_max_iterations=cg_max_iterations,
				cg_relative_tolerance=cg_relative_tolerance,
			).potential_kBT_e
			potential = (1.0 - float(picard_damping)) * potential + float(picard_damping) * fixed_point
			full_residual = self.residual(potential, charge_scale=charge_scale)
			relative = float(self._interior_norm(full_residual).detach().cpu()) / source_norm
			history.append(relative)
			if relative <= float(picard_relative_tolerance):
				converged = True
				break
		return PBApproximationResult(
			potential_kBT_e=potential,
			residual_history=history,
			converged=converged,
			iterations=len(history),
			method=name,
		)

	def solve(
		self,
		*,
		charge_scale: float = 1.0,
		initial_potential: "torch.Tensor | None" = None,
		newton_max_iterations: int = 25,
		newton_relative_tolerance: float = 1.0e-8,
		cg_max_iterations: int = 1200,
		cg_relative_tolerance: float = 2.0e-7,
		line_search_minimum_step: float = 0.0009765625,
	) -> PBReferenceResult:
		if initial_potential is None:
			u = torch.zeros(self.grid.shape, device=self.device, dtype=self.dtype)
		else:
			u = initial_potential.to(device=self.device, dtype=self.dtype).clone()
		u[self.boundary_mask] = 0.0
		source_norm = max(
			float(self._interior_norm(float(charge_scale) * self.fixed_source).detach().cpu()),
			1.0e-30,
		)
		residual_history: list[float] = []
		step_history: list[float] = []
		converged = False
		for _ in range(int(newton_max_iterations)):
			residual = self.residual(u, charge_scale=charge_scale)
			relative = float(self._interior_norm(residual).detach().cpu()) / source_norm
			residual_history.append(relative)
			if relative <= float(newton_relative_tolerance):
				converged = True
				break
			delta, _, _ = self._preconditioned_cg(
				-residual,
				u,
				maximum_iterations=cg_max_iterations,
				relative_tolerance=cg_relative_tolerance,
			)
			step = 1.0
			accepted = False
			while step >= float(line_search_minimum_step):
				trial = u + step * delta
				trial[self.boundary_mask] = 0.0
				trial_residual = self.residual(trial, charge_scale=charge_scale)
				trial_relative = (
					float(self._interior_norm(trial_residual).detach().cpu()) / source_norm
				)
				if trial_relative < relative:
					u = trial
					accepted = True
					break
				step *= 0.5
			step_history.append(step)
			if not accepted:
				break
		if not converged:
			residual = self.residual(u, charge_scale=charge_scale)
			final_relative = float(self._interior_norm(residual).detach().cpu()) / source_norm
			residual_history.append(final_relative)
			converged = final_relative <= float(newton_relative_tolerance)
		maximum = float(torch.max(torch.abs(u)).detach().cpu())
		ion_accessible = self.ion_accessibility > 0.5
		maximum_ion_accessible = float(
			torch.max(torch.abs(u[ion_accessible])).detach().cpu()
		)
		if maximum_ion_accessible >= 0.999 * self.potential_clip:
			raise FloatingPointError(
				"the solvent solution reached the configured sinh clip; increase the clip only "
				"after checking nonlinear solver stability"
			)
		return PBReferenceResult(
			potential_kBT_e=u,
			residual_history=residual_history,
			newton_step_history=step_history,
			converged=converged,
			newton_iterations=len(step_history),
			grid=self.grid,
			device=str(self.device),
			dtype=str(self.dtype),
			maximum_absolute_potential=maximum,
			maximum_ion_accessible_potential=maximum_ion_accessible,
			variational_functional_kBT=self.variational_functional_kBT(
				u,
				charge_scale=charge_scale,
			),
		)

	def interpolate_at_points(
		self,
		potential: "torch.Tensor",
		points_A: np.ndarray,
	) -> "torch.Tensor":
		points = np.asarray(points_A, dtype=np.float64)
		if points.ndim != 2 or points.shape[1] != 3:
			raise ValueError("points_A must have shape (n, 3)")
		lower = np.asarray(self.grid.lower_A, dtype=np.float64)
		shape = np.asarray(self.grid.shape, dtype=int)
		values = []
		for point in points:
			coordinate = (point - lower) / self.h
			base = np.floor(coordinate).astype(int)
			fraction = coordinate - base
			if np.any(base < 0) or np.any(base + 1 >= shape):
				raise ValueError("interpolation point lies outside the grid")
			value = torch.zeros((), device=self.device, dtype=self.dtype)
			for dx in (0, 1):
				for dy in (0, 1):
					for dz in (0, 1):
						weight = (
							(fraction[0] if dx else 1.0 - fraction[0])
							* (fraction[1] if dy else 1.0 - fraction[1])
							* (fraction[2] if dz else 1.0 - fraction[2])
						)
						value = value + weight * potential[
							base[0] + dx,
							base[1] + dy,
							base[2] + dz,
						]
			values.append(value)
		return torch.stack(values)

	def variational_functional_kBT(
		self,
		potential: "torch.Tensor",
		*,
		charge_scale: float = 1.0,
	) -> float:
		field_sum = torch.zeros((), device=self.device, dtype=self.dtype)
		for axis, coefficient in enumerate(self.face_coefficients):
			left = [slice(None)] * 3
			right = [slice(None)] * 3
			left[axis] = slice(0, -1)
			right[axis] = slice(1, None)
			gradient = (potential[tuple(right)] - potential[tuple(left)]) / self.h
			field_sum += torch.sum(coefficient * gradient * gradient) * self.h ** 3
		limited = torch.clamp(potential, -self.potential_clip, self.potential_clip)
		ion_sum = torch.sum(
			self.ion_accessibility * (torch.cosh(limited) - 1.0)
		) * self.h ** 3
		charge_points = np.asarray([charge.position_A for charge in self.charges])
		charge_values = torch.as_tensor(
			[charge.value_e for charge in self.charges],
			device=self.device,
			dtype=self.dtype,
		)
		at_charges = self.interpolate_at_points(potential, charge_points)
		functional = (
			field_sum / (8.0 * math.pi * self.bjerrum_length)
			+ self.kappa ** 2 * ion_sum / (4.0 * math.pi * self.bjerrum_length)
			- float(charge_scale) * torch.sum(charge_values * at_charges)
		)
		return float(functional.detach().cpu())

	def charging_free_energy(
		self,
		*,
		thermal_energy_kJ_mol: float,
		method: str = "newton",
		gauss_legendre_order: int = 6,
		newton_max_iterations: int = 25,
		newton_relative_tolerance: float = 1.0e-8,
		cg_max_iterations: int = 1200,
		cg_relative_tolerance: float = 2.0e-7,
		line_search_minimum_step: float = 0.0009765625,
		picard_max_iterations: int = 8,
		picard_damping: float = 0.5,
		picard_relative_tolerance: float = 1.0e-7,
		progress: bool = False,
		description: str = "PB charging integral",
	) -> ChargingResult:
		nodes, weights = np.polynomial.legendre.leggauss(int(gauss_legendre_order))
		lambda_nodes = 0.5 * (nodes + 1.0)
		lambda_weights = 0.5 * weights
		charge_points = np.asarray([charge.position_A for charge in self.charges])
		charge_values = torch.as_tensor(
			[charge.value_e for charge in self.charges],
			device=self.device,
			dtype=self.dtype,
		)
		name = str(method).lower()
		if name in {"linear", "cubic"}:
			linear = self.solve_linear_pb(
				charge_scale=1.0,
				cg_max_iterations=cg_max_iterations,
				cg_relative_tolerance=cg_relative_tolerance,
			)
			linear_at_charges = self.interpolate_at_points(
				linear.potential_kBT_e,
				charge_points,
			)
			linear_coefficient = float(
				torch.sum(charge_values * linear_at_charges).detach().cpu()
			)
			cubic_coefficient = 0.0
			all_converged = linear.converged
			if name == "cubic":
				defect = (
					-self.kappa ** 2
					* self.ion_accessibility
					* linear.potential_kBT_e ** 3
					/ 6.0
				)
				corrected = self.solve_linear_pb(
					charge_scale=1.0,
					extra_source=defect,
					initial_potential=linear.potential_kBT_e,
					cg_max_iterations=cg_max_iterations,
					cg_relative_tolerance=cg_relative_tolerance,
				)
				correction_at_charges = self.interpolate_at_points(
					corrected.potential_kBT_e - linear.potential_kBT_e,
					charge_points,
				)
				cubic_coefficient = float(
					torch.sum(charge_values * correction_at_charges).detach().cpu()
				)
				all_converged = all_converged and corrected.converged
			integrand_array = (
				lambda_nodes * linear_coefficient
				+ lambda_nodes ** 3 * cubic_coefficient
			)
			free_energy_kBT = (
				0.5 * linear_coefficient + 0.25 * cubic_coefficient
			)
			return ChargingResult(
				free_energy_kJ_mol=free_energy_kBT * float(thermal_energy_kJ_mol),
				free_energy_kBT=free_energy_kBT,
				lambda_nodes=lambda_nodes,
				integrand_kBT=np.asarray(integrand_array, dtype=np.float64),
				converged=all_converged,
				method=name,
			)
		integrand = []
		previous = None
		all_converged = True
		iterator = lambda_nodes
		if progress:
			from tqdm import tqdm

			iterator = tqdm(lambda_nodes, desc=description, leave=False)
		for charge_scale in iterator:
			result = self.solve_approximation(
				method=name,
				charge_scale=float(charge_scale),
				initial_potential=previous,
				newton_max_iterations=newton_max_iterations,
				newton_relative_tolerance=newton_relative_tolerance,
				cg_max_iterations=cg_max_iterations,
				cg_relative_tolerance=cg_relative_tolerance,
				line_search_minimum_step=line_search_minimum_step,
				picard_max_iterations=picard_max_iterations,
				picard_damping=picard_damping,
				picard_relative_tolerance=picard_relative_tolerance,
			)
			previous = result.potential_kBT_e
			all_converged = all_converged and result.converged
			if not result.converged:
				return ChargingResult(
					free_energy_kJ_mol=float("nan"),
					free_energy_kBT=float("nan"),
					lambda_nodes=lambda_nodes,
					integrand_kBT=np.full(lambda_nodes.shape, np.nan, dtype=np.float64),
					converged=False,
					method=name,
				)
			at_charges = self.interpolate_at_points(previous, charge_points)
			integrand.append(float(torch.sum(charge_values * at_charges).detach().cpu()))
		free_energy_kBT = float(np.dot(lambda_weights, np.asarray(integrand)))
		return ChargingResult(
			free_energy_kJ_mol=free_energy_kBT * float(thermal_energy_kJ_mol),
			free_energy_kBT=free_energy_kBT,
			lambda_nodes=lambda_nodes,
			integrand_kBT=np.asarray(integrand, dtype=np.float64),
			converged=all_converged,
			method=name,
		)
