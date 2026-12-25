"""Single-sphere charge compression, local-basin recovery, and identifiability experiments.

Modernized and accelerated port of Code-New's ``src/fitting.py``, designed for
``SingleSpherePairSpectralEngine`` (exact analytical Debye-Huckel two-sphere solver
with polynomial real solid harmonics, ~1000x faster than 320-triangle BEM).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .single_sphere_pair import OrientationDataset, SingleSpherePairSpectralEngine


def project_positions(positions: np.ndarray, maximum_radius: float) -> np.ndarray:
    result = np.asarray(positions, dtype=np.float64).copy()
    norms = np.linalg.norm(result, axis=1)
    outside = norms >= float(maximum_radius)
    if np.any(outside):
        result[outside] *= (
            (0.999 * float(maximum_radius)) / np.maximum(norms[outside], 1.0e-30)
        )[:, None]
    return result


def positions_to_raw(positions: np.ndarray, maximum_radius: float) -> np.ndarray:
    positions = project_positions(positions, maximum_radius)
    norms = np.linalg.norm(positions, axis=1)
    direction = positions / np.maximum(norms[:, None], 1.0e-30)
    scaled = np.clip(norms / float(maximum_radius), 0.0, 1.0 - 1.0e-12)
    raw_radius = np.arctanh(scaled)
    return direction * raw_radius[:, None]


class ChargeModel(torch.nn.Module):
    """Smooth unconstrained parameterization of n point charges strictly inside a sphere."""

    def __init__(
        self,
        initial_positions_A: np.ndarray,
        initial_charges_e: np.ndarray,
        *,
        maximum_radius_A: float,
        fixed_total_charge_e: float | None,
        charge_scale: float = 1.0,
        position_scale: float = 1.0,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        initial_positions_A = np.asarray(initial_positions_A, dtype=np.float64)
        initial_charges_e = np.asarray(initial_charges_e, dtype=np.float64)
        self.maximum_radius_A = float(maximum_radius_A)
        self.fixed_total_charge_e = None if fixed_total_charge_e is None else float(fixed_total_charge_e)
        self.charge_scale = float(charge_scale)
        self.position_scale = float(position_scale)
        self.raw_positions = torch.nn.Parameter(
            torch.as_tensor(
                positions_to_raw(initial_positions_A, self.maximum_radius_A) / self.position_scale,
                device=device,
                dtype=dtype,
            ).clone()
        )
        self.raw_charges = torch.nn.Parameter(
            torch.as_tensor(initial_charges_e / self.charge_scale, device=device, dtype=dtype).clone()
        )

    def positions(self) -> torch.Tensor:
        # Smooth everywhere including norm -> 0: tanh(r)/r = 1 - r^2/3 + ...
        u = self.position_scale * self.raw_positions
        r2 = torch.sum(u * u, dim=1, keepdim=True)
        small = r2 < 1.0e-12
        norm = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
        ratio = torch.where(small, 1.0 - r2 / 3.0, torch.tanh(norm) / norm)
        return (self.maximum_radius_A * ratio) * u

    def charges(self) -> torch.Tensor:
        q = self.charge_scale * self.raw_charges
        if self.fixed_total_charge_e is None:
            return q
        centered = q - torch.mean(q)
        return centered + self.fixed_total_charge_e / q.numel()


@dataclass
class FitResult:
    positions_A: np.ndarray
    charges_e: np.ndarray
    weighted_rmse_kJ_mol: float
    relative_rmse: float
    unweighted_rmse_kJ_mol: float
    runtime_seconds: float
    objective_evaluations: int
    history: list[dict[str, float]]
    fixed_total_charge: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "positions_A": self.positions_A.tolist(),
            "charges_e": self.charges_e.tolist(),
            "weighted_rmse_kJ_mol": self.weighted_rmse_kJ_mol,
            "relative_rmse": self.relative_rmse,
            "unweighted_rmse_kJ_mol": self.unweighted_rmse_kJ_mol,
            "runtime_seconds": self.runtime_seconds,
            "objective_evaluations": self.objective_evaluations,
            "history": self.history,
            "fixed_total_charge": self.fixed_total_charge,
        }


def boltzmann_weights(
    target_energies: torch.Tensor,
    temperature_K: float,
    weight_floor: float,
) -> torch.Tensor:
    thermal = 8.31446261815324e-3 * float(temperature_K)
    shifted = target_energies - torch.min(target_energies)
    weights = torch.exp(-shifted / thermal)
    weights = torch.maximum(
        weights,
        torch.as_tensor(float(weight_floor), device=weights.device, dtype=weights.dtype),
    )
    return weights / torch.sum(weights)


def energy_error_statistics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    difference = predicted - target
    weighted_rmse = torch.sqrt(torch.sum(weights * difference * difference))
    unweighted_rmse = torch.sqrt(torch.mean(difference * difference))
    target_scale = torch.sqrt(torch.sum(weights * target * target)).clamp_min(1.0e-10)
    return weighted_rmse, weighted_rmse / target_scale, unweighted_rmse


def fit_local_model(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target_energies: torch.Tensor,
    initial_positions_A: np.ndarray,
    initial_charges_e: np.ndarray,
    *,
    fixed_total_charge_e: float | None,
    position_radius_fraction: float,
    temperature_K: float,
    weight_floor: float,
    adam_steps: int,
    adam_learning_rate: float,
    lbfgs_steps: int,
    lbfgs_history_size: int,
    gradient_clip_norm: float,
    charge_scale: float = 1.0,
    position_scale: float = 1.0,
) -> FitResult:
    """Fit charge positions and magnitudes with Adam warmup followed by L-BFGS (strong Wolfe)."""
    model = ChargeModel(
        initial_positions_A,
        initial_charges_e,
        maximum_radius_A=float(position_radius_fraction) * engine.radius_A,
        fixed_total_charge_e=fixed_total_charge_e,
        charge_scale=charge_scale,
        position_scale=position_scale,
        device=engine.device,
        dtype=engine.dtype,
    )
    weights = boltzmann_weights(target_energies, temperature_K, weight_floor)
    target_scale = torch.sqrt(torch.sum(weights * target_energies * target_energies)).clamp_min(1.0e-8)
    history: list[dict[str, float]] = []
    evaluation_count = 0
    started = time.perf_counter()

    def loss_value() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal evaluation_count
        evaluation_count += 1
        predicted = engine.energies(model.positions(), model.charges(), dataset)
        difference = predicted - target_energies
        normalized_mse = torch.sum(weights * difference * difference) / (target_scale * target_scale)
        return normalized_mse, predicted

    if int(adam_steps) > 0:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(adam_learning_rate))
        for step in range(int(adam_steps)):
            optimizer.zero_grad(set_to_none=True)
            loss, predicted = loss_value()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
            optimizer.step()
            if step == 0 or (step + 1) % 20 == 0 or step + 1 == int(adam_steps):
                with torch.no_grad():
                    weighted, relative, unweighted = energy_error_statistics(predicted, target_energies, weights)
                    history.append(
                        {
                            "stage": 0.0,
                            "step": float(step + 1),
                            "weighted_rmse_kJ_mol": float(weighted.detach().cpu()),
                            "relative_rmse": float(relative.detach().cpu()),
                            "unweighted_rmse_kJ_mol": float(unweighted.detach().cpu()),
                        }
                    )

    if int(lbfgs_steps) > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.8,
            max_iter=int(lbfgs_steps),
            history_size=int(lbfgs_history_size),
            line_search_fn="strong_wolfe",
            tolerance_grad=1.0e-11,
            tolerance_change=1.0e-13,
        )
        closure_steps = 0

        def closure() -> torch.Tensor:
            nonlocal closure_steps
            closure_steps += 1
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = loss_value()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
            return loss

        lbfgs.step(closure)
    else:
        closure_steps = 0

    with torch.no_grad():
        final_positions = model.positions()
        final_charges = model.charges()
        final_predictions = engine.energies(final_positions, final_charges, dataset)
        weighted, relative, unweighted = energy_error_statistics(final_predictions, target_energies, weights)
        history.append(
            {
                "stage": 1.0,
                "step": float(closure_steps),
                "weighted_rmse_kJ_mol": float(weighted.detach().cpu()),
                "relative_rmse": float(relative.detach().cpu()),
                "unweighted_rmse_kJ_mol": float(unweighted.detach().cpu()),
            }
        )

    return FitResult(
        positions_A=final_positions.detach().cpu().numpy(),
        charges_e=final_charges.detach().cpu().numpy(),
        weighted_rmse_kJ_mol=float(weighted.detach().cpu()),
        relative_rmse=float(relative.detach().cpu()),
        unweighted_rmse_kJ_mol=float(unweighted.detach().cpu()),
        runtime_seconds=time.perf_counter() - started,
        objective_evaluations=evaluation_count,
        history=history,
        fixed_total_charge=fixed_total_charge_e is not None,
    )


def assignment_metrics(
    candidate_positions_A: np.ndarray,
    candidate_charges_e: np.ndarray,
    reference_positions_A: np.ndarray,
    reference_charges_e: np.ndarray,
    *,
    allow_global_sign_flip: bool,
) -> dict[str, float | bool]:
    """Compare candidate vs reference charges up to permutation (and optional global sign flip).

    Uses exact enumeration for n <= 7 and Hungarian linear-sum assignment for n > 7.
    """
    cand_pos = np.asarray(candidate_positions_A, dtype=np.float64)
    cand_q = np.asarray(candidate_charges_e, dtype=np.float64)
    ref_pos = np.asarray(reference_positions_A, dtype=np.float64)
    ref_q = np.asarray(reference_charges_e, dtype=np.float64)
    count = ref_q.size
    if cand_q.size != count:
        return {"position_rms_A": float("nan"), "charge_rms_e": float("nan"), "global_sign_flipped": False}

    signs = (1.0, -1.0) if allow_global_sign_flip else (1.0,)
    best: tuple[float, float, bool, float] | None = None

    if count <= 7:
        for sign in signs:
            signed_q = sign * cand_q
            for perm in itertools.permutations(range(count)):
                order = np.asarray(perm, dtype=np.int64)
                pos_rms = float(np.sqrt(np.mean(np.sum((cand_pos[order] - ref_pos) ** 2, axis=1))))
                q_rms = float(np.sqrt(np.mean((signed_q[order] - ref_q) ** 2)))
                score = pos_rms + 3.0 * q_rms
                if best is None or score < best[0]:
                    best = (score, pos_rms, sign < 0.0, q_rms)
    else:
        for sign in signs:
            signed_q = sign * cand_q
            d2 = np.sum((cand_pos[:, None, :] - ref_pos[None, :, :]) ** 2, axis=2)
            dq2 = (signed_q[:, None] - ref_q[None, :]) ** 2
            cost = d2 + 9.0 * dq2
            row_ind, col_ind = linear_sum_assignment(cost)
            # map ref index -> cand index
            inv = np.empty(count, dtype=np.int64)
            inv[col_ind] = row_ind
            pos_rms = float(np.sqrt(np.mean(np.sum((cand_pos[inv] - ref_pos) ** 2, axis=1))))
            q_rms = float(np.sqrt(np.mean((signed_q[inv] - ref_q) ** 2)))
            score = pos_rms + 3.0 * q_rms
            if best is None or score < best[0]:
                best = (score, pos_rms, sign < 0.0, q_rms)

    assert best is not None
    return {
        "position_rms_A": best[1],
        "charge_rms_e": best[3],
        "global_sign_flipped": best[2],
    }


def random_charge_model(
    charge_count: int,
    radius_A: float,
    total_charge_e: float | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    directions = rng.normal(size=(int(charge_count), 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = 0.9 * float(radius_A) * rng.random(int(charge_count)) ** (1.0 / 3.0)
    positions = directions * radii[:, None]
    charges = rng.normal(scale=0.65, size=int(charge_count))
    if total_charge_e is not None:
        charges += (float(total_charge_e) - np.sum(charges)) / int(charge_count)
    return positions, charges


def perturb_exact_model(
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    *,
    position_sigma_A: float,
    charge_sigma_e: float,
    maximum_radius_A: float,
    fixed_total_charge: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    positions = project_positions(
        np.asarray(positions_A, dtype=np.float64)
        + rng.normal(scale=float(position_sigma_A), size=np.asarray(positions_A).shape),
        maximum_radius_A,
    )
    charges = np.asarray(charges_e, dtype=np.float64) + rng.normal(
        scale=float(charge_sigma_e), size=np.asarray(charges_e).shape
    )
    if fixed_total_charge:
        charges += (np.sum(charges_e) - np.sum(charges)) / charges.size
    return positions, charges


def fit_keyword_arguments(config: dict[str, Any]) -> dict[str, Any]:
    opt = config["optimization"]
    samp = config["sampling"]
    return {
        "position_radius_fraction": opt["position_radius_fraction"],
        "temperature_K": samp["boltzmann_temperature_K"],
        "weight_floor": samp["boltzmann_weight_floor"],
        "adam_steps": opt["adam_steps"],
        "adam_learning_rate": opt["adam_learning_rate"],
        "lbfgs_steps": opt["lbfgs_steps"],
        "lbfgs_history_size": opt["lbfgs_history_size"],
        "gradient_clip_norm": opt["gradient_clip_norm"],
    }


def initial_relative_error(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target_energies: torch.Tensor,
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    config: dict[str, Any],
) -> float:
    with torch.no_grad():
        prediction = engine.energies(positions_A, charges_e, dataset)
        weights = boltzmann_weights(
            target_energies,
            config["sampling"]["boltzmann_temperature_K"],
            config["sampling"]["boltzmann_weight_floor"],
        )
        _, relative, _ = energy_error_statistics(prediction, target_energies, weights)
    return float(relative.detach().cpu())


def run_fixed_total_experiment(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target_energies: torch.Tensor,
    reference_positions_A: np.ndarray,
    reference_charges_e: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare free vs hard-fixed net total charge from identical perturbations."""
    opt = config["optimization"]
    rng = np.random.default_rng(int(config["random_seed"]) + 101)
    total_charge = float(np.sum(reference_charges_e))
    rows: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    repetitions = max(3, int(opt["basin_repetitions"]))
    local_args = fit_keyword_arguments(config)
    local_args["adam_steps"] = int(opt["local_stability_adam_steps"])
    local_args["lbfgs_steps"] = int(opt["local_stability_lbfgs_steps"])

    for fixed in (False, True):
        for rep in range(repetitions):
            init_pos, init_q = perturb_exact_model(
                reference_positions_A,
                reference_charges_e,
                position_sigma_A=0.07 * engine.radius_A,
                charge_sigma_e=0.07,
                maximum_radius_A=0.98 * engine.radius_A,
                fixed_total_charge=fixed,
                rng=rng,
            )
            result = fit_local_model(
                engine,
                dataset,
                target_energies,
                init_pos,
                init_q,
                fixed_total_charge_e=total_charge if fixed else None,
                **local_args,
            )
            metrics = assignment_metrics(
                result.positions_A,
                result.charges_e,
                reference_positions_A,
                reference_charges_e,
                allow_global_sign_flip=not fixed,
            )
            rows.append(
                {
                    "fixed_total_charge": fixed,
                    "repetition": rep,
                    "weighted_rmse_kJ_mol": result.weighted_rmse_kJ_mol,
                    "relative_rmse": result.relative_rmse,
                    "position_rms_A": metrics["position_rms_A"],
                    "charge_rms_e": metrics["charge_rms_e"],
                    "global_sign_flipped": metrics["global_sign_flipped"],
                    "runtime_seconds": result.runtime_seconds,
                    "objective_evaluations": result.objective_evaluations,
                }
            )
            models.append(
                {
                    "experiment": "fixed_total_charge",
                    "fixed_total_charge": fixed,
                    "repetition": rep,
                    "fit": result.as_dict(),
                }
            )
    return rows, models


def run_basin_experiment(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target_energies: torch.Tensor,
    reference_positions_A: np.ndarray,
    reference_charges_e: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Perturb-and-recover local basin of attraction around the exact n-charge solution."""
    opt = config["optimization"]
    rng = np.random.default_rng(int(config["random_seed"]) + 202)
    total_charge = float(np.sum(reference_charges_e))
    rows: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    levels = list(zip(opt["basin_position_sigma_fractions"], opt["basin_charge_sigma_e"]))
    local_args = fit_keyword_arguments(config)
    local_args["adam_steps"] = int(opt["local_stability_adam_steps"])
    local_args["lbfgs_steps"] = int(opt["local_stability_lbfgs_steps"])

    for pos_frac, q_sigma in levels:
        for rep in range(int(opt["basin_repetitions"])):
            init_pos, init_q = perturb_exact_model(
                reference_positions_A,
                reference_charges_e,
                position_sigma_A=float(pos_frac) * engine.radius_A,
                charge_sigma_e=float(q_sigma),
                maximum_radius_A=0.98 * engine.radius_A,
                fixed_total_charge=True,
                rng=rng,
            )
            result = fit_local_model(
                engine,
                dataset,
                target_energies,
                init_pos,
                init_q,
                fixed_total_charge_e=total_charge,
                **local_args,
            )
            metrics = assignment_metrics(
                result.positions_A,
                result.charges_e,
                reference_positions_A,
                reference_charges_e,
                allow_global_sign_flip=False,
            )
            success = (
                metrics["position_rms_A"] <= float(opt["success_position_rms_A"])
                and metrics["charge_rms_e"] <= float(opt["success_charge_rms_e"])
                and result.relative_rmse <= float(opt["success_relative_energy_rmse"])
            )
            rows.append(
                {
                    "position_sigma_fraction": float(pos_frac),
                    "position_sigma_A": float(pos_frac) * engine.radius_A,
                    "charge_sigma_e": float(q_sigma),
                    "repetition": rep,
                    "weighted_rmse_kJ_mol": result.weighted_rmse_kJ_mol,
                    "relative_rmse": result.relative_rmse,
                    "position_rms_A": metrics["position_rms_A"],
                    "charge_rms_e": metrics["charge_rms_e"],
                    "success": bool(success),
                    "runtime_seconds": result.runtime_seconds,
                }
            )
            models.append(
                {
                    "experiment": "local_basin",
                    "position_sigma_fraction": float(pos_frac),
                    "charge_sigma_e": float(q_sigma),
                    "repetition": rep,
                    "fit": result.as_dict(),
                }
            )
    return rows, models


def run_initialization_experiment(
    engine: SingleSpherePairSpectralEngine,
    dataset: OrientationDataset,
    target_energies: torch.Tensor,
    reference_positions_A: np.ndarray,
    reference_charges_e: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Charge compression hierarchy n = N_ref -> 1: backward elimination vs random starts."""
    opt = config["optimization"]
    total_charge = float(np.sum(reference_charges_e))
    n_ref = len(reference_charges_e)
    rows: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []

    continuation: dict[int, tuple[np.ndarray, np.ndarray]] = {
        n_ref: (
            np.asarray(reference_positions_A, dtype=np.float64).copy(),
            np.asarray(reference_charges_e, dtype=np.float64).copy(),
        )
    }
    rows.append(
        {
            "method": "backward_elimination",
            "n_charges": n_ref,
            "restart": 0,
            "initial_relative_rmse": 0.0,
            "final_relative_rmse": 0.0,
            "weighted_rmse_kJ_mol": 0.0,
            "runtime_seconds": 0.0,
        }
    )
    models.append(
        {
            "experiment": "initialization",
            "method": "backward_elimination",
            "n_charges": n_ref,
            "fit": FitResult(
                positions_A=np.asarray(reference_positions_A, dtype=np.float64).copy(),
                charges_e=np.asarray(reference_charges_e, dtype=np.float64).copy(),
                weighted_rmse_kJ_mol=0.0,
                relative_rmse=0.0,
                unweighted_rmse_kJ_mol=0.0,
                runtime_seconds=0.0,
                objective_evaluations=0,
                history=[],
                fixed_total_charge=True,
            ).as_dict(),
        }
    )

    fit_args = fit_keyword_arguments(config)
    for charge_count in range(n_ref - 1, 0, -1):
        prior_pos, prior_q = continuation[charge_count + 1]
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        for rem_idx in range(charge_count + 1):
            pos = np.delete(prior_pos, rem_idx, axis=0)
            q = np.delete(prior_q, rem_idx)
            q = q + prior_q[rem_idx] / charge_count
            err = initial_relative_error(engine, dataset, target_energies, pos, q, config)
            candidates.append((err, pos, q))
        init_err, init_pos, init_q = min(candidates, key=lambda item: item[0])
        result = fit_local_model(
            engine,
            dataset,
            target_energies,
            init_pos,
            init_q,
            fixed_total_charge_e=total_charge,
            **fit_args,
        )
        continuation[charge_count] = (result.positions_A, result.charges_e)
        rows.append(
            {
                "method": "backward_elimination",
                "n_charges": charge_count,
                "restart": 0,
                "initial_relative_rmse": init_err,
                "final_relative_rmse": result.relative_rmse,
                "weighted_rmse_kJ_mol": result.weighted_rmse_kJ_mol,
                "runtime_seconds": result.runtime_seconds,
            }
        )
        models.append(
            {
                "experiment": "initialization",
                "method": "backward_elimination",
                "n_charges": charge_count,
                "fit": result.as_dict(),
            }
        )

    rng = np.random.default_rng(int(config["random_seed"]) + 303)
    for charge_count in opt["candidate_charge_counts"]:
        for restart in range(int(opt["random_restarts_per_n"])):
            init_pos, init_q = random_charge_model(int(charge_count), 0.95 * engine.radius_A, total_charge, rng)
            init_err = initial_relative_error(engine, dataset, target_energies, init_pos, init_q, config)
            result = fit_local_model(
                engine,
                dataset,
                target_energies,
                init_pos,
                init_q,
                fixed_total_charge_e=total_charge,
                **fit_args,
            )
            rows.append(
                {
                    "method": "random",
                    "n_charges": int(charge_count),
                    "restart": restart,
                    "initial_relative_rmse": init_err,
                    "final_relative_rmse": result.relative_rmse,
                    "weighted_rmse_kJ_mol": result.weighted_rmse_kJ_mol,
                    "runtime_seconds": result.runtime_seconds,
                }
            )
            models.append(
                {
                    "experiment": "initialization",
                    "method": "random",
                    "n_charges": int(charge_count),
                    "restart": restart,
                    "fit": result.as_dict(),
                }
            )
    return rows, models
