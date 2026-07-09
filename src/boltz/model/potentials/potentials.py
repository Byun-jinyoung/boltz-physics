from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Set, List, Union

import torch
import numpy as np
from boltz.data import const
from boltz.model.potentials.utils.gradient_protection import GradientProtection
from boltz.model.potentials.schedules import (
    ParameterSchedule,
    ExponentialInterpolation,
    PiecewiseStepFunction,
)
from boltz.model.loss.diffusionv2 import weighted_rigid_align


class Potential(ABC):
    def __init__(
        self,
        parameters: Optional[
            Dict[str, Union[ParameterSchedule, float, int, bool]]
        ] = None,
    ):
        self.parameters = parameters
        self._steering_debug_enabled = False  # Global steering debug flag
        self._steering_call_count = 0
        # FK-Steering: Gradient protection instance variables
        self.previous_gradient = None
        self.max_gradient_norm = None
        self.per_pair_threshold = 12.0
        self.per_pair_alpha = 12.0
        self.per_pair_max_cap = 50.0

    def enable_steering_debug(self, enabled: bool = True) -> None:
        """Enable/disable steering debug logging for this potential."""
        self._steering_debug_enabled = enabled

    def _log_steering(self, message: str) -> None:
        """Log steering debug message."""
        if self._steering_debug_enabled or (hasattr(self, 'debug_enabled') and self.debug_enabled):
            print(f"[{self.__class__.__name__} STEER] {message}")

    def _apply_gradient_protection(self, grad_atom: torch.Tensor) -> torch.Tensor:
        """Apply gradient capping and NaN/Inf protection for numerical stability.

        Protection steps:
        1. NaN/Inf recovery with fallback to previous gradient
        2. Optional global norm capping (if max_gradient_norm is set)
        3. Storage of valid gradients for future fallback
        """
        if grad_atom is None:
            return grad_atom

        potential_name = self.__class__.__name__
        gradient_before = torch.norm(grad_atom).item()

        # Step 1: NaN/Inf recovery
        grad_atom, was_recovered = GradientProtection.recover_nan_inf(
            grad_atom, fallback=self.previous_gradient
        )

        if was_recovered:
            self._log_steering("NaN/Inf detected, using fallback gradient")
            return grad_atom

        # Step 2: Global norm capping
        if self.max_gradient_norm is not None:
            grad_atom = GradientProtection.clamp_global_norm(
                grad_atom, max_norm=self.max_gradient_norm
            )

        # Step 3: Store valid gradient for future fallback
        self.previous_gradient = grad_atom.clone().detach()

        return grad_atom

    def _apply_per_pair_cap(
        self,
        grad_per_pair: torch.Tensor,
        threshold: float = 12.0,
        alpha: float = 12.0,
        max_cap: float = 50.0,
        dEnergy: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply per-pair gradient capping with Log Compression.

        Args:
            grad_per_pair: Gradient tensor, shape (n_atoms_per_pair, n_pairs, 3)
            threshold: Soft threshold below which gradients are unchanged
            alpha: Compression strength
            max_cap: Hard maximum for numerical safety
            dEnergy: Energy derivative per pair for effective norm calculation
        """
        if grad_per_pair is None or grad_per_pair.numel() == 0:
            return grad_per_pair

        # Delegate to GradientProtection
        grad_capped = GradientProtection.log_compress_per_pair(
            grad_per_pair,
            threshold=threshold,
            alpha=alpha,
            max_cap=max_cap,
            dEnergy=dEnergy,
        )

        return grad_capped

    def _apply_per_pair_gradient_cap(
        self,
        grad_value: torch.Tensor,
        index: torch.Tensor,
        dEnergy: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply per-pair gradient capping preserving Newton's 3rd Law.

        This method applies the SAME scale factor to all atoms within each
        constraint group (pair/triplet/quadruplet), ensuring force balance.
        """
        threshold = getattr(self, 'per_pair_threshold', 12.0)
        alpha = getattr(self, 'per_pair_alpha', 12.0)
        max_cap = getattr(self, 'per_pair_max_cap', 50.0)

        if threshold <= 0:
            return grad_value

        if grad_value is None or grad_value.numel() == 0:
            return grad_value

        original_shape = grad_value.shape
        batch_size = original_shape[0] if len(original_shape) == 4 else 1
        n_atoms_per_pair = original_shape[-3]
        n_pairs = original_shape[-2]

        # Reshape for capping
        if len(original_shape) == 4:
            grad_reshaped = grad_value.permute(1, 0, 2, 3).reshape(
                n_atoms_per_pair, batch_size * n_pairs, 3
            )
        else:
            grad_reshaped = grad_value

        dEnergy_reshaped = None
        if dEnergy is not None:
            dEnergy_reshaped = dEnergy.reshape(-1)

        # Apply capping
        grad_capped = self._apply_per_pair_cap(
            grad_reshaped,
            threshold=threshold,
            alpha=alpha,
            max_cap=max_cap,
            dEnergy=dEnergy_reshaped,
        )

        # Restore shape
        if len(original_shape) == 4:
            grad_capped = grad_capped.reshape(
                n_atoms_per_pair, batch_size, n_pairs, 3
            ).permute(1, 0, 2, 3)

        return grad_capped

    def compute_numerical_gradient(self, coords, feats, parameters, eps=1e-3):
        """Compute numerical gradient using finite difference method.

        Uses central difference: f'(x) ≈ [f(x + h) - f(x - h)] / (2h)
        """
        coords_stable = coords
        numerical_grad = torch.zeros_like(coords_stable)

        for batch_idx in range(coords_stable.shape[0]):
            for atom_idx in range(coords_stable.shape[1]):
                for coord_idx in range(3):
                    coords_plus = coords_stable.clone()
                    coords_minus = coords_stable.clone()

                    coords_plus[batch_idx, atom_idx, coord_idx] += eps
                    coords_minus[batch_idx, atom_idx, coord_idx] -= eps

                    energy_plus = self.compute(coords_plus, feats, parameters)
                    energy_minus = self.compute(coords_minus, feats, parameters)

                    if energy_plus is not None and energy_minus is not None:
                        numerical_grad[batch_idx, atom_idx, coord_idx] = (
                            energy_plus[batch_idx] - energy_minus[batch_idx]
                        ) / (2 * eps)

        return numerical_grad

    def compute_numerical_gradient_vectorized(self, coords, feats, parameters, eps=1e-3):
        """Compute numerical gradient using a fully vectorized finite difference method.

        Creates all perturbed coordinates at once and computes energies in two batch calls.
        """
        batch_size, num_atoms, _ = coords.shape
        num_perturbations = num_atoms * 3

        coords_repeated = coords.unsqueeze(1).expand(-1, num_perturbations, -1, -1)

        mask = torch.eye(num_perturbations, device=coords.device, dtype=coords.dtype)
        mask = mask.view(num_perturbations, num_atoms, 3)
        mask = mask.unsqueeze(0)

        coords_plus = coords_repeated + eps * mask
        coords_minus = coords_repeated - eps * mask

        coords_plus_flat = coords_plus.view(-1, num_atoms, 3)
        coords_minus_flat = coords_minus.view(-1, num_atoms, 3)

        feats_expanded = self._expand_features(feats, num_perturbations)

        try:
            energy_plus = self.compute(coords_plus_flat, feats_expanded, parameters)
            energy_minus = self.compute(coords_minus_flat, feats_expanded, parameters)
        except RuntimeError as e:
            if "out of memory" in str(e):
                print("OOM Error: The vectorized gradient calculation ran out of memory.")
            raise e

        numerical_grad = (energy_plus - energy_minus) / (2 * eps)
        numerical_grad = numerical_grad.view(batch_size, num_atoms, 3)

        return numerical_grad

    def _expand_features(self, feats, num_repeats):
        """Expand features to match repeated batch size for vectorized computation."""
        feats_expanded = {}
        for key, value in feats.items():
            if isinstance(value, list) and all(isinstance(t, torch.Tensor) for t in value):
                feats_expanded[key] = [
                    tensor for tensor in value for _ in range(num_repeats)
                ]
            elif isinstance(value, torch.Tensor):
                expanded_tensor = value.repeat_interleave(num_repeats, dim=0)
                feats_expanded[key] = expanded_tensor
            else:
                feats_expanded[key] = value
        return feats_expanded

    def validate_gradients(self, analytic_grad, numerical_grad, rtol=1e-2, atol=1e-2):
        """Validate pre-computed analytic and numerical gradients."""
        if analytic_grad.shape != numerical_grad.shape:
            raise ValueError(
                f"Gradient shape mismatch: analytic {analytic_grad.shape} vs "
                f"numerical {numerical_grad.shape}"
            )

        abs_error = torch.abs(analytic_grad - numerical_grad)
        numerical_grad_safe = torch.where(
            torch.abs(numerical_grad) < 1e-8,
            torch.ones_like(numerical_grad) * 1e-8,
            numerical_grad
        )
        rel_error = abs_error / torch.abs(numerical_grad_safe)

        max_abs_error = torch.max(abs_error).item()
        max_rel_error = torch.max(rel_error).item()
        mean_abs_error = torch.mean(abs_error).item()
        mean_rel_error = torch.mean(rel_error).item()

        analytic_norm = torch.norm(analytic_grad).item()
        numerical_norm = torch.norm(numerical_grad).item()

        abs_valid = torch.all(abs_error < atol)
        rel_valid = torch.all(rel_error < rtol)

        min_grad_norm = 1e-8
        if analytic_norm < min_grad_norm and numerical_norm < min_grad_norm:
            is_valid = True
        else:
            is_valid = abs_valid and rel_valid

        return {
            'is_valid': is_valid,
            'max_abs_error': max_abs_error,
            'max_rel_error': max_rel_error,
            'mean_abs_error': mean_abs_error,
            'mean_rel_error': mean_rel_error,
            'analytic_norm': analytic_norm,
            'numerical_norm': numerical_norm,
            'tolerance_used': {'rtol': rtol, 'atol': atol}
        }

    def validate_gradient_implementation(self, coords, feats, parameters, validation_config=None):
        """Validate gradient implementation with adaptive parameters."""
        config = self._get_validation_config(validation_config)

        original_threshold = getattr(self, 'per_pair_threshold', None)
        if original_threshold is not None:
            self.per_pair_threshold = 0

        if config['use_float64']:
            coords = coords.double()

        analytic_grad = self.compute_gradient(coords, feats, parameters)
        analytic_norm = torch.norm(analytic_grad).item()

        if analytic_norm < 1e-10:
            if original_threshold is not None:
                self.per_pair_threshold = original_threshold
            return {
                'status': 'SKIP',
                'reason': 'Gradient norm too small',
                'analytic_norm': analytic_norm
            }

        results = []
        eps_values = config['eps_values']

        for eps in eps_values:
            numerical_grad = self.compute_numerical_gradient(coords, feats, parameters, eps=eps)
            abs_error = torch.abs(analytic_grad - numerical_grad).max().item()
            rel_error = abs_error / analytic_norm
            results.append({
                'eps': eps,
                'abs_error': abs_error,
                'rel_error': rel_error,
                'accuracy_pass': rel_error < config['accuracy_threshold']
            })

        convergence_pass = self._check_convergence(results, config['convergence_threshold'])
        accuracy_pass = all(r['accuracy_pass'] for r in results)
        overall_pass = accuracy_pass and convergence_pass

        if original_threshold is not None:
            self.per_pair_threshold = original_threshold

        return {
            'status': 'PASS' if overall_pass else 'FAIL',
            'accuracy_pass': accuracy_pass,
            'convergence_pass': convergence_pass,
            'results': results,
            'analytic_norm': analytic_norm,
            'potential_type': self.__class__.__name__
        }

    def _get_validation_config(self, user_config=None):
        """Get validation configuration with potential-specific defaults."""
        config = {
            'eps_values': [5e-3, 2.5e-3, 1.25e-3, 6.25e-4],
            'accuracy_threshold': 0.01,
            'convergence_threshold': 0.15,
            'use_float64': False
        }

        if self.__class__.__name__ == "AmberBondPotential":
            config['eps_values'] = [1e-3, 5e-4, 2.5e-4, 1.25e-4]
            config['use_float64'] = True
        elif self.__class__.__name__ == "AmberAnglePotential":
            config['eps_values'] = [2e-3, 1e-3, 5e-4, 2.5e-4]
        elif self.__class__.__name__ == "AmberDihedralPotential":
            config['eps_values'] = [5e-3, 2.5e-3, 1.25e-3, 6.25e-4]
            config['accuracy_threshold'] = 0.75

        if user_config:
            config.update(user_config)

        return config

    def _check_convergence(self, results, threshold):
        """Check O(h²) convergence for central difference."""
        if len(results) < 2:
            return False

        errors = [r['abs_error'] for r in results]
        if max(errors) < 1e-10:
            return True

        for i in range(len(errors) - 1):
            if errors[i] < 1e-10:
                continue
            ratio = errors[i+1] / errors[i]
            expected = 0.25
            if abs(ratio - expected) > threshold:
                return False

        return True

    def get_type(self) -> str:
        """Get potential type for gamma-region aware adaptive scaling.

        Returns:
            potential_type: One of 'bonded', 'vdw', 'electrostatic', 'other'
        """
        class_name = self.__class__.__name__.lower()

        if any(keyword in class_name for keyword in ['bond', 'angle', 'dihedral']):
            return 'bonded'
        elif any(keyword in class_name for keyword in ['vdw', 'nonbonded', 'lennard']):
            return 'vdw'
        elif any(keyword in class_name for keyword in ['electro', 'charge', 'coulomb']):
            return 'electrostatic'
        else:
            return 'other'

    def compute(self, coords, feats, parameters):
        index, args, com_args, ref_args, operator_args = self.compute_args(
            feats, parameters
        )

        if index.shape[1] == 0:
            return torch.zeros(coords.shape[:-2], device=coords.device)

        if com_args is not None:
            com_index, atom_pad_mask = com_args
            unpad_com_index = com_index[atom_pad_mask]
            unpad_coords = coords[..., atom_pad_mask, :]
            coords = torch.zeros(
                (*unpad_coords.shape[:-2], unpad_com_index.max() + 1, 3),
                device=coords.device,
            ).scatter_reduce(
                -2,
                unpad_com_index.unsqueeze(-1).expand_as(unpad_coords),
                unpad_coords,
                "mean",
            )
        else:
            com_index, atom_pad_mask = None, None

        if ref_args is not None:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = ref_args
            coords = coords[..., ref_atom_index, :]
        else:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = (
                None,
                None,
                None,
                None,
            )

        if operator_args is not None:
            negation_mask, union_index = operator_args
        else:
            negation_mask, union_index = None, None

        value = self.compute_variable(
            coords,
            index,
            ref_coords=ref_coords,
            ref_mask=ref_mask,
            compute_gradient=False,
        )
        energy = self.compute_function(
            value, *args, negation_mask=negation_mask, compute_derivative=False
        )

        if union_index is not None:
            neg_exp_energy = torch.exp(-1 * parameters["union_lambda"] * energy)
            Z = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(neg_exp_energy),
                neg_exp_energy,
                "sum",
            )
            softmax_energy = neg_exp_energy / Z[..., union_index]
            softmax_energy[Z[..., union_index] == 0] = 0
            return (energy * softmax_energy).sum(dim=-1)

        return energy.sum(dim=tuple(range(1, energy.dim())))

    def compute_gradient(self, coords, feats, parameters):
        self._steering_call_count += 1

        index, args, com_args, ref_args, operator_args = self.compute_args(
            feats, parameters
        )
        if index.shape[1] == 0:
            if self._steering_debug_enabled or (hasattr(self, 'debug_enabled') and self.debug_enabled):
                self._log_steering(f"No constraints (index.shape[1]=0), returning zero gradient")
            return torch.zeros_like(coords)

        if com_args is not None:
            com_index, atom_pad_mask = com_args
            unpad_coords = coords[..., atom_pad_mask, :]
            unpad_com_index = com_index[atom_pad_mask]
            coords = torch.zeros(
                (*unpad_coords.shape[:-2], unpad_com_index.max() + 1, 3),
                device=coords.device,
            ).scatter_reduce(
                -2,
                unpad_com_index.unsqueeze(-1).expand_as(unpad_coords),
                unpad_coords,
                "mean",
            )
            com_counts = torch.bincount(com_index[atom_pad_mask])
        else:
            com_index, atom_pad_mask = None, None

        if ref_args is not None:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = ref_args
            coords = coords[..., ref_atom_index, :]
        else:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = (
                None,
                None,
                None,
                None,
            )

        if operator_args is not None:
            negation_mask, union_index = operator_args
        else:
            negation_mask, union_index = None, None

        value, grad_value = self.compute_variable(
            coords,
            index,
            ref_coords=ref_coords,
            ref_mask=ref_mask,
            compute_gradient=True,
        )
        energy, dEnergy = self.compute_function(
            value, 
            *args, negation_mask=negation_mask, compute_derivative=True
        )
        if union_index is not None:
            neg_exp_energy = torch.exp(-1 * parameters["union_lambda"] * energy)
            Z = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(energy),
                neg_exp_energy,
                "sum",
            )
            softmax_energy = neg_exp_energy / Z[..., union_index]
            softmax_energy[Z[..., union_index] == 0] = 0
            f = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(energy),
                energy * softmax_energy,
                "sum",
            )
            dSoftmax = (
                dEnergy
                * softmax_energy
                * (1 + parameters["union_lambda"] * (energy - f[..., union_index]))
            )
            prod = dSoftmax.tile(grad_value.shape[-3]).unsqueeze(
                -1
            ) * grad_value.flatten(start_dim=-3, end_dim=-2)
            if prod.dim() > 3:
                prod = prod.sum(dim=list(range(1, prod.dim() - 2)))
            grad_atom = torch.zeros_like(coords).scatter_reduce(
                -2,
                index.flatten(start_dim=0, end_dim=1)
                .unsqueeze(-1)
                .expand((*coords.shape[:-2], -1, 3)),
                prod,
                "sum",
            )
        else:
            prod = dEnergy.tile(grad_value.shape[-3]).unsqueeze(
                -1
            ) * grad_value.flatten(start_dim=-3, end_dim=-2)
            if prod.dim() > 3:
                prod = prod.sum(dim=list(range(1, prod.dim() - 2)))
            grad_atom = torch.zeros_like(coords).scatter_reduce(
                -2,
                index.flatten(start_dim=0, end_dim=1)
                .unsqueeze(-1)
                .expand((*coords.shape[:-2], -1, 3)),  # 9 x 516 x 3
                prod,
                "sum",
            )

        if com_index is not None:
            grad_atom = grad_atom[..., com_index, :]
        elif ref_token_index is not None:
            grad_atom = grad_atom[..., ref_token_index, :]

        # Steering debug logging
        if self._steering_debug_enabled or (hasattr(self, 'debug_enabled') and self.debug_enabled):
            # Only log occasionally to avoid spam
            should_log = (
                self._steering_call_count <= 3 or
                self._steering_call_count % 50 == 0 or
                grad_atom.norm().item() < 1e-10
            )
            if should_log:
                grad_norm = grad_atom.norm().item()
                energy_sum = energy.sum().item() if energy is not None else 0.0
                n_constraints = index.shape[1]
                non_zero = (grad_atom.abs() > 1e-10).sum().item()
                total = grad_atom.numel()

                self._log_steering(
                    f"call #{self._steering_call_count}: "
                    f"E={energy_sum:.4f}, |∇|={grad_norm:.6f}, "
                    f"constraints={n_constraints}, non-zero={non_zero}/{total}"
                )
                if grad_norm < 1e-10 and n_constraints > 0:
                    self._log_steering(f"WARNING: Zero gradient with {n_constraints} constraints!")
                    # Log additional diagnostic info
                    self._log_steering(f"  dEnergy stats: min={dEnergy.min().item():.6f}, max={dEnergy.max().item():.6f}, norm={dEnergy.norm().item():.6f}")
                    self._log_steering(f"  grad_value shape: {grad_value.shape}")

        return grad_atom

    def compute_parameters(self, t):
        if self.parameters is None:
            return None
        parameters = {
            name: parameter
            if not isinstance(parameter, ParameterSchedule)
            else parameter.compute(t)
            for name, parameter in self.parameters.items()
        }
        return parameters

    @abstractmethod
    def compute_function(
        self, value, *args, negation_mask=None, compute_derivative=False
    ):
        raise NotImplementedError

    @abstractmethod
    def compute_variable(self, coords, index, compute_gradient=False):
        raise NotImplementedError

    @abstractmethod
    def compute_args(self, t, feats, **parameters):
        raise NotImplementedError

    def get_reference_coords(self, feats, parameters):
        return None, None


class FlatBottomPotential(Potential):
    def compute_function(
        self,
        value,
        k,
        lower_bounds,
        upper_bounds,
        negation_mask=None,
        compute_derivative=False,
    ):
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.expand_as(value).clone()
        upper_bounds = upper_bounds.expand_as(value).clone()

        if negation_mask is not None:
            unbounded_below_mask = torch.isneginf(lower_bounds)
            unbounded_above_mask = torch.isposinf(upper_bounds)
            unbounded_mask = unbounded_below_mask + unbounded_above_mask
            assert torch.all(unbounded_mask + negation_mask)
            lower_bounds[~unbounded_above_mask * ~negation_mask] = upper_bounds[
                ~unbounded_above_mask * ~negation_mask
            ]
            upper_bounds[~unbounded_above_mask * ~negation_mask] = float("inf")
            upper_bounds[~unbounded_below_mask * ~negation_mask] = lower_bounds[
                ~unbounded_below_mask * ~negation_mask
            ]
            lower_bounds[~unbounded_below_mask * ~negation_mask] = float("-inf")

        neg_overflow_mask = value < lower_bounds
        pos_overflow_mask = value > upper_bounds

        energy = torch.zeros_like(value)
        energy[neg_overflow_mask] = (k * (lower_bounds - value))[neg_overflow_mask]
        energy[pos_overflow_mask] = (k * (value - upper_bounds))[pos_overflow_mask]
        if not compute_derivative:
            return energy

        dEnergy = torch.zeros_like(value)
        dEnergy[neg_overflow_mask] = (
            -1 * k.expand_as(neg_overflow_mask)[neg_overflow_mask]
        )
        dEnergy[pos_overflow_mask] = (
            1 * k.expand_as(pos_overflow_mask)[pos_overflow_mask]
        )

        return energy, dEnergy


class ReferencePotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords, ref_mask, compute_gradient=False
    ):
        aligned_ref_coords = weighted_rigid_align(
            ref_coords.float(),
            coords[:, index].float(),
            ref_mask,
            ref_mask,
        )

        r = coords[:, index] - aligned_ref_coords
        r_norm = torch.linalg.norm(r, dim=-1)

        if not compute_gradient:
            return r_norm

        r_hat = r / r_norm.unsqueeze(-1)
        grad = (r_hat * ref_mask.unsqueeze(-1)).unsqueeze(1)
        return r_norm, grad


class DistancePotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_ij_norm = torch.linalg.norm(r_ij, dim=-1)
        r_hat_ij = r_ij / r_ij_norm.unsqueeze(-1)

        if not compute_gradient:
            return r_ij_norm

        grad_i = r_hat_ij
        grad_j = -1 * r_hat_ij
        grad = torch.stack((grad_i, grad_j), dim=1)
        return r_ij_norm, grad


class DihedralPotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_kj = coords.index_select(-2, index[2]) - coords.index_select(-2, index[1])
        r_kl = coords.index_select(-2, index[2]) - coords.index_select(-2, index[3])

        n_ijk = torch.cross(r_ij, r_kj, dim=-1)
        n_jkl = torch.cross(r_kj, r_kl, dim=-1)

        r_kj_norm = torch.linalg.norm(r_kj, dim=-1)
        n_ijk_norm = torch.linalg.norm(n_ijk, dim=-1)
        n_jkl_norm = torch.linalg.norm(n_jkl, dim=-1)

        sign_phi = torch.sign(
            r_kj.unsqueeze(-2) @ torch.cross(n_ijk, n_jkl, dim=-1).unsqueeze(-1)
        ).squeeze(-1, -2)
        phi = sign_phi * torch.arccos(
            torch.clamp(
                (n_ijk.unsqueeze(-2) @ n_jkl.unsqueeze(-1)).squeeze(-1, -2)
                / (n_ijk_norm * n_jkl_norm),
                -1 + 1e-8,
                1 - 1e-8,
            )
        )

        if not compute_gradient:
            return phi

        a = (
            (r_ij.unsqueeze(-2) @ r_kj.unsqueeze(-1)).squeeze(-1, -2) / (r_kj_norm**2)
        ).unsqueeze(-1)
        b = (
            (r_kl.unsqueeze(-2) @ r_kj.unsqueeze(-1)).squeeze(-1, -2) / (r_kj_norm**2)
        ).unsqueeze(-1)

        grad_i = n_ijk * (r_kj_norm / n_ijk_norm**2).unsqueeze(-1)
        grad_l = -1 * n_jkl * (r_kj_norm / n_jkl_norm**2).unsqueeze(-1)
        grad_j = (a - 1) * grad_i - b * grad_l
        grad_k = (b - 1) * grad_l - a * grad_i
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=1)
        return phi, grad


class AbsDihedralPotential(DihedralPotential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        if not compute_gradient:
            phi = super().compute_variable(
                coords, index, compute_gradient=compute_gradient
            )
            phi = torch.abs(phi)
            return phi

        phi, grad = super().compute_variable(
            coords, index, compute_gradient=compute_gradient
        )
        grad[(phi < 0)[..., None, :, None].expand_as(grad)] *= -1
        phi = torch.abs(phi)

        return phi, grad


class PoseBustersPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        pair_index = feats["rdkit_bounds_index"][0]
        lower_bounds = feats["rdkit_lower_bounds"][0].clone()
        upper_bounds = feats["rdkit_upper_bounds"][0].clone()
        bond_mask = feats["rdkit_bounds_bond_mask"][0]
        angle_mask = feats["rdkit_bounds_angle_mask"][0]

        lower_bounds[bond_mask * ~angle_mask] *= 1.0 - parameters["bond_buffer"]
        upper_bounds[bond_mask * ~angle_mask] *= 1.0 + parameters["bond_buffer"]
        lower_bounds[~bond_mask * angle_mask] *= 1.0 - parameters["angle_buffer"]
        upper_bounds[~bond_mask * angle_mask] *= 1.0 + parameters["angle_buffer"]
        lower_bounds[bond_mask * angle_mask] *= 1.0 - min(
            parameters["bond_buffer"], parameters["angle_buffer"]
        )
        upper_bounds[bond_mask * angle_mask] *= 1.0 + min(
            parameters["bond_buffer"], parameters["angle_buffer"]
        )
        lower_bounds[~bond_mask * ~angle_mask] *= 1.0 - parameters["clash_buffer"]
        upper_bounds[~bond_mask * ~angle_mask] = float("inf")

        vdw_radii = torch.zeros(
            const.num_elements, dtype=torch.float32, device=pair_index.device
        )
        vdw_radii[1:119] = torch.tensor(
            const.vdw_radii, dtype=torch.float32, device=pair_index.device
        )
        atom_vdw_radii = (
            feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
        ).squeeze(-1)[0]
        bond_cutoffs = 0.35 + atom_vdw_radii[pair_index].mean(dim=0)
        lower_bounds[~bond_mask] = torch.max(lower_bounds[~bond_mask], bond_cutoffs[~bond_mask])
        upper_bounds[bond_mask] = torch.min(upper_bounds[bond_mask], bond_cutoffs[bond_mask])

        k = torch.ones_like(lower_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class ConnectionsPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        pair_index = feats["connected_atom_index"][0]
        lower_bounds = None
        upper_bounds = torch.full(
            (pair_index.shape[1],), parameters["buffer"], device=pair_index.device
        )
        k = torch.ones_like(upper_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class VDWOverlapPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
            )
            .squeeze(-1)
            .long()
        )[0]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()
        chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
        single_ion_mask = (chain_sizes > 1)[atom_chain_id]

        vdw_radii = torch.zeros(
            const.num_elements, dtype=torch.float32, device=atom_chain_id.device
        )
        vdw_radii[1:119] = torch.tensor(
            const.vdw_radii, dtype=torch.float32, device=atom_chain_id.device
        )
        atom_vdw_radii = (
            feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
        ).squeeze(-1)[0]

        pair_index = torch.triu_indices(
            atom_chain_id.shape[0],
            atom_chain_id.shape[0],
            1,
            device=atom_chain_id.device,
        )

        pair_pad_mask = atom_pad_mask[pair_index].all(dim=0)
        pair_ion_mask = single_ion_mask[pair_index[0]] * single_ion_mask[pair_index[1]]

        num_chains = atom_chain_id.max() + 1
        connected_chain_index = feats["connected_chain_index"][0]
        connected_chain_matrix = torch.eye(
            num_chains, device=atom_chain_id.device, dtype=torch.bool
        )
        connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = (
            True
        )
        connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = (
            True
        )
        connected_chain_mask = connected_chain_matrix[
            atom_chain_id[pair_index[0]], atom_chain_id[pair_index[1]]
        ]

        pair_index = pair_index[
            :, pair_pad_mask * pair_ion_mask * ~connected_chain_mask
        ]

        lower_bounds = atom_vdw_radii[pair_index].sum(dim=0) * (
            1.0 - parameters["buffer"]
        )
        upper_bounds = None
        k = torch.ones_like(lower_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class SymmetricChainCOMPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
            )
            .squeeze(-1)
            .long()
        )[0]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()
        chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
        single_ion_mask = chain_sizes > 1

        pair_index = feats["symmetric_chain_index"][0]
        pair_ion_mask = single_ion_mask[pair_index[0]] * single_ion_mask[pair_index[1]]
        pair_index = pair_index[:, pair_ion_mask]
        lower_bounds = torch.full(
            (pair_index.shape[1],),
            parameters["buffer"],
            dtype=torch.float32,
            device=pair_index.device,
        )
        upper_bounds = None
        k = torch.ones_like(lower_bounds)

        return (
            pair_index,
            (k, lower_bounds, upper_bounds),
            (atom_chain_id, atom_pad_mask),
            None,
            None,
        )


class StereoBondPotential(FlatBottomPotential, AbsDihedralPotential):
    def compute_args(self, feats, parameters):
        stereo_bond_index = feats["stereo_bond_index"][0]
        stereo_bond_orientations = feats["stereo_bond_orientations"][0].bool()

        lower_bounds = torch.zeros(
            stereo_bond_orientations.shape, device=stereo_bond_orientations.device
        )
        upper_bounds = torch.zeros(
            stereo_bond_orientations.shape, device=stereo_bond_orientations.device
        )
        lower_bounds[stereo_bond_orientations] = torch.pi - parameters["buffer"]
        upper_bounds[stereo_bond_orientations] = float("inf")
        lower_bounds[~stereo_bond_orientations] = float("-inf")
        upper_bounds[~stereo_bond_orientations] = parameters["buffer"]

        k = torch.ones_like(lower_bounds)

        return stereo_bond_index, (k, lower_bounds, upper_bounds), None, None, None


class ChiralAtomPotential(FlatBottomPotential, DihedralPotential):
    def compute_args(self, feats, parameters):
        chiral_atom_index = feats["chiral_atom_index"][0]
        chiral_atom_orientations = feats["chiral_atom_orientations"][0].bool()

        lower_bounds = torch.zeros(
            chiral_atom_orientations.shape, device=chiral_atom_orientations.device
        )
        upper_bounds = torch.zeros(
            chiral_atom_orientations.shape, device=chiral_atom_orientations.device
        )
        lower_bounds[chiral_atom_orientations] = parameters["buffer"]
        upper_bounds[chiral_atom_orientations] = float("inf")
        upper_bounds[~chiral_atom_orientations] = -1 * parameters["buffer"]
        lower_bounds[~chiral_atom_orientations] = float("-inf")

        k = torch.ones_like(lower_bounds)
        return chiral_atom_index, (k, lower_bounds, upper_bounds), None, None, None


class PlanarBondPotential(FlatBottomPotential, AbsDihedralPotential):
    def compute_args(self, feats, parameters):
        double_bond_index = feats["planar_bond_index"][0].T
        double_bond_improper_index = torch.tensor(
            [
                [1, 2, 3, 0],
                [4, 5, 0, 3],
            ],
            device=double_bond_index.device,
        ).T
        improper_index = (
            double_bond_index[:, double_bond_improper_index]
            .swapaxes(0, 1)
            .flatten(start_dim=1)
        )
        lower_bounds = None
        upper_bounds = torch.full(
            (improper_index.shape[1],),
            parameters["buffer"],
            device=improper_index.device,
        )
        k = torch.ones_like(upper_bounds)

        return improper_index, (k, lower_bounds, upper_bounds), None, None, None


class TemplateReferencePotential(FlatBottomPotential, ReferencePotential):
    def compute_args(self, feats, parameters):
        if "template_mask_cb" not in feats or "template_force" not in feats:
            return torch.empty([1, 0]), None, None, None, None

        template_mask = feats["template_mask_cb"][feats["template_force"]]
        if template_mask.shape[0] == 0:
            return torch.empty([1, 0]), None, None, None, None

        ref_coords = feats["template_cb"][feats["template_force"]].clone()
        ref_mask = feats["template_mask_cb"][feats["template_force"]].clone()

        ref_atom_index = (
            torch.bmm(
                feats["token_to_rep_atom"].float(),
                torch.arange(
                    feats["atom_pad_mask"].shape[1],
                    device=feats["atom_pad_mask"].device,
                    dtype=torch.float32,
                )[None, :, None],
            )
            .squeeze(-1)
            .long()
        )[0]
        ref_token_index = (
            torch.bmm(
                feats["atom_to_token"].float(),
                feats["token_index"].unsqueeze(-1).float(),
            )
            .squeeze(-1)
            .long()
        )[0]

        index = torch.arange(
            template_mask.shape[-1], dtype=torch.long, device=template_mask.device
        )[None]
        upper_bounds = torch.full(
            template_mask.shape, float("inf"), device=index.device, dtype=torch.float32
        )
        ref_idxs = torch.argwhere(template_mask).T
        upper_bounds[ref_idxs.unbind()] = feats["template_force_threshold"][
            feats["template_force"]
        ][ref_idxs[0]]

        lower_bounds = None
        k = torch.ones_like(upper_bounds)
        return (
            index,
            (k, lower_bounds, upper_bounds),
            None,
            (ref_coords, ref_mask, ref_atom_index, ref_token_index),
            None,
        )


class ContactPotentital(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        index = feats["contact_pair_index"][0]
        union_index = feats["contact_union_index"][0]
        negation_mask = feats["contact_negation_mask"][0]
        lower_bounds = None
        upper_bounds = feats["contact_thresholds"][0].clone()
        k = torch.ones_like(upper_bounds)
        return (
            index,
            (k, lower_bounds, upper_bounds),
            None,
            None,
            (negation_mask, union_index),
        )


def get_potentials(steering_args, boltz2=False):
    try:
        from boltz.model.potentials.amber import (
            AmberBondPotential,
            AmberAnglePotential,
            AmberDihedralPotential,
            NMRDistancePotential,
            AmberNonbondedPotential,
            NMRChainCOMPotential,
        )
        from boltz.model.potentials.group_distance import GroupCOMDistancePotential
    except ImportError:
        pass

    potentials = []

    if steering_args["fk_steering"] or steering_args["physical_guidance_update"]:
        # === ABLATION SUPPORT ===
        # Set ABLATION_CONFIG env var to control which potentials are active.
        # Format: "NMR+PotentialName1+PotentialName2" or "ALL" (default, all potentials)
        # Example: ABLATION_CONFIG="NMR+VDWOverlap" → only NMR + VDWOverlap active
        import os
        _ablation_cfg = os.environ.get("ABLATION_CONFIG", "ALL")
        _ablation_all = (_ablation_cfg == "ALL")
        if not _ablation_all:
            print(f"[ABLATION] Active potentials: {_ablation_cfg}")

        _abl_pots = []

        if _ablation_all or "SymmetricChainCOM" in _ablation_cfg:
            _abl_pots.append(
                SymmetricChainCOMPotential(
                    parameters={
                        "guidance_interval": 4,
                        "guidance_weight": 0.5
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 0.5,
                        "buffer": ExponentialInterpolation(
                            start=1.0, end=5.0, alpha=-2.0
                        ),
                    }
                )
            )
        if _ablation_all or "VDWOverlap" in _ablation_cfg:
            _abl_pots.append(
                VDWOverlapPotential(
                    parameters={
                        "guidance_interval": 5,
                        "guidance_weight": (
                            PiecewiseStepFunction(thresholds=[0.4], values=[0.125, 0.0])
                            if steering_args["physical_guidance_update"]
                            else 0.0
                        ),
                        "resampling_weight": PiecewiseStepFunction(
                            thresholds=[0.6], values=[0.01, 0.0]
                        ),
                        "buffer": 0.225,
                    }
                )
            )
        if _ablation_all or "Connections" in _ablation_cfg:
            _abl_pots.append(
                ConnectionsPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.15
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 2.0,
                    }
                )
            )
        if _ablation_all or "PoseBusters" in _ablation_cfg:
            _abl_pots.append(
                PoseBustersPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.01
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 0.1,
                        "bond_buffer": 0.125,
                        "angle_buffer": 0.125,
                        "clash_buffer": 0.10,
                    }
                )
            )
        if _ablation_all or "Chiral" in _ablation_cfg:
            _abl_pots.append(
                ChiralAtomPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.1
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.52360,
                    }
                )
            )
        if _ablation_all or "Stereo" in _ablation_cfg:
            _abl_pots.append(
                StereoBondPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.05
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.52360,
                    }
                )
            )
        if _ablation_all or "Planar" in _ablation_cfg:
            _abl_pots.append(
                PlanarBondPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.05
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.26180,
                    }
                )
            )
        # Amber potentials (only meaningful if YAML has amber section)
        if _ablation_all or "AmberBond" in _ablation_cfg:
            _abl_pots.append(
                AmberBondPotential(
                    parameters={
                        "base_force_constant": 1.0,
                        "guidance_interval": 1,
                        "guidance_weight": 1.0
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                    }
                )
            )
        if _ablation_all or "AmberAngle" in _ablation_cfg:
            _abl_pots.append(
                AmberAnglePotential(
                    parameters={
                        "base_force_constant": 1.0,
                        "guidance_interval": 1,
                        "guidance_weight": 1.0
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                    }
                )
            )
        if _ablation_all or "AmberDihedral" in _ablation_cfg:
            _abl_pots.append(
                AmberDihedralPotential(
                    parameters={
                        "base_force_constant": 1.0,
                        "guidance_interval": 1,
                        "guidance_weight": 1.0
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                    }
                )
            )
        if _ablation_all or "AmberNonbonded" in _ablation_cfg:
            _abl_pots.append(
                AmberNonbondedPotential(
                    enable_vdw=None,
                    enable_electrostatic=None,
                    activation_threshold=0.7,
                    parameters={
                        "guidance_interval": 5,
                        "guidance_weight": 0.1
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 0.1,
                    },
                )
            )

        # NMR is always active when fk_steering is on
        _abl_pots.append(
            NMRDistancePotential(
                parameters={
                    "base_force_constant": 1.0,
                    "guidance_interval": 1,
                    "guidance_weight": 1.0
                    if steering_args["physical_guidance_update"]
                    else 0.0,
                    "resampling_weight": 1.0,
                    "lower_buffer": 0.0,  # strict: no buffer
                    "upper_buffer": 0.0,  # strict: no buffer
                }
            )
        )
        # NMRChainCOMPotential MUTED — ligand shift 원인으로 확인됨
        # if _ablation_all or "NMRChainCOM" in _ablation_cfg:
        #     _abl_pots.append(
        #         NMRChainCOMPotential(
        #             parameters={
        #                 "base_force_constant": 5.0,
        #                 "guidance_interval": 3,
        #                 "guidance_weight": 1.0
        #                 if steering_args["physical_guidance_update"]
        #                 else 0.0,
        #                 "resampling_weight": 5.0,
        #                 "lower_buffer": 0.1,
        #                 "upper_buffer": 0.1,
        #                 "rotation_weight": 1.0,
        #                 "rotation_cap": 5.0,
        #                 "max_rotation_angle": 0.15,
        #                 "translation_weight": 0.3,
        #                 "com_repulsion_threshold": 15.0,
        #                 "k_repulsion": 5.0,
        #                 "orientation_guard_weight": 0.0,
        #             }
        #         )
        #     )
        if _ablation_all or "GroupCOMDistance" in _ablation_cfg:
            _abl_pots.append(
                GroupCOMDistancePotential(
                    parameters={
                        "base_force_constant": 1.0,
                        "guidance_interval": 1,
                        "guidance_weight": 1.0
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                    }
                )
            )

        potentials.extend(_abl_pots)
        # === END ABLATION SUPPORT ===

    if boltz2 and (
        steering_args["fk_steering"] or steering_args["contact_guidance_update"]
    ):
        potentials.extend(
            [
                ContactPotentital(
                    parameters={
                        "guidance_interval": 4,
                        "guidance_weight": (
                            PiecewiseStepFunction(
                                thresholds=[0.25, 0.75], values=[0.0, 0.5, 1.0]
                            )
                            if steering_args["contact_guidance_update"]
                            else 0.0
                        ),
                        "resampling_weight": 1.0,
                        "union_lambda": ExponentialInterpolation(
                            start=8.0, end=0.0, alpha=-2.0
                        ),
                    }
                ),
                TemplateReferencePotential(
                    parameters={
                        "guidance_interval": 1,   # original author: 1
                        "guidance_weight": 0.0
                        if steering_args.get("no_template_potential", False)
                        else (0.05 if (steering_args.get("fk_steering") or steering_args.get("physical_guidance_update")) else 0.0),
                        "resampling_weight": 1.0,
                    }
                ),
            ]
        )

    # FK-Steering: DFIRE potential (added for v2.2.1 integration)
    if steering_args.get("use_dfire", False):
        dfire_lib_path = steering_args.get("dfire_lib_path")
        dfire_variant = steering_args.get("dfire_variant", "gaussian")
        dfire_weight = steering_args.get("dfire_weight", 0.15)
        dfire_threshold = steering_args.get("dfire_threshold", 0.4)
        dfire_mode = steering_args.get("dfire_mode", "total")
        dfire_gbind_weight = steering_args.get("dfire_gbind_weight", 1.0)
        dfire_gbind_bias = steering_args.get("dfire_gbind_bias", 0.0)
        dfire_grad_max_norm = steering_args.get("dfire_grad_max_norm", 100.0)

        print(f"[FK-Steering] DFIRE potential ACTIVATED")
        print(f"  - Library: {dfire_lib_path}")
        print(f"  - Variant: {dfire_variant}")
        print(f"  - Weight: {dfire_weight}")
        print(f"  - Threshold: {dfire_threshold}")
        print(f"  - Mode: {dfire_mode}")
        if dfire_mode == "gbind":
            print(f"  - Gbind weight/bias: {dfire_gbind_weight}/{dfire_gbind_bias}")
        print(f"  - Grad max norm: {dfire_grad_max_norm}")

        try:
            from boltz.model.potentials.dfire import DFIREPotential
            potentials.append(
                DFIREPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": dfire_weight,
                        "resampling_weight": 0.5,
                        "activation_threshold": dfire_threshold,
                        "mode": dfire_mode,
                        "gbind_weight": dfire_gbind_weight,
                        "gbind_bias": dfire_gbind_bias,
                        "grad_max_norm": dfire_grad_max_norm,
                    },
                    lib_path=dfire_lib_path,
                    variant=dfire_variant,
                    debug_enabled=True,
                )
            )
            print(f"  - Status: ✓ Loaded successfully")
        except Exception as e:
            print(f"  - Status: ✗ Failed to load DFIRE: {e}")
    
    # Log summary of all potentials
    if potentials:
        print(f"[FK-Steering] Total potentials activated: {len(potentials)}")
        for p in potentials:
            gw = p.parameters.get("guidance_weight", "N/A") if p.parameters else "N/A"
            print(f"  - {p.__class__.__name__} (guidance_weight={gw})")
    else:
        print("[FK-Steering] No potentials activated")
    
    return potentials
