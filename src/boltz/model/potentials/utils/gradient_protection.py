"""Gradient protection utilities for force field potentials.

This module provides stateless gradient protection methods that preserve
Newton's 3rd Law while ensuring numerical stability. Designed for use
across all force field potential types (bonded, nonbonded, NMR, etc.).

Design Principles:
    - Stateless: All methods are static for maximum reusability
    - Newton's 3rd Law: Same scale factor applied to paired atoms
    - Hierarchical: Multiple protection levels from pair to global
    - Force Field Agnostic: Works with Amber, CHARMM, or custom potentials

Protection Hierarchy:
    Level 1: NaN/Inf replacement (mathematical safety)
    Level 2: Simple pair clamping (nonbonded interactions)
    Level 3: Log compression per pair (bonded constraints)
    Level 4: Global norm capping (final safety net)

Usage:
    from boltz.model.potentials.utils.gradient_protection import GradientProtection

    # Nonbonded (VDW, Electrostatic)
    grad_i, grad_j = GradientProtection.clamp_per_pair(grad_i, grad_j, max_grad=50.0)

    # Bonded (Bond, Angle, Dihedral, NMR)
    grad_capped = GradientProtection.log_compress_per_pair(
        grad_per_pair, threshold=12.0, alpha=12.0, max_cap=50.0, dEnergy=dE
    )

    # Final safety
    grad = GradientProtection.clamp_global_norm(grad, max_norm=100.0)
"""

from typing import Optional, Tuple

import torch
from torch import Tensor


class GradientProtection:
    """Force field gradient protection utilities.

    Newton's 3rd Law preserving methods for numerical stability.
    Stateless design for maximum reusability across all potential types.

    All methods are static - no instance state required.
    """

    # =========================================================================
    # Level 1: NaN/Inf Protection (Mathematical Safety)
    # =========================================================================

    @staticmethod
    def replace_nan_inf(
        grad: Tensor,
        nan_value: float = 0.0,
        posinf_value: float = 0.0,
        neginf_value: float = 0.0,
    ) -> Tensor:
        """Replace NaN and Inf values with specified values.

        This is a simple wrapper around torch.nan_to_num for consistency.
        Newton's 3rd Law: Preserved (global operation, no per-atom scaling).

        Args:
            grad: Gradient tensor of any shape
            nan_value: Replacement for NaN values
            posinf_value: Replacement for positive infinity
            neginf_value: Replacement for negative infinity

        Returns:
            Tensor with NaN/Inf replaced
        """
        if grad is None:
            return grad
        return torch.nan_to_num(
            grad, nan=nan_value, posinf=posinf_value, neginf=neginf_value
        )

    @staticmethod
    def recover_nan_inf(
        grad: Tensor,
        fallback: Optional[Tensor] = None,
    ) -> Tuple[Tensor, bool]:
        """Recover from NaN/Inf by using fallback tensor or zeros.

        Newton's 3rd Law: Preserved (uses previous valid gradient or zeros).

        Args:
            grad: Gradient tensor to check
            fallback: Previous valid gradient to use as fallback (optional)

        Returns:
            Tuple of (recovered gradient, was_recovered flag)
        """
        if grad is None:
            return grad, False

        has_nan = torch.isnan(grad).any()
        has_inf = torch.isinf(grad).any()

        if has_nan or has_inf:
            if fallback is not None:
                return fallback.clone(), True
            else:
                return torch.zeros_like(grad), True

        return grad, False

    # =========================================================================
    # Level 2: Simple Pair Clamping (Nonbonded Interactions)
    # =========================================================================

    @staticmethod
    def clamp_per_pair(
        grad_i: Tensor,
        grad_j: Tensor,
        max_grad: float = 50.0,
        replace_nan: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """[LEGACY] Component-wise clamping for pair gradients.

        .. deprecated::
            Use log_compress_per_pair() instead for direction-preserving capping.
            This method changes gradient direction due to per-component clamping.

        Note:
            For 2-body pairs, Newton's 3rd Law is still preserved (grad_i = -grad_j),
            but individual gradient directions are modified. For most cases,
            log_compress_per_pair() is preferred as it preserves direction.

        Args:
            grad_i: Gradient for atom i, shape (..., 3)
            grad_j: Gradient for atom j, shape (..., 3)
            max_grad: Maximum allowed gradient component value
            replace_nan: Whether to replace NaN/Inf with zeros

        Returns:
            Tuple of (clamped_grad_i, clamped_grad_j)
        """
        # Symmetric clamping
        grad_i = torch.clamp(grad_i, min=-max_grad, max=max_grad)
        grad_j = torch.clamp(grad_j, min=-max_grad, max=max_grad)

        # Optional NaN/Inf replacement
        if replace_nan:
            grad_i = torch.nan_to_num(grad_i, nan=0.0, posinf=0.0, neginf=0.0)
            grad_j = torch.nan_to_num(grad_j, nan=0.0, posinf=0.0, neginf=0.0)

        return grad_i, grad_j

    # =========================================================================
    # Level 3: Log Compression Per Pair (Bonded Constraints)
    # =========================================================================

    @staticmethod
    def log_compress_per_pair(
        grad_per_pair: Tensor,
        threshold: float = 12.0,
        alpha: float = 12.0,
        max_cap: float = 50.0,
        dEnergy: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply per-pair gradient capping with Piecewise Log Compression.

        This method applies the SAME scale factor to all atoms within each
        interaction group (bond/angle/dihedral), preserving Newton's 3rd Law.

        Key Properties:
            - Newton's 3rd Law: Preserved (same scale for all atoms in pair)
            - Ratio within pair: Preserved (same scale factor)
            - Ratio across pairs: Approximately preserved via log compression

        Formula:
            For each pair p:
                If dEnergy provided (distance potentials):
                    effective_norm = |dEnergy| × ||grad_value||
                Else:
                    effective_norm = ||grad_value||

                max_norm_p = max(effective_norm for atoms in pair p)

                         ⎧ 1                                    if max_norm ≤ θ
                scale_p = ⎨
                         ⎩ (θ + α × log(max_norm/θ)) / max_norm if max_norm > θ

                grad'_i = scale_p × grad_i  (same scale for all atoms)

        Why dEnergy matters:
            - DistancePotential returns unit vectors (||grad|| = 1)
            - Without dEnergy: capping never triggers
            - With dEnergy: proper capping based on actual force magnitude

        Args:
            grad_per_pair: Gradient tensor, shape (n_atoms_per_pair, n_pairs, 3)
                          - Bond/NMR: (2, n_bonds, 3)
                          - Angle: (3, n_angles, 3)
                          - Dihedral: (4, n_dihedrals, 3)
            threshold: Soft threshold below which gradients unchanged
            alpha: Compression strength (larger = more ratio preservation)
            max_cap: Hard maximum for numerical safety
            dEnergy: Energy derivative per pair, shape (n_pairs,)
                    Required for distance potentials where ||grad|| = 1

        Returns:
            Capped gradient tensor, same shape as input
        """
        if grad_per_pair is None or grad_per_pair.numel() == 0:
            return grad_per_pair

        # 1. Compute per-atom gradient norm: (n_atoms_per_pair, n_pairs)
        grad_norms = torch.norm(grad_per_pair, dim=-1)

        # 2. Compute norm for thresholding
        if dEnergy is not None:
            # Use EFFECTIVE norm: |dEnergy| × ||grad_value||
            # Enables proper capping for distance potentials
            dEnergy_abs = dEnergy.abs().unsqueeze(0)  # (1, n_pairs)
            effective_norms = dEnergy_abs * grad_norms  # (n_atoms_per_pair, n_pairs)
            max_norm_per_pair = effective_norms.max(dim=0).values  # (n_pairs,)
        else:
            # Backward compatible: use ||grad_value|| only
            max_norm_per_pair = grad_norms.max(dim=0).values  # (n_pairs,)

        # 3. Compute scale factor per pair
        below_threshold = max_norm_per_pair <= threshold

        # Log compression: capped_max = θ + α × log(max_norm/θ)
        log_term = alpha * torch.log(max_norm_per_pair / threshold + 1e-8)
        capped_max = threshold + log_term
        capped_max = torch.clamp(capped_max, max=max_cap)

        # Scale = capped_max / max_norm (above threshold)
        # Scale = 1.0 (below threshold)
        scale_per_pair = torch.where(
            below_threshold,
            torch.ones_like(max_norm_per_pair),
            capped_max / (max_norm_per_pair + 1e-8),
        )

        # 4. Apply same scale to all atoms in each pair
        # scale: (n_pairs,) -> (1, n_pairs, 1) for broadcasting
        scale_expanded = scale_per_pair.unsqueeze(0).unsqueeze(-1)
        grad_capped = grad_per_pair * scale_expanded

        return grad_capped

    @staticmethod
    def log_compress_per_pair_with_reshape(
        grad_value: Tensor,
        threshold: float = 12.0,
        alpha: float = 12.0,
        max_cap: float = 50.0,
        dEnergy: Optional[Tensor] = None,
    ) -> Tensor:
        """Log compression with automatic batch dimension handling.

        Handles the common case where gradient has batch dimension:
        (batch, n_atoms_per_pair, n_pairs, 3)

        Args:
            grad_value: Gradient tensor, shape (batch, n_atoms_per_pair, n_pairs, 3)
                       or (n_atoms_per_pair, n_pairs, 3)
            threshold: Soft threshold
            alpha: Compression strength
            max_cap: Hard maximum
            dEnergy: Energy derivative, shape (batch, n_pairs) or (n_pairs,)

        Returns:
            Capped gradient tensor, same shape as input
        """
        if grad_value is None or grad_value.numel() == 0:
            return grad_value

        original_shape = grad_value.shape
        has_batch = len(original_shape) == 4

        if has_batch:
            batch_size = original_shape[0]
            n_atoms_per_pair = original_shape[1]
            n_pairs = original_shape[2]

            # Reshape: (batch, N, n_pairs, 3) -> (N, batch * n_pairs, 3)
            grad_reshaped = grad_value.permute(1, 0, 2, 3).reshape(
                n_atoms_per_pair, batch_size * n_pairs, 3
            )

            # Reshape dEnergy: (batch, n_pairs) -> (batch * n_pairs,)
            dEnergy_reshaped = dEnergy.reshape(-1) if dEnergy is not None else None

            # Apply capping
            grad_capped = GradientProtection.log_compress_per_pair(
                grad_reshaped,
                threshold=threshold,
                alpha=alpha,
                max_cap=max_cap,
                dEnergy=dEnergy_reshaped,
            )

            # Restore shape: (N, batch * n_pairs, 3) -> (batch, N, n_pairs, 3)
            grad_capped = grad_capped.reshape(
                n_atoms_per_pair, batch_size, n_pairs, 3
            ).permute(1, 0, 2, 3)

            return grad_capped
        else:
            # No batch dimension, apply directly
            return GradientProtection.log_compress_per_pair(
                grad_value,
                threshold=threshold,
                alpha=alpha,
                max_cap=max_cap,
                dEnergy=dEnergy,
            )

    # =========================================================================
    # Level 4: Global Norm Capping (Final Safety Net)
    # =========================================================================

    @staticmethod
    def clamp_global_norm(
        grad: Tensor,
        max_norm: float,
    ) -> Tensor:
        """Apply global norm capping to entire gradient tensor.

        Newton's 3rd Law: Preserved (same scale factor for all atoms).

        If the total gradient norm exceeds max_norm, scales down the
        entire gradient uniformly to satisfy the constraint.

        Args:
            grad: Gradient tensor of any shape
            max_norm: Maximum allowed total norm

        Returns:
            Scaled gradient tensor
        """
        if grad is None:
            return grad

        grad_norm = torch.norm(grad)

        if grad_norm > max_norm:
            grad = grad * (max_norm / grad_norm)

        return grad

    # =========================================================================
    # Convenience Methods: Combined Protection
    # =========================================================================

    @staticmethod
    def protect_nonbonded_pair(
        grad_i: Tensor,
        grad_j: Tensor,
        max_pair_grad: float = 50.0,
    ) -> Tuple[Tensor, Tensor]:
        """Full protection for nonbonded pair gradients.

        Combines:
        1. Simple pair clamping
        2. NaN/Inf replacement

        Args:
            grad_i: Gradient for atom i
            grad_j: Gradient for atom j
            max_pair_grad: Maximum gradient component

        Returns:
            Tuple of protected (grad_i, grad_j)
        """
        return GradientProtection.clamp_per_pair(
            grad_i, grad_j, max_grad=max_pair_grad, replace_nan=True
        )

    @staticmethod
    def protect_bonded_constraint(
        grad_per_pair: Tensor,
        threshold: float = 12.0,
        alpha: float = 12.0,
        max_cap: float = 50.0,
        dEnergy: Optional[Tensor] = None,
    ) -> Tensor:
        """Full protection for bonded constraint gradients.

        Applies log compression per pair for:
        - Bond constraints (2 atoms)
        - Angle constraints (3 atoms)
        - Dihedral constraints (4 atoms)
        - NMR distance constraints (2 atoms)

        Args:
            grad_per_pair: Gradient tensor (n_atoms_per_pair, n_pairs, 3)
            threshold: Soft threshold
            alpha: Log compression strength
            max_cap: Hard maximum
            dEnergy: Energy derivative (required for distance potentials)

        Returns:
            Protected gradient tensor
        """
        return GradientProtection.log_compress_per_pair(
            grad_per_pair,
            threshold=threshold,
            alpha=alpha,
            max_cap=max_cap,
            dEnergy=dEnergy,
        )

    @staticmethod
    def protect_final(
        grad: Tensor,
        max_norm: Optional[float] = None,
        replace_nan: bool = True,
    ) -> Tensor:
        """Final safety protection for aggregated gradients.

        Applies:
        1. NaN/Inf replacement (if enabled)
        2. Global norm capping (if max_norm specified)

        Args:
            grad: Aggregated gradient tensor
            max_norm: Maximum total norm (None to skip)
            replace_nan: Whether to replace NaN/Inf

        Returns:
            Protected gradient tensor
        """
        if grad is None:
            return grad

        if replace_nan:
            grad = GradientProtection.replace_nan_inf(grad)

        if max_norm is not None:
            grad = GradientProtection.clamp_global_norm(grad, max_norm)

        return grad
