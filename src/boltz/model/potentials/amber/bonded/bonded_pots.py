"""
Amber force field bonded potentials.

This module provides Amber-specific implementations:
- AmberBondPotential: Harmonic bond constraints
- AmberAnglePotential: Harmonic angle constraints
- AmberDihedralPotential: Periodic dihedral constraints with Tuzun gradient method
"""

import torch

from boltz.model.potentials.potentials import DistancePotential
from boltz.model.potentials.amber.base import AmberPotential
from boltz.model.potentials.amber.energy_func import (
    HarmonicPotential,
    PeriodicPotential,
    AnglePotential,
    DihedralPotential,
)


class AmberBondPotential(AmberPotential, HarmonicPotential, DistancePotential):
    """
    Amber bond constraints using harmonic potential.

    This potential applies harmonic oscillator constraints from Amber force field bond parameters.
    It uses equilibrium distances and force constants directly from Amber topology files.

    Energy function: E = 0.5 * k * (r - r0)^2
        r: current distance
        r0: equilibrium distance from Amber
        k: force constant derived from Amber parameters
    """
    def __init__(self, parameters=None, per_pair_threshold=200.0, per_pair_max_cap=200.0, per_pair_alpha=12.0, debug_enabled=False):
        super().__init__(parameters)  # Upstream Potential only takes parameters
        self.debug_enabled = debug_enabled

        self._init_amber_params(
            threshold=per_pair_threshold,
            max_cap=per_pair_max_cap,
            alpha=per_pair_alpha,
            max_grad_norm=1000.0,
        )

    def compute_args(self, feats, parameters):
        """
        Compute arguments for Amber bond potential.

        Parameters
        ----------
        feats : dict
            Feature dictionary containing Amber bond constraints
        parameters : dict
            Potential parameters including force constant settings

        Returns
        -------
        tuple
            (pair_index, (k, equilibrium), None)
        """
        if "amber_bond_atom_index" not in feats:
            # Return empty tensors if no constraints are available (graceful skip)
            device = next(iter(feats.values())).device if feats else 'cpu'
            return torch.empty((2, 0), device=device), (torch.empty(0, device=device), torch.empty(0, device=device)), None, None, None

        # Bond force field parameters 
        weights = feats["amber_bond_weights"][0]  # bond force constant ()
        pair_index = feats["amber_bond_atom_index"][0]  # bond atom indice ()s
        equilibrium = feats["amber_bond_equilibrium"][0].clone()  # bond equilibrium distance ()

        # Log configuration info only on first call
        if not self._config_logged:
            num_constraints = pair_index.shape[1]
            self._log_config(f"Processing {num_constraints} Amber bond constraints")
            self._log_config(f"  Equilibrium distances: {equilibrium.min().item():.3f} - {equilibrium.max().item():.3f} Å")
            self._log_config(f"  Weights: {weights.min().item():.3f} - {weights.max().item():.3f}")
            self._log_config(f"  Base force constant: {parameters['base_force_constant']:.3f}")
            self._log_config('-' * 50)

        # Apply weights as force constants (Amber weights are already scaled)
        k = weights * parameters["base_force_constant"]  # [NOTE] bond force constant always 1.0

        # Log final configuration info only on first call
        if not self._config_logged:
            self._log_config(f"  Final force constants: {k.min().item():.3f} - {k.max().item():.3f}")
            self._mark_config_logged()

        return pair_index, (k, equilibrium), None, None, None


class AmberAnglePotential(AmberPotential, HarmonicPotential, AnglePotential):
    """
    Amber angle constraints using harmonic potential.

    This potential applies harmonic oscillator constraints from Amber force field angle parameters.
    It uses equilibrium angles and force constants directly from Amber topology files.

    Energy function: E = 0.5 * k * (θ - θ_0)^2
    where θ is current angle, θ_0 is equilibrium angle from Amber,
    k is force constant derived from Amber parameters.
    """

    def __init__(self, parameters=None, per_pair_threshold=100.0, per_pair_max_cap=80.0, per_pair_alpha=12.0, debug_enabled=False):
        """Initialize AmberAnglePotential with gradient capping capability."""
        super().__init__(parameters)  # Upstream Potential only takes parameters
        self.debug_enabled = debug_enabled
        self._init_amber_params(
            threshold=per_pair_threshold,
            max_cap=per_pair_max_cap,
            alpha=per_pair_alpha,
            max_grad_norm=50.0,
        )

    def compute_args(self, feats, parameters):
        """
        Compute arguments for Amber angle potential.

        Parameters
        ----------
        feats : dict
            Feature dictionary containing Amber angle constraints
        parameters : dict
            Potential parameters including force constant settings

        Returns
        -------
        tuple
            (triplet_index, (k, equilibrium), None)
        """
        # Check if Amber angle features exist
        if "amber_angle_atom_index" not in feats:
            # Return empty tensors if no constraints are available (graceful skip)
            device = next(iter(feats.values())).device if feats else 'cpu'
            return torch.empty((3, 0), device=device), (torch.empty(0, device=device), torch.empty(0, device=device)), None, None, None

        # Angle force field parameters 
        triplet_index = feats["amber_angle_atom_index"][0]  # (3, N) tensor
        equilibrium_angles = feats["amber_angle_equilibrium_angle"][0].clone()  # radians
        equilibrium_distances = feats["amber_angle_equilibrium_distance"][0].clone()  # Angstroms (for reference)
        weights = feats["amber_angle_weights"][0]  # force constants

        # Log configuration info only on first call
        if not self._config_logged:
            num_constraints = triplet_index.shape[1]
            self._log_config(f"Processing {num_constraints} Amber angle constraints")
            self._log_config(f"  Equilibrium angles: {equilibrium_angles.min().item()*180/3.14159:.1f} - {equilibrium_angles.max().item()*180/3.14159:.1f} rad")
            self._log_config(f"  Equilibrium distances (1-3): {equilibrium_distances.min().item():.3f} - {equilibrium_distances.max().item():.3f} Å")
            self._log_config(f"  Weights (force constants): {weights.min().item():.3f} - {weights.max().item():.3f} kcal/mol/rad²")
            self._log_config(f"  Base force constant: {parameters['base_force_constant']:.3f}")
            self._log_config('-' * 50)

        # Apply weights as force constants (Amber weights are already scaled)
        k = weights * parameters["base_force_constant"]

        # Log final configuration info only on first call
        if not self._config_logged:
            self._log_config(f"  Final force constants: {k.min().item():.3f} - {k.max().item():.3f}")
            self._mark_config_logged()

        return triplet_index, (k, equilibrium_angles), None, None, None


class AmberDihedralPotential(AmberPotential, PeriodicPotential, DihedralPotential):
    """
    Amber dihedral constraints using AMBER force field potential.

    This potential applies AMBER dihedral constraints from Amber force field dihedral parameters.
    It uses the AMBER dihedral energy function with periodicity and phase parameters.

    Energy function: E = V_n/2 * [1 + cos(n*φ - γ)]
    where φ is current dihedral angle, V_n is force constant from Amber,
    n is periodicity, γ is phase angle.
    """

    def __init__(self, parameters=None, per_pair_threshold=50.0, per_pair_max_cap=60.0, per_pair_alpha=12.0, debug_enabled=False):
        """Initialize AmberDihedralPotential with gradient capping capability."""
        super().__init__(parameters)  # Upstream Potential only takes parameters
        self.debug_enabled = debug_enabled
        self._init_amber_params(
            threshold=per_pair_threshold,
            max_cap=per_pair_max_cap,
            alpha=per_pair_alpha,
            max_grad_norm=50.0,
        )
        self.use_tuzun_gradient = True  # Use Tuzun method for improved efficiency and numerical stability

    def compute_variable(self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False):
        """
        Compute dihedral angle and optionally its gradient.
        Override parent class to provide correct gradient calculation.

        Can use either:
        - Standard MD formula (GROMACS/CHARMM compatible) - default
        - Tuzun et al. formula for improved efficiency - when use_tuzun_gradient=True
        """
        # Use Tuzun method if flag is set
        if self.use_tuzun_gradient:
            return self.compute_variable_tuzun(coords, index, compute_gradient)
        # Extract atom positions using indices
        r_i = coords.index_select(-2, index[0])
        r_j = coords.index_select(-2, index[1])
        r_k = coords.index_select(-2, index[2])
        r_l = coords.index_select(-2, index[3])

        # Bond vectors
        r_ij = r_i - r_j
        r_kj = r_k - r_j
        r_kl = r_k - r_l

        # Cross products (plane normals)
        m = torch.cross(r_ij, r_kj, dim=-1)  # Normal to plane i-j-k
        n = torch.cross(r_kj, r_kl, dim=-1)  # Normal to plane j-k-l

        # Compute dihedral angle
        y = (m * n).sum(dim=-1)
        x = (m * r_kl).sum(dim=-1) * torch.norm(r_kj, dim=-1)
        phi = torch.atan2(x, y)

        if not compute_gradient:
            return phi

        # Compute gradients using the standard MD formula with regularization
        r_kj_norm = torch.norm(r_kj, dim=-1, keepdim=True)

        # Regularization for numerical stability at singularities
        epsilon = 1e-6
        sin_theta_min_sq = 1e-8  # (1e-4)^2

        # Compute m and n squared norms
        m_norm_sq = (m * m).sum(dim=-1, keepdim=True)
        n_norm_sq = (n * n).sum(dim=-1, keepdim=True)

        # Check for near-linear bend angles and apply regularization
        # sin²θ₁₂₃ ≈ |m|² / (|r_ij|² * |r_kj|²)
        r_ij_norm_sq = (r_ij * r_ij).sum(dim=-1, keepdim=True)
        r_kj_norm_sq = (r_kj * r_kj).sum(dim=-1, keepdim=True)
        sin_theta_123_sq = m_norm_sq / (r_ij_norm_sq * r_kj_norm_sq + epsilon)

        # sin²θ₂₃₄ ≈ |n|² / (|r_kj|² * |r_kl|²)
        r_kl_norm_sq = (r_kl * r_kl).sum(dim=-1, keepdim=True)
        sin_theta_234_sq = n_norm_sq / (r_kj_norm_sq * r_kl_norm_sq + epsilon)

        # Apply minimum threshold to prevent singularities
        m_norm_sq_reg = torch.maximum(m_norm_sq, sin_theta_min_sq * r_ij_norm_sq * r_kj_norm_sq)
        n_norm_sq_reg = torch.maximum(n_norm_sq, sin_theta_min_sq * r_kj_norm_sq * r_kl_norm_sq)

        # Basic gradients (force on end atoms) with regularized denominators
        grad_i = (r_kj_norm / m_norm_sq_reg) * m
        grad_l = -(r_kj_norm / n_norm_sq_reg) * n

        # Middle atom gradients (using projection) with regularized r_kj_norm_sq
        # r_kj_norm_sq already computed above, add epsilon for regularization
        r_kj_norm_sq_reg = r_kj_norm_sq + epsilon
        r_ij_dot_r_kj = (r_ij * r_kj).sum(dim=-1, keepdim=True)
        r_kl_dot_r_kj = (r_kl * r_kj).sum(dim=-1, keepdim=True)

        grad_j = ((r_ij_dot_r_kj / r_kj_norm_sq_reg - 1.0) * grad_i -
                  (r_kl_dot_r_kj / r_kj_norm_sq_reg) * grad_l)
        grad_k = (-(r_ij_dot_r_kj / r_kj_norm_sq_reg) * grad_i +
                  (r_kl_dot_r_kj / r_kj_norm_sq_reg - 1.0) * grad_l)

        # Stack gradients
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=-3)

        return phi, grad

    def compute_variable_tuzun(self, coords, index, compute_gradient=False):
        """
        Compute dihedral angle and optionally its gradient using Tuzun et al. formulas.

        This implementation is based on the paper:
        "Computation of Internal Coordinates, Derivatives, and Gradient Expressions:
        Torsion and Improper Torsion" by Tuzun, Noid, and Sumpter (2000).

        The Tuzun method provides more efficient gradient calculations, especially
        for middle atoms, and has better numerical properties.
        """
        # Extract atom positions - matching the standard method's convention
        r_i = coords.index_select(-2, index[0])  # atom 1
        r_j = coords.index_select(-2, index[1])  # atom 2
        r_k = coords.index_select(-2, index[2])  # atom 3
        r_l = coords.index_select(-2, index[3])  # atom 4

        # Bond vectors - use same convention as standard method
        r_ij = r_i - r_j  # From j to i
        r_kj = r_k - r_j  # From j to k
        r_kl = r_k - r_l  # From l to k

        # Cross products (plane normals) - same as standard method
        m = torch.cross(r_ij, r_kj, dim=-1)  # Normal to plane i-j-k
        n = torch.cross(r_kj, r_kl, dim=-1)  # Normal to plane j-k-l

        # Compute dihedral angle - same as standard method
        y = (m * n).sum(dim=-1)
        x = (m * r_kl).sum(dim=-1) * torch.norm(r_kj, dim=-1)
        phi = torch.atan2(x, y)

        if not compute_gradient:
            return phi

        # Now apply Tuzun formulas for gradient calculation with regularization
        # Note: Tuzun uses different vector notation, so we need to adapt

        # Regularization parameters
        epsilon = 1e-6
        sin_theta_min_sq = 1e-8  # (1e-4)^2

        # Compute required quantities
        r_kj_norm = torch.norm(r_kj, dim=-1, keepdim=True)

        # Compute m and n squared norms
        m_norm_sq = (m * m).sum(dim=-1, keepdim=True)
        n_norm_sq = (n * n).sum(dim=-1, keepdim=True)

        # Apply regularization similar to standard method
        r_ij_norm_sq = (r_ij * r_ij).sum(dim=-1, keepdim=True)
        r_kj_norm_sq = (r_kj * r_kj).sum(dim=-1, keepdim=True)
        r_kl_norm_sq = (r_kl * r_kl).sum(dim=-1, keepdim=True)

        # Apply minimum threshold to prevent singularities
        m_norm_sq_reg = torch.maximum(m_norm_sq, sin_theta_min_sq * r_ij_norm_sq * r_kj_norm_sq)
        n_norm_sq_reg = torch.maximum(n_norm_sq, sin_theta_min_sq * r_kj_norm_sq * r_kl_norm_sq)

        # Tuzun gradient formulas adapted to our vector convention
        # These match the gradients of τ (the dihedral angle)

        # Basic gradients (Tuzun Eqs. 9a, 9b adapted) with regularized denominators
        grad_i = (r_kj_norm / m_norm_sq_reg) * m
        grad_l = -(r_kj_norm / n_norm_sq_reg) * n

        # Middle atom gradients using Tuzun's approach (Eq. 9c)
        # r_kj_norm_sq already computed above, use regularized version
        r_kj_norm_sq_reg = r_kj_norm_sq + epsilon

        # Compute coefficients
        r_ij_dot_r_kj = (r_ij * r_kj).sum(dim=-1, keepdim=True)
        r_kl_dot_r_kj = (r_kl * r_kj).sum(dim=-1, keepdim=True)

        # Tuzun's c and b coefficients adapted with regularized denominator
        factor_j = (r_ij_dot_r_kj / r_kj_norm_sq_reg - 1.0)
        factor_l = -(r_kl_dot_r_kj / r_kj_norm_sq_reg)

        grad_j = factor_j * grad_i + factor_l * grad_l

        # Gradient for atom k using translational invariance
        grad_k = -grad_i - grad_j - grad_l

        # Stack gradients
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=-3)

        return phi, grad

    def compute_args(self, feats, parameters):
        """
        Compute arguments for Amber dihedral potential.

        Parameters
        ----------
        feats : dict
            Feature dictionary containing Amber dihedral constraints
        parameters : dict
            Potential parameters including force constant settings

        Returns
        -------
        tuple
            (quad_index, (force_constants, periodicities, phases), None)
        """
        # Check if Amber dihedral features exist
        if "amber_dihedral_atom_index" not in feats:
            # Return empty tensors if no constraints are available (graceful skip)
            device = next(iter(feats.values())).device if feats else 'cpu'
            return torch.empty((4, 0), device=device), (torch.empty(0, device=device), torch.empty(0, device=device), torch.empty(0, device=device)), None, None, None

        # Get dihedral constraints from features
        quad_index = feats["amber_dihedral_atom_index"][0] # atom i, j, k, l
        phases = feats["amber_dihedral_phase"][0].clone() # γ (phase equilibrium angle) in radians
        periodicities = feats["amber_dihedral_periodicity"][0].clone() # n (multiplicity)
        force_constants_raw = feats["amber_dihedral_force_constant"][0] # V_n (force constant)
        weights = feats["amber_dihedral_weight"][0] # weight

        # Log configuration info only on first call
        if not self._config_logged:
            num_constraints = quad_index.shape[1]
            self._log_config(f"Amber Dihedral potential initialized")
            self._log_config(f"  Dihedral constraints: {num_constraints}")
            self._log_config(f"  Force constants: {force_constants_raw.min().item():.3f} - {force_constants_raw.max().item():.3f}")
            self._log_config(f"  Periodicities: {periodicities.min().item():.0f} - {periodicities.max().item():.0f}")
            self._log_config(f"  Phases: {phases.min().item():.3f} - {phases.max().item():.3f} rad")
            self._log_config(f"  Weights: {weights.min().item():.3f} - {weights.max().item():.3f}")
            self._log_config(f"  Base force constant: {parameters['base_force_constant']:.3f}")

        # Apply weights and base force constant to AMBER force constants
        # Note: AMBER V_n values are used directly as per user specification
        force_constants = force_constants_raw * weights * parameters["base_force_constant"]

        # Log final configuration info only on first call
        if not self._config_logged:
            self._log_config(f"  Final force constants: {force_constants.min().item():.3f} - {force_constants.max().item():.3f}")
            self._mark_config_logged()

        return quad_index, (force_constants, periodicities, phases), None, None, None
