"""
Base potential classes for bonded interactions.

This module provides energy function and variable computation base classes:

Energy Functions (compute_function):
- HarmonicPotential: E = 0.5 * k * (x - x0)^2
- PeriodicPotential: E = (Vn/2) * [1 + cos(n*φ - γ)]
- FlatBottomHarmonicPotential: E = 0.5 * k * max(0, |x - bounds|)^2

Variable Computations (compute_variable):
- DistancePotential: Computes distances between two atoms
- AnglePotential: Computes angles between three atoms
- DihedralPotential: Computes dihedral angles between four atoms
- AbsDihedralPotential: Computes absolute dihedral angles

Note: Linear FlatBottomPotential is in potentials.py (E = k * |deviation|)
"""

import torch

from boltz.model.potentials.potentials import Potential


class HarmonicPotential(Potential):
    """
    HarmonicPotential applies quadratic penalty proportional to deviation from equilibrium position.
    This class implements the harmonic oscillator energy function:
    E = 0.5 * k * (value - equilibrium)^2
    """

    def compute_function(
        self, value, k, equilibrium, negation_mask=None, compute_derivative=False
    ):
        """
        Compute harmonic potential energy and optionally its derivative.

        Parameters
        ----------
        value : torch.Tensor
            Current values of the collective variable (e.g., distances)
        k : torch.Tensor
            Force constants for each constraint
        equilibrium : torch.Tensor
            Equilibrium values for each constraint
        compute_derivative : bool, default=False
            Whether to compute derivative of energy w.r.t. value

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Energy values, and optionally derivatives
        """
        # calculate r - r0
        deviation = value - equilibrium

        # Harmonic energy: E = 0.5 * k * (r - r0)^2
        energy = 0.5 * k * deviation**2

        if not compute_derivative:
            return energy

        # Derivative (gradient): dE/dr = k * (r - r0)
        dEnergy = k * deviation

        return energy, dEnergy


class PeriodicPotential(Potential):
    """
    PeriodicPotential implements the AMBER periodic/cosine energy function.

    This class implements the periodic potential energy function commonly used
    for dihedral angle constraints in molecular mechanics:
    E = (V_n/2) * [1 + cos(n*φ - γ)]

    Used for dihedral angle constraints where periodic behavior is required.
    """

    def compute_function(
        self, value, force_constant, periodicity, phase, *, negation_mask=None, compute_derivative=False
    ):
        """
        Compute periodic potential energy and optionally its derivative.

        Parameters
        ----------
        value : torch.Tensor
            Current values of the periodic variable (e.g., dihedral angles in radians)
        force_constant : torch.Tensor
            Force constants (PK = V_n/2) from cpptraj for each constraint
        periodicity : torch.Tensor
            Periodicity (n) for each constraint
        phase : torch.Tensor
            Phase angles (γ) in radians for each constraint
        compute_derivative : bool, default=False
            Whether to compute derivative of energy w.r.t. value

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Energy values, and optionally derivatives
        """
        # E = PK * [1 + cos(n*φ - γ)]
        # Note: force_constant is PK from cpptraj, which is already V_n/2
        # (AMBER manual: "The barrier height divided by a factor of two is input as PK")
        # So we use PK directly without additional halving.
        n_value_minus_phase = periodicity * value - phase
        cos_term = torch.cos(n_value_minus_phase)

        energy = force_constant * (1.0 + cos_term)

        if not compute_derivative:
            return energy

        # dE/dφ = -PK * n * sin(n*φ - γ)
        sin_term = torch.sin(n_value_minus_phase)
        dEnergy = -force_constant * periodicity * sin_term

        return energy, dEnergy


class AnglePotential(Potential):
    """
    Angle potential for computing angles between three atoms.

    This potential computes the angle formed by three atoms (atom1-atom2-atom3)
    where atom2 is the center atom. The angle is computed using vector dot product.

    Energy function: E = 0.5 * k * (θ - θ0)^2
    where θ is current angle, θ0 is equilibrium angle, k is force constant.
    """

    def compute_variable(self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False):
        """
        Compute angle between three atoms and optionally its gradient using atan2 for stability.
        This implementation uses a fully analytic gradient for atan2.
        """
        coords_1 = coords.index_select(-2, index[0])
        coords_2 = coords.index_select(-2, index[1])
        coords_3 = coords.index_select(-2, index[2])

        vec_21 = coords_1 - coords_2
        vec_23 = coords_3 - coords_2

        norm_21_sq = (vec_21**2).sum(dim=-1, keepdim=True)
        norm_23_sq = (vec_23**2).sum(dim=-1, keepdim=True)
        norm_21 = torch.sqrt(norm_21_sq)
        norm_23 = torch.sqrt(norm_23_sq)

        dot_product = (vec_21 * vec_23).sum(dim=-1)
        cross_product = torch.cross(vec_21, vec_23, dim=-1)
        cross_product_norm = torch.linalg.norm(cross_product, dim=-1)

        angle = torch.atan2(cross_product_norm, dot_product)

        if not compute_gradient:
            return angle

        # --- Analytic Gradient Calculation for atan2 ---
        # Based on https://github.com/open-forcefield-group/smirnoff99Frosst/blob/master/notebooks/angles.ipynb
        # and https://salilab.org/modeller/9v6/manual/node436.html

        # Derivatives of the angle with respect to the atomic coordinates
        # Add a small epsilon to prevent division by zero
        denom1 = norm_21_sq * torch.clamp(cross_product_norm.unsqueeze(-1), min=1e-8)
        denom3 = norm_23_sq * torch.clamp(cross_product_norm.unsqueeze(-1), min=1e-8)

        grad_1_term = torch.cross(vec_21, cross_product, dim=-1) / denom1
        grad_3_term = torch.cross(cross_product, vec_23, dim=-1) / denom3

        grad_1 = grad_1_term
        grad_3 = grad_3_term
        grad_2 = -grad_1_term - grad_3_term

        grad = torch.stack((grad_1, grad_2, grad_3), dim=-3)

        return angle, grad


class DihedralPotential(Potential):
    """
    Dihedral potential for computing dihedral angles between four atoms.

    This potential computes the dihedral angle (torsion angle) formed by four atoms
    using the atan2 function for numerical stability.
    """

    def compute_variable(self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False):
        """
        Compute dihedral angle and optionally its gradient using atan2 for stability.
        This implementation uses a fully analytic gradient for atan2.
        """
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_kj = coords.index_select(-2, index[2]) - coords.index_select(-2, index[1])
        r_kl = coords.index_select(-2, index[3]) - coords.index_select(-2, index[2])

        # Normals to the planes defined by atoms (i,j,k) and (j,k,l)
        n_ijk = torch.cross(r_ij, r_kj, dim=-1)
        n_jkl = torch.cross(r_kj, r_kl, dim=-1)

        # The vector r_kj is common to both planes and perpendicular to the normals
        r_kj_norm = torch.linalg.norm(r_kj, dim=-1)

        # The cosine of the angle is the dot product of the normals
        y = (n_ijk * n_jkl).sum(dim=-1)

        # The sine of the angle can be found from the mixed product
        x = (n_ijk * r_kl).sum(dim=-1)

        # Dihedral angle from atan2
        phi = torch.atan2(x, y)

        if not compute_gradient:
            return phi

        # --- Analytic Gradient Calculation for atan2 ---
        # Final corrected version based on standard molecular dynamics formulations.
        r_kj_norm_sq = (r_kj**2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        n_ijk_norm_sq = (n_ijk**2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        n_jkl_norm_sq = (n_jkl**2).sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Gradient for atom i
        grad_i = (torch.linalg.norm(r_kj, dim=-1, keepdim=True) / n_ijk_norm_sq) * n_ijk

        # Gradient for atom l
        grad_l = (-torch.linalg.norm(r_kj, dim=-1, keepdim=True) / n_jkl_norm_sq) * n_jkl

        # Dot products needed for j and k
        dot_ij_kj = (r_ij * r_kj).sum(dim=-1, keepdim=True)
        dot_kl_kj = (r_kl * r_kj).sum(dim=-1, keepdim=True)

        # Gradient for atom j
        grad_j = ((dot_ij_kj / r_kj_norm_sq) - 1) * grad_i + (dot_kl_kj / r_kj_norm_sq) * grad_l

        # Gradient for atom k
        grad_k = ((-dot_ij_kj / r_kj_norm_sq)) * grad_i - ((dot_kl_kj / r_kj_norm_sq) - 1) * grad_l

        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=-3)

        return phi, grad


class FlatBottomHarmonicPotential(Potential):
    """
    Flat-bottom harmonic potential (half-harmonic restraint).

    This potential applies zero energy within a specified range [lower, upper],
    and a harmonic (quadratic) penalty outside the range:

    Energy function:
        if lower ≤ value ≤ upper:
            E = 0
        elif value < lower:
            E = 0.5 * k * (value - lower)²
        elif value > upper:
            E = 0.5 * k * (value - upper)²

    Commonly used for NMR distance restraints where a target range is specified
    rather than a single equilibrium value.

    Note: This differs from FlatBottomPotential (potentials.py) which applies
    a LINEAR penalty outside the bounds.
    """

    def compute_function(
        self, value, k, lower_bound, upper_bound, negation_mask=None, compute_derivative=False
    ):
        """
        Compute flat-bottom harmonic energy and optionally its derivative.

        Parameters
        ----------
        value : torch.Tensor
            Current values of the collective variable (e.g., distances)
        k : torch.Tensor
            Force constants for each constraint
        lower_bound : torch.Tensor
            Lower bound of the flat region (can be -inf for upper-only restraint)
        upper_bound : torch.Tensor
            Upper bound of the flat region (can be +inf for lower-only restraint)
        negation_mask : torch.Tensor, optional
            Mask for negation operator (not used, for API compatibility)
        compute_derivative : bool, default=False
            Whether to compute derivative of energy w.r.t. value

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Energy values, and optionally derivatives
        """
        # Handle None bounds (convert to ±inf)
        if lower_bound is None:
            lower_bound = torch.full_like(value, float("-inf"))
        if upper_bound is None:
            upper_bound = torch.full_like(value, float("inf"))

        # Compute deviations from bounds
        below_lower = value < lower_bound
        above_upper = value > upper_bound

        # Deviation from the violated bound
        deviation = torch.zeros_like(value)
        deviation[below_lower] = (value - lower_bound)[below_lower]  # negative
        deviation[above_upper] = (value - upper_bound)[above_upper]  # positive

        # Harmonic energy: E = 0.5 * k * deviation²
        energy = 0.5 * k * deviation**2

        if not compute_derivative:
            return energy

        # Derivative: dE/dr = k * deviation
        # - Below lower: deviation < 0, so dE/dr < 0 (pushes value up)
        # - Above upper: deviation > 0, so dE/dr > 0 (pushes value down)
        dEnergy = k * deviation

        return energy, dEnergy
