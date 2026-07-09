"""Numerical gradient verification for GB analytical gradient.

Compares analytical dE/dr against finite-difference (E(r+h) - E(r-h)) / (2h)
for a small protein system using actual AMBER parameters.
"""
import torch
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from boltz.model.potentials.amber.nonbonded.gb_solvation_calculator import (
    GBSolvationCalculator,
)


def _make_test_system(n_atoms=20, seed=42):
    """Create a small test system with realistic parameters.

    Returns:
        coords: (n_atoms, 3) random coordinates in ~5Å box
        pair_i, pair_j: (n_pairs,) all-pairs indices
        intrinsic_radii: (n_atoms,) realistic mbondi2 radii
        charges: (n_atoms,) realistic partial charges
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    coords = torch.randn(n_atoms, 3, dtype=torch.float64) * 2.0 + 5.0

    # Generate all pairs
    pair_i, pair_j = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pair_i.append(i)
            pair_j.append(j)
    pair_i = torch.tensor(pair_i, dtype=torch.long)
    pair_j = torch.tensor(pair_j, dtype=torch.long)

    # Realistic mbondi2 radii (mix of C=1.70, N=1.55, O=1.50, H=1.20, S=1.80)
    radius_pool = [1.70, 1.70, 1.55, 1.50, 1.20, 1.20, 1.80]
    intrinsic_radii = torch.tensor(
        [radius_pool[i % len(radius_pool)] for i in range(n_atoms)],
        dtype=torch.float64,
    )

    # Realistic partial charges (sum near zero)
    charges = torch.randn(n_atoms, dtype=torch.float64) * 0.3
    charges -= charges.mean()  # neutralize

    return coords, pair_i, pair_j, intrinsic_radii, charges


def _numerical_gradient(coords, pair_i, pair_j, intrinsic_radii, charges, n_atoms, h=1e-5):
    """Compute GB energy gradient via central finite differences.

    Returns:
        grad: (n_atoms, 3) numerical gradient
    """
    grad = torch.zeros_like(coords)
    for atom in range(n_atoms):
        for dim in range(3):
            coords_plus = coords.clone()
            coords_minus = coords.clone()
            coords_plus[atom, dim] += h
            coords_minus[atom, dim] -= h

            # Recompute distances for plus
            diff_p = coords_plus[pair_i] - coords_plus[pair_j]
            dist_p = torch.norm(diff_p, dim=-1)
            R_p = GBSolvationCalculator.compute_born_radii(
                pair_i, pair_j, dist_p, intrinsic_radii, n_atoms
            )
            E_p = GBSolvationCalculator.compute_gb_energy(
                pair_i, pair_j, dist_p, R_p, charges
            )

            # Recompute distances for minus
            diff_m = coords_minus[pair_i] - coords_minus[pair_j]
            dist_m = torch.norm(diff_m, dim=-1)
            R_m = GBSolvationCalculator.compute_born_radii(
                pair_i, pair_j, dist_m, intrinsic_radii, n_atoms
            )
            E_m = GBSolvationCalculator.compute_gb_energy(
                pair_i, pair_j, dist_m, R_m, charges
            )

            grad[atom, dim] = (E_p - E_m) / (2 * h)
    return grad


class TestGBAnalyticalGradient:
    """Verify analytical GB gradient matches numerical gradient."""

    def test_analytical_vs_numerical_gradient(self):
        """Core test: analytical gradient matches finite-difference within tolerance."""
        coords, pair_i, pair_j, radii, charges = _make_test_system(n_atoms=20)
        n_atoms = coords.shape[0]

        # Numerical gradient (ground truth)
        num_grad = _numerical_gradient(coords, pair_i, pair_j, radii, charges, n_atoms)

        # Analytical gradient (to be implemented)
        distances = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        r_ij = coords[pair_i] - coords[pair_j]

        ana_result = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i,
            pair_j=pair_j,
            distances=distances,
            r_ij=r_ij,
            intrinsic_radii=radii,
            charges=charges,
            n_atoms=n_atoms,
            n_heavy=n_atoms,
        )
        # ana_result is RawPairGradient; scatter_add to per-atom
        ana_grad = torch.zeros(n_atoms, 3, dtype=torch.float64)
        ana_grad.scatter_add_(0, pair_i.unsqueeze(-1).expand(-1, 3), ana_result.grad_pair_i.squeeze(0).to(torch.float64))
        ana_grad.scatter_add_(0, pair_j.unsqueeze(-1).expand(-1, 3), ana_result.grad_pair_j.squeeze(0).to(torch.float64))

        # Compare
        max_diff = (ana_grad - num_grad).abs().max().item()
        rel_err = (ana_grad - num_grad).norm() / num_grad.norm()

        print(f"\n  Analytical vs Numerical: max_diff={max_diff:.2e}, rel_err={rel_err:.2e}")
        print(f"  num_grad norm={num_grad.norm():.4f}, ana_grad norm={ana_grad.norm():.4f}")

        assert max_diff < 1e-4, f"Max absolute diff: {max_diff:.2e}"
        assert rel_err < 1e-4, f"Relative error: {rel_err:.2e}"

    def test_analytical_vs_autograd(self):
        """Cross-check: analytical gradient matches existing autograd gradient."""
        coords, pair_i, pair_j, radii, charges = _make_test_system(n_atoms=15)
        n_atoms = coords.shape[0]

        # Autograd gradient (legacy implementation)
        autograd_grad = GBSolvationCalculator._compute_gb_gradient_autograd(
            coords=coords.float(),
            pair_i=pair_i,
            pair_j=pair_j,
            intrinsic_radii=radii.float(),
            charges=charges.float(),
            n_atoms=n_atoms,
        )

        # Analytical gradient
        distances = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        r_ij = coords[pair_i] - coords[pair_j]

        ana_result = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i,
            pair_j=pair_j,
            distances=distances,
            r_ij=r_ij,
            intrinsic_radii=radii,
            charges=charges,
            n_atoms=n_atoms,
            n_heavy=n_atoms,
        )
        ana_grad = torch.zeros(n_atoms, 3, dtype=torch.float64)
        ana_grad.scatter_add_(0, pair_i.unsqueeze(-1).expand(-1, 3), ana_result.grad_pair_i.squeeze(0).to(torch.float64))
        ana_grad.scatter_add_(0, pair_j.unsqueeze(-1).expand(-1, 3), ana_result.grad_pair_j.squeeze(0).to(torch.float64))

        max_diff = (ana_grad.float() - autograd_grad).abs().max().item()
        print(f"\n  Analytical vs Autograd: max_diff={max_diff:.2e}")
        assert max_diff < 1e-3, f"Analytical vs autograd max diff: {max_diff:.2e}"

    def test_newtons_third_law(self):
        """grad_pair_j must equal -grad_pair_i for all pairs."""
        coords, pair_i, pair_j, radii, charges = _make_test_system(n_atoms=10)
        distances = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        r_ij = coords[pair_i] - coords[pair_j]

        result = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i, pair_j=pair_j,
            distances=distances, r_ij=r_ij,
            intrinsic_radii=radii, charges=charges,
            n_atoms=coords.shape[0], n_heavy=coords.shape[0],
        )

        diff = (result.grad_pair_i + result.grad_pair_j).abs().max().item()
        print(f"\n  Newton's 3rd law max violation: {diff:.2e}")
        assert diff < 1e-12, f"Newton's 3rd law violation: {diff:.2e}"

    def test_batch_dimension(self):
        """Analytical gradient handles batch dimension correctly."""
        coords, pair_i, pair_j, radii, charges = _make_test_system(n_atoms=10)
        n_atoms = coords.shape[0]

        # Single sample
        distances_1d = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        r_ij_1d = coords[pair_i] - coords[pair_j]

        result_1d = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i, pair_j=pair_j,
            distances=distances_1d, r_ij=r_ij_1d,
            intrinsic_radii=radii, charges=charges,
            n_atoms=n_atoms, n_heavy=n_atoms,
        )

        # Batched (2 identical samples)
        distances_2d = distances_1d.unsqueeze(0).expand(2, -1)
        r_ij_2d = r_ij_1d.unsqueeze(0).expand(2, -1, -1)

        result_2d = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i, pair_j=pair_j,
            distances=distances_2d, r_ij=r_ij_2d,
            intrinsic_radii=radii, charges=charges,
            n_atoms=n_atoms, n_heavy=n_atoms,
        )

        assert result_2d.batch_size == 2
        assert result_2d.had_batch_dim == True
        assert result_1d.had_batch_dim == False
        # Both samples should give identical gradients
        diff = (result_2d.grad_pair_i[0] - result_2d.grad_pair_i[1]).abs().max().item()
        print(f"\n  Batch consistency max diff: {diff:.2e}")
        assert diff < 1e-10, f"Batch samples differ: {diff:.2e}"

    def test_output_shapes(self):
        """Verify all RawPairGradient fields have correct shapes."""
        coords, pair_i, pair_j, radii, charges = _make_test_system(n_atoms=10)
        n_atoms = coords.shape[0]
        n_pairs = pair_i.shape[0]

        distances = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        r_ij = coords[pair_i] - coords[pair_j]

        result = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i, pair_j=pair_j,
            distances=distances, r_ij=r_ij,
            intrinsic_radii=radii, charges=charges,
            n_atoms=n_atoms, n_heavy=n_atoms,
        )

        # Unbatched → batch_size=1
        assert result.grad_pair_i.shape == (1, n_pairs, 3), f"grad_pair_i shape: {result.grad_pair_i.shape}"
        assert result.grad_pair_j.shape == (1, n_pairs, 3), f"grad_pair_j shape: {result.grad_pair_j.shape}"
        assert result.pair_i.shape == (n_pairs,), f"pair_i shape: {result.pair_i.shape}"
        assert result.pair_j.shape == (n_pairs,), f"pair_j shape: {result.pair_j.shape}"
        assert result.n_total == n_atoms
        assert result.n_heavy == n_atoms
        assert result.batch_size == 1
        assert result.had_batch_dim == False

    def test_empty_pairs(self):
        """Empty pair list should return zero gradients."""
        n_atoms = 5
        pair_i = torch.tensor([], dtype=torch.long)
        pair_j = torch.tensor([], dtype=torch.long)
        distances = torch.tensor([], dtype=torch.float64)
        r_ij = torch.zeros(0, 3, dtype=torch.float64)
        radii = torch.full((n_atoms,), 1.70, dtype=torch.float64)
        charges = torch.randn(n_atoms, dtype=torch.float64) * 0.3

        result = GBSolvationCalculator.compute_gb_gradient(
            pair_i=pair_i, pair_j=pair_j,
            distances=distances, r_ij=r_ij,
            intrinsic_radii=radii, charges=charges,
            n_atoms=n_atoms, n_heavy=n_atoms,
        )

        assert result.grad_pair_i.shape[1] == 0
        assert result.grad_pair_j.shape[1] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
