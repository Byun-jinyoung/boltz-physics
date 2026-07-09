#!/usr/bin/env python3
"""
DFIRE Gaussian Spline Potential (GPU-optimized)
Nadaraya-Watson kernel regression for smooth energy interpolation
Copied from DFIRE_torch/dfire_torch/potential_gaussian.py

E(r) = Σ(E_k × w_k(r)) / Σ(w_k(r))
where w_k(r) = exp(-0.5 × ((r - μ_k)/σ_k)²)
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class DFIREGaussianSpline:
    """
    DFIRE with Gaussian Spline Interpolation
    - Smooth, differentiable energy
    - GPU-optimized vectorized computation
    - Best TM-score correlation (-0.503)
    """
    e_values: torch.Tensor      # [n_types, n_types, n_bins]
    sigma_values: torch.Tensor  # [n_types, n_types, n_bins]
    centers: torch.Tensor       # [n_bins]
    types: list
    type_index: dict
    valid_pairs_tensor: torch.Tensor  # [n_types, n_types] boolean
    max_dist: float = 15.0
    device: str = 'cpu'

    @classmethod
    def load_from_pt(cls, pt_path: str, device: str = 'cpu'):
        """
        Load Gaussian Spline parameters from .pt file

        .pt file should contain:
        - E_pos or E_values: energy values [n_types, n_types, n_bins]
        - sigma_table or Sigma_values: sigma values [n_types, n_types, n_bins]
        - bin_centers or centers: bin centers [n_bins]
        - Optional: types, type_index, valid_pairs
        """
        print(f"Loading Gaussian Spline params from {pt_path}...")
        data = torch.load(pt_path, map_location=device, weights_only=False)

        # Get energy values (try different keys)
        if 'E_values' in data:
            e_values = data['E_values']
        elif 'E_pos' in data:
            e_values = data['E_pos']
        else:
            raise KeyError("No energy values found in .pt file (need 'E_values' or 'E_pos')")

        # Get sigma values
        if 'Sigma_values' in data:
            sigma_values = data['Sigma_values']
        elif 'sigma_table' in data:
            sigma_values = data['sigma_table']
        else:
            raise KeyError("No sigma values found in .pt file")

        # Get bin centers
        if 'centers' in data:
            centers = data['centers']
        elif 'bin_centers' in data:
            centers = data['bin_centers']
        else:
            raise KeyError("No bin centers found in .pt file")

        # Convert numpy to torch if needed
        if isinstance(e_values, np.ndarray):
            e_values = torch.from_numpy(e_values).float()
        if isinstance(sigma_values, np.ndarray):
            sigma_values = torch.from_numpy(sigma_values).float()
        if isinstance(centers, np.ndarray):
            centers = torch.from_numpy(centers).float()

        # Get types and type_index
        if 'types' in data:
            types = data['types']
        else:
            # Generate dummy types
            n_types = e_values.shape[0]
            types = [f"TYPE_{i}" for i in range(n_types)]

        if 'type_index' in data:
            type_index = data['type_index']
        else:
            type_index = {t: i for i, t in enumerate(types)}

        # Create valid pairs tensor
        n_types = e_values.shape[0]
        if 'valid_pairs' in data:
            valid_pairs = data['valid_pairs']
            valid_pairs_tensor = torch.zeros((n_types, n_types), dtype=torch.bool)
            for (i, j) in valid_pairs:
                valid_pairs_tensor[i, j] = True
        else:
            # Assume all pairs are valid if E_values is non-zero
            valid_pairs_tensor = (e_values.sum(dim=2) != 0)

        max_dist = data.get('max_dist', float(centers.max()) + 0.5)

        print(f"✓ Loaded {n_types} atom types, {len(centers)} distance bins")
        print(f"✓ Valid interactions: {valid_pairs_tensor.sum().item()}")
        print(f"✓ Distance range: {centers.min():.2f} - {centers.max():.2f} Å")

        return cls(
            e_values=e_values.to(device),
            sigma_values=sigma_values.to(device),
            centers=centers.to(device),
            types=types,
            type_index=type_index,
            valid_pairs_tensor=valid_pairs_tensor.to(device),
            max_dist=max_dist,
            device=device
        )

    def calculate_energy_vectorized(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        debug_grad: bool = False,
        pair_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        GPU-optimized vectorized Gaussian Spline energy calculation

        E(r) = Σ(E_k × w_k) / Σ(w_k)
        where w_k = exp(-0.5 × ((r - μ_k)/σ_k)²)

        Args:
            coords: [N, 3] coordinates
            atom_types: [N] DFIRE atom type indices
            debug_grad: If True, print gradient chain debugging info
        """
        N = coords.shape[0]
        device = coords.device

        def _debug_grad_fn(name: str, tensor: torch.Tensor):
            """Helper to debug gradient tracking"""
            if debug_grad:
                has_grad = tensor.requires_grad if hasattr(tensor, 'requires_grad') else False
                grad_fn = tensor.grad_fn if hasattr(tensor, 'grad_fn') else None
                grad_fn_name = type(grad_fn).__name__ if grad_fn else "None"
                print(f"  [GAUSS GRAD] {name}: requires_grad={has_grad}, grad_fn={grad_fn_name}")

        if debug_grad:
            print(f"  [GAUSS GRAD] === Gaussian Spline Gradient Chain ===")
            _debug_grad_fn("input coords", coords)

        # 1. Calculate all pairwise distances
        diff = coords.unsqueeze(0) - coords.unsqueeze(1)  # [N, N, 3]
        if debug_grad:
            _debug_grad_fn("diff (unsqueeze-subtract)", diff)

        dist = torch.norm(diff, dim=-1)  # [N, N]
        if debug_grad:
            _debug_grad_fn("dist (norm)", dist)

        # 2. Get upper triangular indices
        triu_indices = torch.triu_indices(N, N, offset=1, device=device)
        i_idx = triu_indices[0]
        j_idx = triu_indices[1]

        # Get distances for upper triangle
        dists = dist[i_idx, j_idx]  # [K]
        if debug_grad:
            _debug_grad_fn("dists (indexed)", dists)

        # 3. Distance cutoff mask
        dist_mask = dists < self.max_dist

        # 4. Get atom types for all pairs
        types_i = atom_types[i_idx]  # [K]
        types_j = atom_types[j_idx]  # [K]

        # 5. Valid pairs mask
        valid_mask = self.valid_pairs_tensor[types_i, types_j]  # [K]

        # 6. Combined mask
        final_mask = dist_mask & valid_mask  # [K]
        if pair_mask is not None:
            if pair_mask.shape != final_mask.shape:
                raise ValueError(
                    f"pair_mask shape mismatch: expected {tuple(final_mask.shape)}, "
                    f"got {tuple(pair_mask.shape)}"
                )
            final_mask = final_mask & pair_mask.to(device=device, dtype=torch.bool)

        # 7. Filter to only valid pairs
        valid_dists = dists[final_mask]  # [M]
        valid_types_i = types_i[final_mask]  # [M]
        valid_types_j = types_j[final_mask]  # [M]

        if debug_grad:
            _debug_grad_fn("valid_dists (bool mask)", valid_dists)
            print(f"  [GAUSS GRAD] Valid pairs count: {len(valid_dists)}")

        if len(valid_dists) == 0:
            # Return zero tensor that maintains gradient connection if needed
            zero_energy = torch.zeros(1, device=device, dtype=coords.dtype)
            if coords.requires_grad:
                # Create a dummy computation to maintain grad_fn
                zero_energy = (coords.sum() * 0.0).reshape(())
            else:
                zero_energy = torch.tensor(0.0, device=device)
            return zero_energy, {
                'total_energy': 0.0,
                'energy_per_atom': 0.0,
                'num_atoms': N,
                'contacts_scored': 0
            }

        # 8. Vectorized Gaussian interpolation
        # Get E_k and Sigma_k for all valid pairs: [M, n_bins]
        E_k = self.e_values[valid_types_i, valid_types_j, :]  # [M, n_bins]
        Sigma_k = self.sigma_values[valid_types_i, valid_types_j, :]  # [M, n_bins]

        # Centers: [n_bins] -> [1, n_bins]
        Mu_k = self.centers.unsqueeze(0)  # [1, n_bins]

        # Distances: [M] -> [M, 1]
        d = valid_dists.unsqueeze(-1)  # [M, 1]
        if debug_grad:
            _debug_grad_fn("d (unsqueeze)", d)

        # Gaussian weights: [M, n_bins]
        Sigma_k = torch.clamp(Sigma_k, min=1e-5)  # Avoid division by zero
        weights = torch.exp(-0.5 * ((d - Mu_k) / Sigma_k) ** 2)  # [M, n_bins]
        if debug_grad:
            _debug_grad_fn("weights (exp)", weights)

        # Nadaraya-Watson: E = Σ(E_k × w_k) / Σ(w_k)
        numerator = (E_k * weights).sum(dim=-1)  # [M]
        denominator = weights.sum(dim=-1)  # [M]
        denominator = torch.clamp(denominator, min=1e-10)

        if debug_grad:
            _debug_grad_fn("numerator (E*w sum)", numerator)
            _debug_grad_fn("denominator (w sum)", denominator)

        energies = numerator / denominator  # [M]
        if debug_grad:
            _debug_grad_fn("energies (division)", energies)

        # 9. Sum all energies
        total_energy = energies.sum()
        energy_per_atom = total_energy / N

        if debug_grad:
            _debug_grad_fn("total_energy (sum)", total_energy)
            print(f"  [GAUSS GRAD] === End Gradient Chain ===")

        info = {
            'total_energy': total_energy.item(),
            'energy_per_atom': energy_per_atom.item(),
            'num_atoms': N,
            'contacts_scored': len(valid_dists)
        }

        # Return total_energy (NOT energy_per_atom) to match .lib behavior
        return total_energy, info

    def calculate_energy(self, coords, atom_types, pair_mask: torch.Tensor = None):
        """Alias for compatibility"""
        return self.calculate_energy_vectorized(coords, atom_types, pair_mask=pair_mask)

    def calculate_energy_and_gradient(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        pair_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Calculate DFIRE energy AND analytical gradient.

        No autograd needed - works in inference_mode!

        Gradient formula (quotient rule):
        E(r) = num / den, where num = Σ(E_k × w_k), den = Σw_k
        dE/dr = (d_num/dr - E × d_den/dr) / den

        where dw_k/dr = w_k × (-(r - μ_k) / σ_k²)

        Returns:
            energy: scalar, total DFIRE energy
            gradient: [N, 3], per-atom gradient (∂E/∂coords)
            info: dict with statistics
        """
        N = coords.shape[0]
        device = coords.device
        dtype = coords.dtype

        # Initialize gradient accumulator
        grad_coords = torch.zeros_like(coords)  # [N, 3]

        # 1. Calculate all pairwise distances and direction vectors
        diff = coords.unsqueeze(0) - coords.unsqueeze(1)  # [N, N, 3]: r_i - r_j
        dist = torch.norm(diff, dim=-1)  # [N, N]

        # Avoid division by zero for self-pairs
        dist_safe = dist.clone()
        dist_safe[dist_safe == 0] = 1.0
        # Unit vectors: (r_i - r_j) / |r_i - r_j|
        unit_vec = diff / dist_safe.unsqueeze(-1)  # [N, N, 3]

        # 2. Get upper triangular indices (avoid double counting)
        triu_indices = torch.triu_indices(N, N, offset=1, device=device)
        i_idx = triu_indices[0]
        j_idx = triu_indices[1]

        # Get distances and unit vectors for upper triangle
        dists = dist[i_idx, j_idx]  # [K]
        unit_vecs = unit_vec[i_idx, j_idx]  # [K, 3]

        # 3. Apply masks
        dist_mask = dists < self.max_dist
        types_i = atom_types[i_idx]
        types_j = atom_types[j_idx]
        valid_mask = self.valid_pairs_tensor[types_i, types_j]
        final_mask = dist_mask & valid_mask
        if pair_mask is not None:
            if pair_mask.shape != final_mask.shape:
                raise ValueError(
                    f"pair_mask shape mismatch: expected {tuple(final_mask.shape)}, "
                    f"got {tuple(pair_mask.shape)}"
                )
            final_mask = final_mask & pair_mask.to(device=device, dtype=torch.bool)

        # Filter to valid pairs
        valid_dists = dists[final_mask]  # [M]
        valid_unit_vecs = unit_vecs[final_mask]  # [M, 3]
        valid_i_idx = i_idx[final_mask]  # [M]
        valid_j_idx = j_idx[final_mask]  # [M]
        valid_types_i = types_i[final_mask]
        valid_types_j = types_j[final_mask]

        M = len(valid_dists)

        if M == 0:
            return torch.tensor(0.0, device=device, dtype=dtype), grad_coords, {
                'total_energy': 0.0,
                'energy_per_atom': 0.0,
                'num_atoms': N,
                'contacts_scored': 0
            }

        # 4. Get parameters for valid pairs
        E_k = self.e_values[valid_types_i, valid_types_j, :]  # [M, n_bins]
        Sigma_k = self.sigma_values[valid_types_i, valid_types_j, :]  # [M, n_bins]
        Sigma_k = torch.clamp(Sigma_k, min=1e-5)
        Mu_k = self.centers.unsqueeze(0)  # [1, n_bins]

        # 5. Compute Gaussian weights
        d = valid_dists.unsqueeze(-1)  # [M, 1]
        delta = d - Mu_k  # [M, n_bins]: (r - μ_k)
        weights = torch.exp(-0.5 * (delta / Sigma_k) ** 2)  # [M, n_bins]

        # 6. Compute energy per pair
        numerator = (E_k * weights).sum(dim=-1)  # [M]
        denominator = weights.sum(dim=-1)  # [M]
        denominator = torch.clamp(denominator, min=1e-10)
        energies = numerator / denominator  # [M]

        # 7. Compute dE/dr for each pair (analytical gradient)
        # dw_k/dr = w_k × (-(r - μ_k) / σ_k²)
        dw_dr = weights * (-delta / (Sigma_k ** 2))  # [M, n_bins]

        # d_num/dr = Σ(E_k × dw_k/dr)
        d_num_dr = (E_k * dw_dr).sum(dim=-1)  # [M]

        # d_den/dr = Σ(dw_k/dr)
        d_den_dr = dw_dr.sum(dim=-1)  # [M]

        # dE/dr = (d_num/dr - E × d_den/dr) / den
        dE_dr = (d_num_dr - energies * d_den_dr) / denominator  # [M]

        # 8. Convert dE/dr to dE/d(coords)
        # Note: diff = coords.unsqueeze(0) - coords.unsqueeze(1) gives diff[i,j] = coords[j] - coords[i]
        # So unit_vec[i,j] points FROM i TO j
        # For pair (i, j): r_ij = |coords_i - coords_j|
        # ∂r_ij/∂coords_i = -(coords_j - coords_i) / r_ij = -unit_vec
        # ∂r_ij/∂coords_j = (coords_j - coords_i) / r_ij = +unit_vec
        # ∂E/∂coords_i += dE/dr × (-unit_vec)
        # ∂E/∂coords_j += dE/dr × (+unit_vec)

        grad_pair = dE_dr.unsqueeze(-1) * valid_unit_vecs  # [M, 3]

        # Accumulate gradients using index_add
        # For atom i: subtract grad_pair (since unit_vec points away from i)
        grad_coords.index_add_(0, valid_i_idx, -grad_pair)
        # For atom j: add grad_pair (since unit_vec points toward j)
        grad_coords.index_add_(0, valid_j_idx, grad_pair)

        # 9. Total energy
        total_energy = energies.sum()

        info = {
            'total_energy': total_energy.item(),
            'energy_per_atom': total_energy.item() / N,
            'num_atoms': N,
            'contacts_scored': M
        }

        return total_energy, grad_coords, info
