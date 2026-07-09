#!/usr/bin/env python3
"""
GPU-Optimized DFIRE Potential with Catmull-Rom Interpolation
Copied from DFIRE_torch/dfire_torch/potential.py
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class DFIREPotentialTorch:
    """
    GPU-optimized DFIRE Potential
    - Catmull-Rom cubic spline interpolation
    - 완전 벡터화 (no Python loops)
    - 모든 pair를 동시에 계산
    """
    table: torch.Tensor  # [n_types, n_types, n_bins]
    types: list
    type_index: dict
    valid_pairs_tensor: torch.Tensor  # [n_types, n_types] boolean mask
    bin_width: float = 0.5
    max_dist: float = 15.0
    device: str = 'cpu'

    @classmethod
    def load_from_lib(cls, lib_path: str, device: str = 'cpu'):
        """Load DFIRE potential from .lib file"""
        print(f"Loading DFIRE potential from {lib_path}...")

        with open(lib_path, 'r') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]

        entries = []
        type_set = set()
        nbin = None

        for line in lines:
            parts = line.split()
            if len(parts) < 6:
                continue

            try:
                values = np.array([float(x) for x in parts[4:]], dtype=np.float32)
            except ValueError:
                continue

            if nbin is None:
                nbin = len(values)
            elif len(values) != nbin:
                raise ValueError(f"Inconsistent bin count: {len(values)} vs {nbin}")

            t1 = f"{parts[0]} {parts[1]}"
            t2 = f"{parts[2]} {parts[3]}"
            entries.append((t1, t2, values))
            type_set.add(t1)
            type_set.add(t2)

        if nbin is None or not entries:
            raise ValueError(f"Invalid DFIRE lib: {lib_path}")

        types = sorted(type_set)
        idx_map = {t: i for i, t in enumerate(types)}

        # Create PyTorch tensor table
        table_np = np.zeros((len(types), len(types), nbin), dtype=np.float32)
        valid_pairs_np = np.zeros((len(types), len(types)), dtype=bool)

        for t1, t2, values in entries:
            i, j = idx_map[t1], idx_map[t2]
            table_np[i, j, :] = values
            table_np[j, i, :] = values
            valid_pairs_np[i, j] = True
            valid_pairs_np[j, i] = True

        table_torch = torch.from_numpy(table_np).to(device)
        valid_pairs_torch = torch.from_numpy(valid_pairs_np).to(device)

        print(f"✓ Loaded {len(types)} atom types, {nbin} distance bins")
        print(f"✓ Valid interactions: {valid_pairs_np.sum()}")
        print(f"✓ Bin width: 0.5 Å, Max distance: {nbin * 0.5} Å")

        return cls(
            table=table_torch,
            types=types,
            type_index=idx_map,
            valid_pairs_tensor=valid_pairs_torch,
            bin_width=0.5,
            max_dist=nbin * 0.5,
            device=device
        )

    def calculate_energy_vectorized(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        pair_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Vectorized energy calculation with cubic interpolation (differentiable)

        Args:
            coords: [N, 3]
            atom_types: [N] (long tensor with type indices)

        Returns:
            total_energy (Tensor), info_dict
        """
        N = coords.shape[0]
        device = coords.device

        # 1. Pairwise distances [N, N]
        # Use custom norm (sqrt(sum+eps)) to avoid NaN gradients at dist=0
        diff = coords.unsqueeze(0) - coords.unsqueeze(1)
        dist = torch.sqrt((diff**2).sum(dim=-1) + 1e-8)

        # 2. Upper triangular mask
        triu_indices = torch.triu_indices(N, N, offset=1, device=device)
        i_idx = triu_indices[0]
        j_idx = triu_indices[1]

        dists = dist[i_idx, j_idx]  # [K]
        dist_mask = dists < self.max_dist

        # 3. Atom types
        types_i = atom_types[i_idx]
        types_j = atom_types[j_idx]

        # 4. Valid pair check
        valid_mask = self.valid_pairs_tensor[types_i, types_j]
        
        # 5. Final mask
        final_mask = dist_mask & valid_mask
        if pair_mask is not None:
            if pair_mask.shape != final_mask.shape:
                raise ValueError(
                    f"pair_mask shape mismatch: expected {tuple(final_mask.shape)}, "
                    f"got {tuple(pair_mask.shape)}"
                )
            final_mask = final_mask & pair_mask.to(device=device, dtype=torch.bool)

        # 6. Filter valid pairs
        valid_dists = dists[final_mask]  # [M]
        valid_types_i = types_i[final_mask]
        valid_types_j = types_j[final_mask]

        if len(valid_dists) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True), {
                'total_energy': 0.0,
                'energy_per_atom': 0.0,
                'num_atoms': N,
                'contacts_scored': 0
            }

        # 7. Differentiable Cubic Interpolation (Catmull-Rom)
        # Continuous bin index
        x = valid_dists / self.bin_width
        idx = torch.floor(x).long()
        t = x - idx
        
        nbin = self.table.shape[2]
        
        # Get 4 neighbors (clamped)
        # p0: idx-1, p1: idx, p2: idx+1, p3: idx+2
        idx0 = torch.clamp(idx - 1, 0, nbin - 1)
        idx1 = torch.clamp(idx,     0, nbin - 1)
        idx2 = torch.clamp(idx + 1, 0, nbin - 1)
        idx3 = torch.clamp(idx + 2, 0, nbin - 1)
        
        # Gather values
        p0 = self.table[valid_types_i, valid_types_j, idx0]
        p1 = self.table[valid_types_i, valid_types_j, idx1]
        p2 = self.table[valid_types_i, valid_types_j, idx2]
        p3 = self.table[valid_types_i, valid_types_j, idx3]
        
        # Catmull-Rom spline formula
        # f(t) = 0.5 * ( (2*p1) + (-p0 + p2)*t + (2*p0 - 5*p1 + 4*p2 - p3)*t^2 + (-p0 + 3*p1 - 3*p2 + p3)*t^3 )
        t2 = t * t
        t3 = t2 * t
        
        energies = 0.5 * (
            (2 * p1) +
            (-p0 + p2) * t +
            (2*p0 - 5*p1 + 4*p2 - p3) * t2 +
            (-p0 + 3*p1 - 3*p2 + p3) * t3
        )

        # 8. Sum energies
        total_energy = energies.sum()
        
        # Detach for logging
        energy_val = total_energy.item()
        
        info = {
            'total_energy': energy_val,
            'energy_per_atom': energy_val / N,
            'num_atoms': N,
            'contacts_scored': len(valid_dists)
        }

        return total_energy, info

    def calculate_energy(self, coords, atom_types, pair_mask: torch.Tensor = None):
        """Alias for compatibility"""
        return self.calculate_energy_vectorized(coords, atom_types, pair_mask=pair_mask)
