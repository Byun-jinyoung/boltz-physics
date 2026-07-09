"""
NMR chain-level COM steering potentials.

This module provides chain-level steering for NMR constraints:
- NMRChainCOMPotential: Chain COM-based NMR constraints for cross-chain
  (moves entire chains as rigid bodies via translation + rotation)

Implementation: Translation + Rotation
- Translation: All atoms in each chain receive aggregated force
- Rotation: Torque-based rotation around chain COM
- Chain moves as rigid body toward satisfying NMR constraints
- No internal structure distortion

Reference Pattern:
- SymmetricChainCOMPotential (potentials.py): Chain-level COM mechanism
- NMRResidueCOMPotential (nmr.py): NMR constraint processing
"""

import torch

from boltz.model.potentials.potentials import DistancePotential
from boltz.model.potentials.amber.base import AmberPotential
from boltz.model.potentials.amber.energy_func import FlatBottomHarmonicPotential


class NMRChainCOMPotential(AmberPotential, FlatBottomHarmonicPotential, DistancePotential):
    """
    Chain-level COM steering for cross-chain NMR constraints.

    This potential solves the cross-chain NMR constraint problem by:
    1. Filtering NMR constraints to only cross-chain pairs
    2. Converting CB-CB constraints to Chain COM-COM constraints
    3. Broadcasting gradient to ALL atoms in each chain (100% coverage)
    4. Enabling whole chain movement via translation

    Key improvements over NMRResidueCOMPotential:
    - Atom coverage: ~20% → 100%
    - Movement: Individual residues → Entire chains
    - Effect: Chain translates as rigid body

    Parameters
    ----------
    com_buffer : float, default=5.0
        Buffer added to upper bounds to account for CB-COM offset
        (chain COM can be quite far from CB atoms at interface)
    chain_only : bool, default=True
        If True, only process cross-chain constraints
        If False, process all NMR constraints (not recommended)

    Data Flow
    ---------
    Input:
        - feats["nmr_distance_atom_index"]: CB atom pair indices [2, N]
        - feats["atom_to_token"]: one-hot atom→residue mapping [n_atoms, n_tokens]
        - feats["asym_id"]: chain ID per residue [n_tokens]
        - feats["atom_pad_mask"]: padding mask [n_atoms]

    Processing:
        1. Compute atom_chain_id = atom_to_token @ asym_id
        2. Filter to cross-chain constraints only
        3. Convert CB pairs to chain pairs
        4. Aggregate bounds per chain pair (min of upper, max of lower)
        5. com_args = (atom_chain_id, atom_pad_mask) enables COM mechanism

    Output:
        - Gradient applied to ALL atoms in constraint chains
        - Chain moves as rigid body via translation
    """

    def __init__(
        self,
        parameters=None,
        per_pair_threshold=1200.0,  # Increased 100x for very strong force constant
        per_pair_max_cap=5000.0,    # Increased 100x to accommodate 100x force constant
        per_pair_alpha=1200.0,      # Increased 100x for proportional log compression
        com_buffer=5.0,
        chain_only=True,
        debug_enabled=False,
    ):
        super().__init__(parameters)
        self.debug_enabled = debug_enabled
        self._init_amber_params(
            threshold=per_pair_threshold,
            max_cap=per_pair_max_cap,
            alpha=per_pair_alpha,
            max_grad_norm=3300.0,  # Increased 100x for global norm cap
        )
        self.com_buffer = com_buffer
        self.chain_only = chain_only

    def compute_args(self, feats, parameters):
        """
        Compute arguments for Chain COM-based NMR distance potential.

        Key difference from NMRResidueCOMPotential:
        - Returns com_args = (atom_chain_id, atom_pad_mask)
        - This broadcasts gradient to ALL atoms in each chain
        - Only processes cross-chain constraints

        Returns
        -------
        tuple
            (chain_pair_index, (k, lower_bounds, upper_bounds), com_args, None, None)
            where com_args = (atom_chain_id, atom_pad_mask)
        """
        # Check if NMR distance features exist
        if "nmr_distance_atom_index" not in feats:
            device = next(iter(feats.values())).device if feats else 'cpu'
            return (
                torch.empty((2, 0), device=device, dtype=torch.long),
                (torch.empty(0, device=device), torch.empty(0, device=device), torch.empty(0, device=device)),
                None, None, None,
            )

        # 1. Get CB atom pair indices
        cb_pair_index = feats["nmr_distance_atom_index"][0]  # [2, N_constraints]
        lower_bounds = feats["nmr_distance_lower_bounds"][0].clone()
        upper_bounds = feats["nmr_distance_upper_bounds"][0].clone()
        weights = feats["nmr_distance_weights"][0]

        device = cb_pair_index.device

        # 2. Compute atom → chain mapping (from SymmetricChainCOMPotential pattern)
        # atom_to_token: [1, n_atoms, n_tokens] one-hot
        # asym_id: [1, n_tokens] chain ID per token
        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(),
                feats["asym_id"].unsqueeze(-1).float()
            )
            .squeeze(-1)
            .long()
        )[0]  # [n_atoms]

        atom_pad_mask = feats["atom_pad_mask"][0].bool()  # [n_atoms]

        # 3. Get chain IDs for each CB atom in constraints
        chain_i = atom_chain_id[cb_pair_index[0]]  # [N_constraints]
        chain_j = atom_chain_id[cb_pair_index[1]]  # [N_constraints]

        # 4. Filter to cross-chain constraints only
        if self.chain_only:
            cross_chain_mask = chain_i != chain_j
        else:
            cross_chain_mask = torch.ones(cb_pair_index.shape[1], dtype=torch.bool, device=device)

        n_original = cb_pair_index.shape[1]
        n_cross_chain = cross_chain_mask.sum().item()

        if n_cross_chain == 0:
            # No cross-chain constraints
            if not self._config_logged:
                self._log_config(f"[NMRChainCOM] No cross-chain constraints found (total: {n_original})")
                self._mark_config_logged()
            return (
                torch.empty((2, 0), device=device, dtype=torch.long),
                (torch.empty(0, device=device), torch.empty(0, device=device), torch.empty(0, device=device)),
                None, None, None,
            )

        # Filter constraints
        chain_i = chain_i[cross_chain_mask]
        chain_j = chain_j[cross_chain_mask]
        lower_bounds = lower_bounds[cross_chain_mask]
        upper_bounds = upper_bounds[cross_chain_mask]
        weights = weights[cross_chain_mask]

        # 5. Create chain pair index (ensure smaller ID first for consistency)
        chain_pair_index = torch.stack([
            torch.minimum(chain_i, chain_j),
            torch.maximum(chain_i, chain_j),
        ])  # [2, N_cross_chain]

        # 6. Aggregate constraints per unique chain pair
        # For multiple constraints between same chain pair, aggregate bounds
        unique_pairs, inverse_indices = torch.unique(
            chain_pair_index, dim=1, return_inverse=True
        )  # unique_pairs: [2, N_unique], inverse_indices: [N_cross_chain]

        n_unique = unique_pairs.shape[1]

        # Aggregate bounds: max of lower, min of upper
        agg_lower = torch.zeros(n_unique, device=device)
        agg_upper = torch.full((n_unique,), float('inf'), device=device)
        agg_weights = torch.zeros(n_unique, device=device)
        agg_counts = torch.zeros(n_unique, device=device)

        for idx in range(n_cross_chain):
            pair_idx = inverse_indices[idx]
            agg_lower[pair_idx] = torch.maximum(agg_lower[pair_idx], lower_bounds[idx])
            if torch.isfinite(upper_bounds[idx]):
                agg_upper[pair_idx] = torch.minimum(agg_upper[pair_idx], upper_bounds[idx])
            agg_weights[pair_idx] += weights[idx]
            agg_counts[pair_idx] += 1

        # Sum weights: more constraints → stronger steering force
        # (agg_weights already accumulated via += above)

        # 7. Log configuration info
        if not self._config_logged:
            n_chains = atom_chain_id.max().item() + 1
            n_atoms = atom_pad_mask.sum().item()

            # Count atoms in involved chains
            involved_chains = torch.unique(unique_pairs)
            atoms_in_chains = (atom_chain_id.unsqueeze(0) == involved_chains.unsqueeze(1)).any(dim=0)
            n_involved_atoms = atoms_in_chains.sum().item()

            self._log_config(f"[NMRChainCOM] Processing {n_cross_chain} cross-chain constraints "
                           f"({n_original - n_cross_chain} same-chain filtered)")
            self._log_config(f"  Unique chain pairs: {n_unique}")
            self._log_config(f"  Total chains: {n_chains}, atoms: {n_atoms}")
            self._log_config(f"  Involved chains: {len(involved_chains)}, "
                           f"atoms: {n_involved_atoms} ({100*n_involved_atoms/n_atoms:.1f}%)")
            self._log_config(f"  COM buffer: {self.com_buffer:.2f}A")
            self._log_config(f"  Original bounds: [{lower_bounds.min().item():.2f}, "
                           f"{upper_bounds[torch.isfinite(upper_bounds)].max().item() if torch.isfinite(upper_bounds).any() else float('inf'):.2f}]A")

        # 8. Apply buffers (with additional COM offset buffer)
        final_lower = agg_lower * (1.0 - parameters["lower_buffer"])

        finite_mask = torch.isfinite(agg_upper)
        final_upper = agg_upper.clone()
        final_upper[finite_mask] = agg_upper[finite_mask] * (1.0 + parameters["upper_buffer"]) + self.com_buffer

        # 9. Apply weights as force constants
        k = agg_weights * parameters["base_force_constant"]

        if not self._config_logged:
            self._log_config(f"  Final bounds: [{final_lower.min().item():.2f}, "
                           f"{final_upper[finite_mask].max().item() if finite_mask.any() else float('inf'):.2f}]A")
            self._log_config(f"  Force constants: [{k.min().item():.2f}, {k.max().item():.2f}]")
            self._mark_config_logged()

        # 10. Return with com_args to enable Chain-level COM mechanism
        # com_args = (group_index_per_atom, atom_pad_mask)
        # Using atom_chain_id makes all atoms in same chain receive same gradient
        com_args = (atom_chain_id, atom_pad_mask)

        return unique_pairs, (k, final_lower, final_upper), com_args, None, None

    def compute_gradient(self, coords, feats, parameters, disable_protection=False):
        """
        Compute rigid-body chain translation + rotation gradient from CB-CB constraints.

        Steps:
        1) Extract cross-chain CB-CB constraints
        2) Compute flat-bottom gradient on CB distances
        3) Aggregate to per-chain translation forces (sum)
        4) Compute per-chain torque and apply rotation update
        """

        # Reuse existing NMR args for CB pairs and bounds
        if "nmr_distance_atom_index" not in feats:
            return torch.zeros_like(coords)

        cb_pair_index = feats["nmr_distance_atom_index"][0]  # [2, N]
        lower_bounds = feats["nmr_distance_lower_bounds"][0].clone()
        upper_bounds = feats["nmr_distance_upper_bounds"][0].clone()
        weights = feats["nmr_distance_weights"][0]

        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(),
                feats["asym_id"].unsqueeze(-1).float(),
            )
            .squeeze(-1)
            .long()
        )[0]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()

        chain_i = atom_chain_id[cb_pair_index[0]]
        chain_j = atom_chain_id[cb_pair_index[1]]
        cross_chain_mask = chain_i != chain_j
        if cross_chain_mask.sum().item() == 0:
            return torch.zeros_like(coords)

        cb_pair_index = cb_pair_index[:, cross_chain_mask]
        chain_i = chain_i[cross_chain_mask]
        chain_j = chain_j[cross_chain_mask]
        lower_bounds = lower_bounds[cross_chain_mask]
        upper_bounds = upper_bounds[cross_chain_mask]
        weights = weights[cross_chain_mask]

        k = weights * parameters["base_force_constant"]

        coords_batch = coords if coords.dim() == 3 else coords.unsqueeze(0)
        valid_coords = coords_batch[:, atom_pad_mask, :]
        valid_chain_id = atom_chain_id[atom_pad_mask]
        if valid_chain_id.numel() == 0:
            return torch.zeros_like(coords)

        n_chains = int(valid_chain_id.max().item()) + 1
        com = torch.zeros(
            (coords_batch.shape[0], n_chains, 3), device=coords.device
        )
        counts = torch.zeros(
            (coords_batch.shape[0], n_chains, 1), device=coords.device
        )
        com.scatter_add_(
            1,
            valid_chain_id[None, :, None].expand(coords_batch.shape[0], -1, 3),
            valid_coords,
        )
        counts.scatter_add_(
            1,
            valid_chain_id[None, :, None].expand(coords_batch.shape[0], -1, 1),
            torch.ones_like(valid_coords[..., :1]),
        )
        com = com / counts.clamp(min=1.0)

        # CB distance gradient (flat-bottom)
        distances, grad_value = DistancePotential.compute_variable(
            self, coords_batch, cb_pair_index, compute_gradient=True
        )

        _, dEnergy = FlatBottomHarmonicPotential.compute_function(
            self,
            distances,
            k,
            lower_bounds,
            upper_bounds,
            compute_derivative=True,
        )
        grad_per_pair = grad_value * dEnergy.unsqueeze(-2).unsqueeze(-1)
        grad_per_pair = self._apply_per_pair_gradient_cap(
            grad_per_pair, cb_pair_index, dEnergy
        )

        # Aggregate translation force per chain (sum)
        n_pairs = cb_pair_index.shape[1]
        pair_chain_index = torch.stack([chain_i, chain_j], dim=0)  # [2, N_pairs]
        flat_chain_index = pair_chain_index.flatten()
        flat_grad = grad_per_pair.reshape(coords_batch.shape[0], -1, 3)
        chain_force = torch.zeros(
            (coords_batch.shape[0], n_chains, 3), device=coords.device
        )
        chain_force.scatter_add_(
            1,
            flat_chain_index[None, :, None].expand(coords_batch.shape[0], -1, 3),
            flat_grad,
        )

        # Reduce translation dominance (orientation is encoded in rotation, not translation)
        # Root cause: translation(5.0Å/step) >> rotation(0.75Å/step) → translation_weight reduces this gap
        translation_weight = parameters.get("translation_weight", 0.3)
        chain_force = chain_force * translation_weight

        # Rotation: torque = sum((r_i - COM) x F_i) aggregated per chain
        cb_coords = coords_batch.index_select(-2, cb_pair_index.flatten())
        cb_coords = cb_coords.view(coords_batch.shape[0], 2, n_pairs, 3)
        cb_chain_id = pair_chain_index
        cb_rel = cb_coords - com[:, cb_chain_id, :]
        torque_per_pair = torch.cross(cb_rel, grad_per_pair, dim=-1)

        flat_chain_index = cb_chain_id.flatten()
        flat_torque = torque_per_pair.reshape(coords_batch.shape[0], -1, 3)
        chain_torque = torch.zeros(
            (coords_batch.shape[0], n_chains, 3), device=coords.device
        )
        chain_torque.scatter_add_(
            1,
            flat_chain_index[None, :, None].expand(coords_batch.shape[0], -1, 3),
            flat_torque,
        )

        # Approximate angular velocity (per-chain scalar inertia)
        rel_coords = valid_coords - com[:, valid_chain_id, :]
        r_squared = rel_coords.pow(2).sum(dim=-1, keepdim=True)  # [batch, n_valid_atoms, 1]

        # Compute per-chain inertia
        chain_inertia = torch.zeros(
            (coords_batch.shape[0], n_chains, 1), device=coords.device
        )
        chain_inertia.scatter_add_(
            1,
            valid_chain_id[None, :, None].expand(coords_batch.shape[0], -1, 1),
            r_squared,
        )
        inertia = chain_inertia.clamp(min=1e-6)

        omega = chain_torque / inertia

        rotation_weight = parameters.get("rotation_weight", 1.0)
        rotation_cap = parameters.get("rotation_cap", 5.0)
        
        # Max rotation angle per step
        # 0.15 rad ≈ 8.6 degrees per step (increased from 0.05 to prioritize orientation correction)
        max_rotation_angle = parameters.get("max_rotation_angle", 0.15)

        omega_norm = torch.linalg.norm(omega, dim=-1, keepdim=True)
        omega_scale = torch.clamp(rotation_cap / omega_norm.clamp(min=1e-6), max=1.0)
        omega = omega * omega_scale * rotation_weight

        # Additional safety: limit maximum rotation angle per step to prevent flip
        omega_final_norm = torch.linalg.norm(omega, dim=-1, keepdim=True)
        angle_scale = torch.clamp(max_rotation_angle / omega_final_norm.clamp(min=1e-6), max=1.0)
        omega = omega * angle_scale

        # Apply translation + rotation to all atoms in each chain
        grad_atom = torch.zeros_like(coords_batch)
        grad_atom[:] = chain_force[:, atom_chain_id, :]
        # v = ω × r (rotation velocity formula)
        # Note: Previously was r × ω which gives opposite direction
        rot_update = torch.cross(
            omega[:, atom_chain_id, :],
            coords_batch - com[:, atom_chain_id, :],
            dim=-1,
        )
        grad_atom = grad_atom + rot_update
        grad_atom[:, ~atom_pad_mask, :] = 0.0

        return grad_atom if coords.dim() == 3 else grad_atom.squeeze(0)
