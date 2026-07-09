"""Group COM distance potential for FK-steering.

Computes flat-bottom harmonic restraints on distances between centers of mass
(COM) of user-defined atom groups.

Overrides compute/compute_gradient instead of relying on the base class
com_args mechanism, which has two known bugs:
    1. scatter_reduce("mean") with include_self=True includes initial zero
       in the denominator, biasing COM toward origin by 1/(N+1).
    2. Missing 1/N factor in COM→atom gradient broadcast: each atom receives
       dE/dCOM instead of dE/dCOM * (1/N).

Multi-group membership:
    An atom can belong to multiple groups across different constraints.
    Feature arrays (atom_indices, group_ids) store sparse (atom, group) pairs,
    allowing duplicates. COM computation gathers coordinates per pair, and
    gradient broadcast sums contributions from all groups an atom belongs to:
        dE/dx_i = sum_g [ dE/dCOM_g * (1/N_g) ]   for all groups g containing atom i
"""

import os

import torch

_GROUP_COM_DEBUG = os.environ.get("GROUP_COM_DEBUG", "").lower() == "true"
_GROUP_COM_PROPAGATE = os.environ.get("GROUP_COM_PROPAGATE", "").lower()
# "entity" → redistribute ligand group gradient to entire entity/chain
# "" → default behavior (gradient only on steered atoms)

_NONPOLYMER_MOL_TYPE = 3  # from boltz.data.const: chain_type_ids["NONPOLYMER"]

from boltz.model.potentials.amber.energy_func import FlatBottomHarmonicPotential
from boltz.model.potentials.potentials import DistancePotential


class GroupCOMDistancePotential(FlatBottomHarmonicPotential, DistancePotential):
    """Flat-bottom harmonic potential on distances between group COMs.

    Supports arbitrary atom grouping defined via YAML constraints.
    Atoms may belong to multiple groups simultaneously (multi-group membership).
    Overrides compute/compute_gradient with correct COM handling.

    MRO: GroupCOMDistancePotential -> FlatBottomHarmonicPotential -> DistancePotential -> Potential
        - compute_function from FlatBottomHarmonicPotential
        - compute_variable from DistancePotential
        - compute / compute_gradient overridden here

    Feature keys consumed (with [0] batch indexing):
        group_com_atom_index:   [K] global atom indices (may have duplicates)
        group_com_group_id:     [K] group IDs (0..2M-1), paired with atom_index
        group_com_pair_index:   [2, M] group ID pairs for distance computation
        group_com_lower_bounds: [M] lower bounds in Angstroms
        group_com_upper_bounds: [M] upper bounds in Angstroms
        group_com_weights:      [M] constraint weights
        atom_pad_mask:          [n_all_atoms] boolean padding mask (standard)
    """

    def __init__(self, parameters=None):
        super().__init__(parameters)

    def compute_args(self, feats, parameters):
        """Build arguments for group COM distance computation.

        Returns
        -------
        tuple
            (pair_index, (k, lower, upper), com_args, None, None)
            where com_args = (valid_atom_indices, valid_group_ids, n_groups, n_all_atoms)
        """
        # Check if group distance features exist
        if "group_com_pair_index" not in feats:
            device = next(iter(feats.values())).device if feats else "cpu"
            return (
                torch.empty((2, 0), device=device, dtype=torch.long),
                (
                    torch.empty(0, device=device),
                    torch.empty(0, device=device),
                    torch.empty(0, device=device),
                ),
                None,
                None,
                None,
            )

        atom_indices = feats["group_com_atom_index"][0]  # [K] (may have duplicates)
        group_ids = feats["group_com_group_id"][0]  # [K]
        pair_index = feats["group_com_pair_index"][0]  # [2, M]
        lower = feats["group_com_lower_bounds"][0]  # [M]
        upper = feats["group_com_upper_bounds"][0]  # [M]
        weights = feats["group_com_weights"][0]  # [M]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()  # [n_all_atoms]

        device = pair_index.device
        n_all_atoms = atom_pad_mask.shape[0]

        # Handle empty constraints
        if pair_index.shape[1] == 0:
            return (
                torch.empty((2, 0), device=device, dtype=torch.long),
                (
                    torch.empty(0, device=device),
                    torch.empty(0, device=device),
                    torch.empty(0, device=device),
                ),
                None,
                None,
                None,
            )

        # Filter out padded atoms from (atom, group) pairs
        valid_mask = atom_pad_mask[atom_indices]
        valid_atom_indices = atom_indices[valid_mask]
        valid_group_ids = group_ids[valid_mask]

        n_groups = pair_index.max().item() + 1

        # Force constants
        k = weights * parameters.get("base_force_constant", 1.0)

        com_args = (valid_atom_indices, valid_group_ids, n_groups, n_all_atoms)

        return pair_index, (k, lower, upper), com_args, None, None

    def _atom_coords_to_com(self, coords, atom_indices, group_ids, n_groups):
        """Aggregate atom coordinates to group COM coordinates.

        Supports multi-group membership: the same atom can appear in multiple
        (atom_indices, group_ids) pairs with different group IDs.

        Parameters
        ----------
        coords : Tensor [..., n_all_atoms, 3]
        atom_indices : Tensor [K] valid atom indices
        group_ids : Tensor [K] corresponding group IDs
        n_groups : int number of groups

        Returns
        -------
        com_coords : Tensor [..., n_groups, 3]
        group_counts : Tensor [n_groups] number of atoms per group
        """
        # Gather coordinates for each (atom, group) pair
        grouped_coords = coords[..., atom_indices, :]  # [..., K, 3]

        # Compute per-group COM via scatter_reduce mean
        com_coords = torch.zeros(
            (*grouped_coords.shape[:-2], n_groups, 3),
            device=coords.device,
        ).scatter_reduce(
            -2,
            group_ids.unsqueeze(-1).expand_as(grouped_coords),
            grouped_coords,
            "mean",
            include_self=False,
        )

        # Count atoms per group for gradient 1/N correction
        group_counts = torch.zeros(n_groups, device=coords.device, dtype=torch.long)
        group_counts.scatter_add_(0, group_ids, torch.ones_like(group_ids, dtype=torch.long))

        return com_coords, group_counts

    def _propagate_to_entity(
        self, grad_atom, grad_com, group_counts, n_groups,
        atom_indices, group_ids, feats, parameters,
    ):
        """Redistribute ligand group gradients to entire entity/chain.

        For NONPOLYMER (ligand) groups, replaces per-group-atom gradient with
        uniform gradient across all atoms in the same chain. This preserves
        total gradient force while preventing bond distortion.

        For protein/DNA/RNA groups, gradient is left unchanged.

        Parameters
        ----------
        grad_atom : Tensor [..., n_all_atoms, 3]  current per-atom gradient
        grad_com : Tensor [..., n_groups, 3]       per-group COM gradient
        group_counts : Tensor [n_groups]           atoms per group
        n_groups : int
        atom_indices : Tensor [K]                  global atom indices in groups
        group_ids : Tensor [K]                     group IDs
        feats : dict                               feature dictionary
        parameters : dict

        Returns
        -------
        grad_atom : Tensor [..., n_all_atoms, 3]  modified gradient
        """
        # Get per-atom chain ID and mol_type from token features
        # Pattern from potentials.py:862
        atom_to_token = feats["atom_to_token"][0].float()  # [n_atoms, n_tokens]
        token_asym_id = feats["asym_id"][0].float()  # [n_tokens]
        token_mol_type = feats["mol_type"][0].float()  # [n_tokens]

        # atom_to_token may be 1D (index) or 2D (one-hot)
        if atom_to_token.dim() == 1:
            atom_chain_id = token_asym_id[atom_to_token.long()].long()
            atom_mol_type = token_mol_type[atom_to_token.long()].long()
        else:
            atom_chain_id = torch.matmul(
                atom_to_token, token_asym_id.unsqueeze(-1)
            ).squeeze(-1).long()  # [n_atoms]
            atom_mol_type = torch.matmul(
                atom_to_token, token_mol_type.unsqueeze(-1)
            ).squeeze(-1).long()  # [n_atoms]

        atom_pad_mask = feats["atom_pad_mask"][0].bool()
        propagated = False

        for g in range(n_groups):
            # Find atoms in this group
            group_mask = (group_ids == g)
            if not group_mask.any():
                continue
            group_atom_idx = atom_indices[group_mask]

            # Check mol_type of first atom in group
            first_atom = group_atom_idx[0]
            mol_type = atom_mol_type[first_atom].item()

            if mol_type != _NONPOLYMER_MOL_TYPE:
                # Protein/DNA/RNA: zero out gradient to prevent backbone distortion.
                # Constraint steers ligand toward protein target, not the reverse.
                # Undo the scatter_add contribution (line 324) for this group's atoms.
                n_g = group_counts[g].float().clamp(min=1.0)
                for idx in group_atom_idx:
                    grad_atom[..., idx, :] -= grad_com[..., g, :] / n_g
                continue

            # Find all valid atoms in the same chain
            chain_id = atom_chain_id[first_atom]
            chain_mask = (atom_chain_id == chain_id) & atom_pad_mask
            chain_atom_idx = torch.where(chain_mask)[0]
            n_chain = chain_atom_idx.shape[0]

            if n_chain == 0:
                continue

            # Remove original per-atom gradient for this group's atoms
            # (they were added by scatter_add above)
            n_g = group_counts[g].float().clamp(min=1.0)
            for idx in group_atom_idx:
                grad_atom[..., idx, :] -= grad_com[..., g, :] / n_g

            # Redistribute to all chain atoms uniformly
            chain_grad = grad_com[..., g, :] / n_chain  # [..., 3]
            grad_atom[..., chain_atom_idx, :] += chain_grad.unsqueeze(-2)

            propagated = True

        if propagated and _GROUP_COM_DEBUG:
            step_idx = parameters.get("step_idx", -1)
            guidance_step = parameters.get("guidance_step", -1)
            if guidance_step == 0 and step_idx % 10 == 0:
                grad_norms = torch.norm(grad_atom, dim=-1)
                nonzero = (grad_norms > 1e-10).sum().item()
                print(
                    f"  [PROPAGATE] entity mode: "
                    f"non-zero atoms after propagation: {nonzero}"
                )

        return grad_atom

    def compute(self, coords, feats, parameters):
        """Compute energy with correct COM aggregation."""
        index, args, com_args, _, _ = self.compute_args(feats, parameters)
        if index.shape[1] == 0:
            return torch.zeros(coords.shape[:-2], device=coords.device)

        atom_indices, group_ids, n_groups, n_all_atoms = com_args
        com_coords, _ = self._atom_coords_to_com(coords, atom_indices, group_ids, n_groups)

        value = self.compute_variable(com_coords, index, compute_gradient=False)
        energy = self.compute_function(value, *args, compute_derivative=False)
        return energy.sum(dim=tuple(range(1, energy.dim())))

    def compute_gradient(self, coords, feats, parameters):
        """Compute gradient with correct COM→atom chain rule.

        Handles multi-group membership: if atom i belongs to groups A and B,
            dE/dx_i = dE/dCOM_A * (1/N_A) + dE/dCOM_B * (1/N_B)
        """
        self._steering_call_count += 1

        index, args, com_args, _, _ = self.compute_args(feats, parameters)
        if index.shape[1] == 0:
            return torch.zeros_like(coords)

        atom_indices, group_ids, n_groups, n_all_atoms = com_args
        com_coords, group_counts = self._atom_coords_to_com(
            coords, atom_indices, group_ids, n_groups
        )

        # Compute in COM space
        value, grad_value = self.compute_variable(
            com_coords, index, compute_gradient=True,
        )
        energy, dEnergy = self.compute_function(
            value, *args, compute_derivative=True,
        )

        # Gradient accumulation in COM space
        prod = dEnergy.tile(grad_value.shape[-3]).unsqueeze(
            -1
        ) * grad_value.flatten(start_dim=-3, end_dim=-2)
        if prod.dim() > 3:
            prod = prod.sum(dim=list(range(1, prod.dim() - 2)))
        grad_com = torch.zeros_like(com_coords).scatter_reduce(
            -2,
            index.flatten(start_dim=0, end_dim=1)
            .unsqueeze(-1)
            .expand((*com_coords.shape[:-2], -1, 3)),
            prod,
            "sum",
        )

        # Broadcast COM gradient to atoms with 1/N correction
        # For each (atom, group) pair: contribution = grad_com[group] / N_group
        counts_float = group_counts.float().clamp(min=1.0)
        grad_per_pair = (
            grad_com[..., group_ids, :]
            / counts_float[group_ids].unsqueeze(-1)
        )  # [..., K, 3]

        # Accumulate to full atom space via scatter_add
        # Atoms in multiple groups receive summed gradient contributions
        grad_atom = torch.zeros_like(coords)
        idx_expanded = atom_indices.unsqueeze(-1).expand_as(grad_per_pair)
        grad_atom.scatter_add_(-2, idx_expanded, grad_per_pair)

        # ── Entity propagation for ligand groups ──────────────────────
        # When GROUP_COM_PROPAGATE=entity, redistribute gradient for
        # NONPOLYMER (ligand) groups to all atoms in the same chain.
        # This prevents bond distortion by ensuring all ligand atoms
        # move together (rigid translation) instead of only steered atoms.
        if _GROUP_COM_PROPAGATE == "entity":
            grad_atom = self._propagate_to_entity(
                grad_atom, grad_com, group_counts, n_groups,
                atom_indices, group_ids, feats, parameters,
            )

        # Diagnostic logging (enabled by GROUP_COM_DEBUG=true)
        if _GROUP_COM_DEBUG:
            step_idx = parameters.get("step_idx", -1)
            guidance_step = parameters.get("guidance_step", -1)
            if guidance_step == 0 and step_idx % 10 == 0:
                k, lower, upper = args
                n_constraints = index.shape[1]
                n_samples = value.shape[0] if value.dim() >= 2 else 1
                # Use first sample for per-constraint report
                dists_s0 = value[0] if value.dim() >= 2 else value
                energies_s0 = energy[0] if energy.dim() >= 2 else energy
                print(f"\n[GroupCOM-DIAG] step={step_idx}, σ={parameters.get('sigma', -1):.2f}Å, samples={n_samples}")
                print(f"  constraints: {n_constraints}")
                for ci in range(n_constraints):
                    g1_id, g2_id = index[0, ci].item(), index[1, ci].item()
                    n1 = group_counts[g1_id].item()
                    n2 = group_counts[g2_id].item()
                    d = dists_s0[ci].item()
                    lo = lower[ci].item() if lower.dim() > 0 else lower.item()
                    hi = upper[ci].item() if upper.dim() > 0 else upper.item()
                    e = energies_s0[ci].item()
                    violated = "VIOLATED" if e > 1e-6 else "ok"
                    com1 = com_coords[0, g1_id]
                    com2 = com_coords[0, g2_id]
                    print(
                        f"  [{ci}] g{g1_id}({n1}atoms) ↔ g{g2_id}({n2}atoms): "
                        f"dist={d:.3f}Å, bounds=[{lo:.1f},{hi:.1f}], "
                        f"E={e:.4f}, {violated}"
                    )
                    print(
                        f"       COM1=({com1[0]:.1f},{com1[1]:.1f},{com1[2]:.1f}), "
                        f"COM2=({com2[0]:.1f},{com2[1]:.1f},{com2[2]:.1f})"
                    )
                    # Show cross-sample distance range
                    if n_samples > 1:
                        all_d = value[:, ci] if value.dim() >= 2 else value
                        print(
                            f"       dist range across samples: "
                            f"[{all_d.min().item():.3f}, {all_d.max().item():.3f}]"
                        )
                # Aggregate gradient stats
                grad_norms = torch.norm(grad_atom, dim=-1)
                nonzero = (grad_norms > 1e-10).sum().item()
                total = grad_norms.numel()
                print(
                    f"  gradient: ||∇||_max={grad_norms.max().item():.6f}, "
                    f"||∇||_mean={grad_norms.mean().item():.6f}, "
                    f"non-zero={nonzero}/{total}"
                )

        return grad_atom
