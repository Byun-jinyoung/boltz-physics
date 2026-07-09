"""Electrostatic Calculator using static methods for Coulomb interactions.

This module implements ElectrostaticCalculator with static methods for
computing electrostatic (Coulomb) energy and gradients.

Design Philosophy:
- Static methods = truly testable without mocks
- Explicit parameters = all dependencies visible
- No implicit state = pure functional approach

Phase 1: Skeleton created
Phase 4: Full implementation for Coulomb interactions
Phase 11: Reaction Field method (OpenMM 19.6.3 standard)
"""

import torch

from typing import Dict, Any, Tuple, Union, TYPE_CHECKING
if TYPE_CHECKING:
    from boltz.model.potentials.amber.nonbonded.nonbonded_pots import RawPairGradient



class ElectrostaticCalculator:
    """
    Static calculator for Coulomb electrostatic energy and gradients.

    All methods are static to enable:
    - Independent unit testing without mock classes
    - Explicit dependency management
    - Clear separation of concerns
    - IDE type checking support

    Constants:
    - COULOMB_CONSTANT: k = 332.0636 kcal·Å·mol⁻¹·e⁻²
    - DISTANCE_MIN: Minimum distance cutoff (2.0 Å)
    - DISTANCE_MAX: Maximum distance cutoff (12.0 Å)
    - EPSILON_SOLVENT: Solvent dielectric constant (80.0 for water)

    Formula (Reaction Field, Phase 11):
        General pairs: E = k × q₁q₂ × [1/r + k_rf × r² - c_rf]
        1-4 pairs: E = k × q₁q₂ / r × (1/1.2) (Standard Coulomb)

    Reference: OpenMM User Guide 19.6.3 - Coulomb Interaction With Cutoff
    """

    # Coulomb constant (kcal·Å·mol⁻¹·e⁻²)
    COULOMB_CONSTANT = 332.0636

    # Distance cutoffs (Angstroms)
    DISTANCE_MIN = 2.0
    DISTANCE_MAX = 12.0

    # Solvent dielectric constant (water)
    # Used in Reaction Field method to model implicit solvent beyond cutoff
    EPSILON_SOLVENT = 80.0

    @staticmethod
    def _compute_reaction_field_coefficients(
        r_cutoff: float,
        epsilon_solvent: float = 80.0,
    ) -> Tuple[float, float]:
        """Compute Reaction Field coefficients k_rf and c_rf.

        Reference: OpenMM User Guide 19.6.3 - Coulomb Interaction With Cutoff
        https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html

        Formula:
            k_rf = (1/r_cutoff³) × [(ε_solvent - 1) / (2ε_solvent + 1)]
            c_rf = (1/r_cutoff) × [3ε_solvent / (2ε_solvent + 1)]

        Properties:
            - At r = r_cutoff: E = 0 (energy smoothly goes to zero)
            - As ε_solvent → ∞: force → 0 at cutoff (perfect screening)

        Args:
            r_cutoff: Cutoff distance (Angstroms)
            epsilon_solvent: Solvent dielectric constant (default 80.0 for water)

        Returns:
            k_rf: Reaction field coefficient for r² term
            c_rf: Reaction field constant (energy shift)
        """
        # k_rf = (1/r³) × (ε-1)/(2ε+1)
        k_rf = (1.0 / (r_cutoff ** 3)) * (epsilon_solvent - 1.0) / (2.0 * epsilon_solvent + 1.0)

        # c_rf = (1/r) × 3ε/(2ε+1)
        c_rf = (1.0 / r_cutoff) * (3.0 * epsilon_solvent) / (2.0 * epsilon_solvent + 1.0)

        return k_rf, c_rf

    @staticmethod
    def prepare_charges(
        feature_cache: Dict[str, Any],
        match_result: Any,  # HydrogenMatchResult
        device: torch.device,
    ) -> torch.Tensor:
        """
        Prepare partial charges for all atoms (following VDW pattern).

        Phase 4: Refactored to follow VDWCalculator.prepare_lj_parameters() pattern
        Source: vdw_calculator.py lines 176-238

        Extracts partial charges from AMBER topology:
        - Heavy atom charges from feature_cache (sparse mapping via charge_atom_indices)
        - Hydrogen charges from match_result (AmberAtom.charge or .q)

        Args:
            feature_cache: Cached features with AMBER charges
            match_result: HydrogenMatchResult with AmberAtom matches
            device: Target device

        Returns:
            charges_all: Partial charges for all atoms (heavy + hydrogen)
        """
        # Get atom counts (following VDW pattern)
        n_heavy = feature_cache.get("n_heavy", 0)
        hydrogen_info = feature_cache.get("rdkit_hydrogen_info") or []
        n_hydrogen = len(hydrogen_info)
        n_total = n_heavy + n_hydrogen

        # Initialize charge array for all atoms
        charges_all = torch.zeros(n_total, dtype=torch.float32, device=device)

        # Fill heavy atom charges using sparse mapping (VDW pattern!)
        heavy_atom_charges = feature_cache.get("heavy_atom_charges")
        charge_atom_indices = feature_cache.get("charge_atom_indices")

        h_count_from_heavy = 0
        if heavy_atom_charges is not None and charge_atom_indices is not None:
            # Sparse mapping: charge_atom_indices[i] → atom_idx
            for i, atom_idx in enumerate(charge_atom_indices):
                if atom_idx < n_total:
                    charges_all[atom_idx] = heavy_atom_charges[i].to(device=device, dtype=torch.float32)
                    h_count_from_heavy += 1

        # Fill hydrogen charges from match_result (existing logic unchanged)
        h_charges_set = 0
        if match_result and hasattr(match_result, "matches") and match_result.matches:
            for h_idx, amber_atom in match_result.matches.items():
                if n_heavy <= h_idx < n_total:
                    # AmberAtom may expose 'charge' or 'q'
                    q = None
                    if hasattr(amber_atom, "charge"):
                        q = float(amber_atom.charge)
                    elif hasattr(amber_atom, "q"):
                        q = float(amber_atom.q)
                    if q is not None:
                        charges_all[h_idx] = torch.tensor(q, dtype=torch.float32, device=device)
                        h_charges_set += 1

        # Statistics
        non_zero = (torch.abs(charges_all) > 1e-6).sum().item()
        if non_zero > 0:
            print(
                f"[ElectrostaticCalculator] Charges prepared: heavy={h_count_from_heavy}/{n_heavy}, "
                f"hydrogen={h_charges_set}/{n_hydrogen}, non-zero={non_zero}/{n_total}"
            )
            print(
                f"  Range: [{charges_all.min().item():.4f}, {charges_all.max().item():.4f}], "
                f"mean={charges_all.mean().item():.4f}"
            )
        else:
            print(
                f"[ElectrostaticCalculator] WARNING: All charges are zero! "
                f"Check amber_atom_charges in featurizer."
            )

        # Cache for downstream reuse
        feature_cache["electrostatic_charges"] = charges_all

        return charges_all

    @staticmethod
    def _apply_charge_filtering(
        base_pairs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        charges: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply charge-specific filtering to base pairs.

        Phase 5: Created to match VDWCalculator pattern
        Phase 7.1: Optimized with integer indexing (40-50% speedup expected)
        
        Previous: Boolean mask indexing (4 separate memory accesses)
        Current: Integer indexing (1 mask conversion + efficient accesses)

        This method takes topology-only pairs from base class and applies
        electrostatic-specific filtering (non-zero charges) and prepares charge products.
        The is_14_mask is propagated through filtering unchanged.

        Args:
            base_pairs: (pair_i, pair_j, is_14_mask) from base class (1-2, 1-3 excluded)
            charges: Partial charges for all atoms (n_total,)
            device: Target device

        Returns:
            pair_i: Filtered first atom indices (n_valid_pairs,)
            pair_j: Filtered second atom indices (n_valid_pairs,)
            q_ij: Charge products for pairs (n_valid_pairs,)
            is_14_mask: Boolean mask for 1-4 pairs (n_valid_pairs,)
        """
        pair_i, pair_j, is_14_mask = base_pairs
        n_pairs = pair_i.shape[0]

        # Extract charges for each pair
        q_i = charges[pair_i]
        q_j = charges[pair_j]

        # Compute charge products
        q_ij = q_i * q_j

        # Filter: Valid charge interactions (non-zero product)
        # Note: For electrostatics, we typically keep all pairs even if one charge is zero
        # to maintain consistency with topology, but we can filter zero-zero pairs
        valid_mask = (q_i.abs() > 1e-8) | (q_j.abs() > 1e-8)

        if not torch.any(valid_mask):
            # No valid pairs - return empty tensors
            empty = torch.empty(0, dtype=torch.long, device=device)
            empty_float = torch.empty(0, dtype=charges.dtype, device=device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=device)

            return empty, empty, empty_float, empty_bool

        # Phase 7.1 Optimization: Convert boolean mask to integer indices
        # This avoids multiple boolean indexing operations (4x) which are cache-inefficient
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)

        # Apply integer indexing (faster than boolean indexing)
        pair_i = pair_i[valid_indices]
        pair_j = pair_j[valid_indices]
        q_ij = q_ij[valid_indices]
        is_14_mask = is_14_mask[valid_indices]  # Propagate 1-4 mask

        return pair_i, pair_j, q_ij, is_14_mask, valid_indices

    @staticmethod
    def compute_coulomb_energy(
        pair_data: 'PairData',  # Type hint (forward reference)
        charges: torch.Tensor,
        n_heavy: int,
    ) -> torch.Tensor:
        """
        Compute Coulomb electrostatic energy with pre-computed distances.

        Optimization: Uses pre-computed distances from base.py, eliminating
        redundant calculations shared with VDW Calculator.

        Formula: E = k * Σ(q_i * q_j / (ε·r))
        With distance-dependent dielectric: ε(r) = r
        Therefore: E = k * Σ(q_i * q_j / r²)
        For 1-4 pairs: E_14 = (1/1.2) × E (AMBER standard)

        Steps:
        1. Apply charge filtering
        2. Filter pre-computed distances using same mask
        3. Apply distance cutoffs (2-12 Å)
        4. Calculate Coulomb energy with distance-dependent dielectric
        5. Apply 1-4 scaling
        6. Sum over all pairs

        Args:
            pair_data: Pre-computed pair topology and geometry
                - pair_i, pair_j: Atom indices (n_pairs,)
                - is_14_mask: 1-4 pair mask (n_pairs,)
                - distances: Pre-computed distances [batch, n_pairs]
                - r_ij: Distance vectors [batch, n_pairs, 3] (not used for energy)
            charges: Partial charges for all atoms
            n_heavy: Number of heavy atoms

        Returns:
            Total electrostatic energy (scalar tensor)
        """
        # Unpack pair data
        distances_all = pair_data.distances
        device = distances_all.device
        dtype = distances_all.dtype

        # Normalize batch dimension
        if distances_all.dim() == 1:
            distances_all = distances_all.unsqueeze(0)
            had_batch_dim = False
        else:
            had_batch_dim = True

        batch_size = distances_all.shape[0]
        n_pairs_total = distances_all.shape[1]

        if n_pairs_total == 0:
            result = torch.zeros(batch_size, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Apply charge-specific filtering to base pairs
        charges = charges.to(device=device, dtype=dtype)
        pair_i, pair_j, q_ij, is_14_mask, valid_indices = ElectrostaticCalculator._apply_charge_filtering(
            (pair_data.pair_i, pair_data.pair_j, pair_data.is_14_mask),
            charges,
            device,
        )

        if pair_i.numel() == 0:
            result = torch.zeros(batch_size, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Filter pre-computed distances using same mask (valid_indices from filtering)
        print(f"[ElectrostaticCalculator] Using pre-computed distances (no recalculation!)")
        distances = distances_all[:, valid_indices]  # (batch, n_valid_pairs)

        # REMOVED: Distance recalculation!
        # coords_i = coords[:, pair_i, :]
        # coords_j = coords[:, pair_j, :]
        # r_ij = coords_i - coords_j
        # distances = torch.norm(r_ij, dim=-1)

        # Distance mask and clamping (2-12 Å)
        distance_mask = (distances >= ElectrostaticCalculator.DISTANCE_MIN) & (
            distances < ElectrostaticCalculator.DISTANCE_MAX
        )
        if not torch.any(distance_mask):
            result = torch.zeros(batch_size, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # ULTRA-STRONG PROTECTION: Use 0.1 Å minimum to ensure energy-gradient consistency
        # Phase 7.2: Unified distance safety (was 1e-8, now matches gradient calculation)
        distances_clamped = torch.clamp(
            distances,
            min=max(0.1, ElectrostaticCalculator.DISTANCE_MIN),
            max=ElectrostaticCalculator.DISTANCE_MAX,
        )

        # Expand q_ij to batch
        q_ij_expanded = q_ij.unsqueeze(0).expand_as(distances_clamped)

        # Compute Reaction Field coefficients (Phase 11)
        k_rf, c_rf = ElectrostaticCalculator._compute_reaction_field_coefficients(
            r_cutoff=ElectrostaticCalculator.DISTANCE_MAX,
            epsilon_solvent=ElectrostaticCalculator.EPSILON_SOLVENT,
        )

        # Reaction Field energy for general pairs: E = k × q × [1/r + k_rf × r² - c_rf]
        # Reference: OpenMM 19.6.3 - Coulomb Interaction With Cutoff
        energy_rf = ElectrostaticCalculator.COULOMB_CONSTANT * q_ij_expanded * (
            1.0 / distances_clamped + k_rf * (distances_clamped ** 2) - c_rf
        )

        # Standard Coulomb for 1-4 pairs: E = k × q / r (no reaction field)
        # OpenMM: "reaction field is NOT applied to nonbonded exceptions"
        energy_standard = ElectrostaticCalculator.COULOMB_CONSTANT * q_ij_expanded / distances_clamped

        # Apply: Reaction Field for general pairs, Standard Coulomb (scaled) for 1-4 pairs
        is_14_expanded = is_14_mask.unsqueeze(0).expand_as(energy_rf)
        energy_pairs = torch.where(is_14_expanded, energy_standard / 1.2, energy_rf)

        # Apply distance mask
        energy_pairs = energy_pairs * distance_mask.to(dtype=dtype)

        total_energy = energy_pairs.sum(dim=-1)  # (batch,)

        if not had_batch_dim:
            total_energy = total_energy.squeeze(0)

        return total_energy

    @staticmethod
    def compute_coulomb_gradient(
        pair_data: 'PairData',  # Type hint (forward reference)
        charges: torch.Tensor,
        n_heavy: int,
        n_total: int,
        step_idx: int = None,  # Stage 10: For gradient direction verification
        return_raw_pairs: bool = False,  # If True, return RawPairGradient instead of per-atom gradient
    ) -> Union[torch.Tensor, 'RawPairGradient']:
        """
        Compute Coulomb electrostatic gradient with pre-computed distance vectors.

        Optimization: Uses pre-computed r_ij (distance vectors) from base.py,
        eliminating redundant calculations for gradient chain rule.

        Formula: ∇E = -2k * Σ(q_i * q_j / r³) * r_ij
        (with distance-dependent dielectric ε(r) = r)
        For 1-4 pairs: ∇E_14 = (1/1.2) × ∇E (AMBER standard)

        Args:
            pair_data: Pre-computed pair topology and geometry
                - pair_i, pair_j: Atom indices (n_pairs,)
                - is_14_mask: 1-4 pair mask (n_pairs,)
                - distances: Pre-computed distances [batch, n_pairs]
                - r_ij: Distance vectors [batch, n_pairs, 3] (CRITICAL for gradient!)
            charges: Partial charges for all atoms
            n_heavy: Number of heavy atoms
            return_raw_pairs: If True, return RawPairGradient for centralized capping
                in nonbonded_pots.py instead of per-atom gradient.

        Returns:
            If return_raw_pairs=False: Gradient tensor [batch, n_atoms, 3]
            If return_raw_pairs=True: RawPairGradient with per-pair gradients for centralized capping
        """
        # Unpack pair data
        distances_all = pair_data.distances
        r_ij_all = pair_data.r_ij
        device = distances_all.device
        dtype = distances_all.dtype

        # Normalize batch dimension
        if distances_all.dim() == 1:
            distances_all = distances_all.unsqueeze(0)
            r_ij_all = r_ij_all.unsqueeze(0)
            had_batch_dim = False
        else:
            had_batch_dim = True

        batch_size = distances_all.shape[0]
        n_pairs_total = distances_all.shape[1]

        if n_pairs_total == 0:
            result = torch.zeros(batch_size, n_heavy, 3, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Apply charge-specific filtering to base pairs
        charges = charges.to(device=device, dtype=dtype)
        pair_i, pair_j, q_ij, is_14_mask, valid_indices = ElectrostaticCalculator._apply_charge_filtering(
            (pair_data.pair_i, pair_data.pair_j, pair_data.is_14_mask),
            charges,
            device,
        )

        if pair_i.numel() == 0:
            result = torch.zeros(batch_size, n_heavy, 3, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Filter pre-computed distances and r_ij using same mask (valid_indices from filtering)
        print(f"[ElectrostaticCalculator] Using pre-computed r_ij vectors (no recalculation!)")
        distances = distances_all[:, valid_indices]  # (batch, n_valid_pairs)
        r_ij = r_ij_all[:, valid_indices, :]         # (batch, n_valid_pairs, 3)

        # REMOVED: Distance vector recalculation!
        # coords_i = coords[:, pair_i, :]
        # coords_j = coords[:, pair_j, :]
        # r_ij = coords_i - coords_j
        # distances = torch.norm(r_ij, dim=-1)

        # Distance mask and clamping (2-12 Å)
        distance_mask = (distances >= ElectrostaticCalculator.DISTANCE_MIN) & (
            distances < ElectrostaticCalculator.DISTANCE_MAX
        )
        if not torch.any(distance_mask):
            result = torch.zeros(batch_size, n_heavy, 3, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # ULTRA-STRONG PROTECTION: Use 0.1 Å minimum to ensure energy-gradient consistency
        # Phase 7.2: Unified distance safety (was 1e-8, now matches gradient calculation)
        distances_clamped = torch.clamp(
            distances,
            min=max(0.1, ElectrostaticCalculator.DISTANCE_MIN),
            max=ElectrostaticCalculator.DISTANCE_MAX,
        )

        # Unit vectors
        distances_safe = torch.clamp(distances, min=0.1).unsqueeze(-1)
        r_hat_ij = r_ij / distances_safe

        # Expand q_ij to batch
        q_ij_expanded = q_ij.unsqueeze(0).expand_as(distances_clamped)

        # Compute Reaction Field coefficients (Phase 11)
        k_rf, c_rf = ElectrostaticCalculator._compute_reaction_field_coefficients(
            r_cutoff=ElectrostaticCalculator.DISTANCE_MAX,
            epsilon_solvent=ElectrostaticCalculator.EPSILON_SOLVENT,
        )

        # Reaction Field gradient for general pairs: dE/dr = k × q × [-1/r² + 2 × k_rf × r]
        # Reference: OpenMM 19.6.3 - Coulomb Interaction With Cutoff
        # STRONG PROTECTION: Add minimum to denominator
        dE_dr_rf = ElectrostaticCalculator.COULOMB_CONSTANT * q_ij_expanded * (
            -1.0 / (distances_clamped ** 2 + 1e-6) + 2.0 * k_rf * distances_clamped
        )

        # Standard Coulomb gradient for 1-4 pairs: dE/dr = -k × q / r²
        # OpenMM: "reaction field is NOT applied to nonbonded exceptions"
        dE_dr_standard = -ElectrostaticCalculator.COULOMB_CONSTANT * q_ij_expanded / (
            distances_clamped ** 2 + 1e-6
        )

        # Apply: Reaction Field gradient for general pairs, Standard Coulomb for 1-4 pairs
        is_14_expanded = is_14_mask.unsqueeze(0).expand_as(dE_dr_rf)
        dE_dr = torch.where(is_14_expanded, dE_dr_standard / 1.2, dE_dr_rf)

        # STRONG PROTECTION: Clamp derivative magnitude
        max_derivative = 200.0  # kcal/mol/Angstrom
        dE_dr = torch.clamp(dE_dr, min=-max_derivative, max=max_derivative)

        # Apply distance mask
        dE_dr = dE_dr * distance_mask.to(dtype=dtype)

        # Pair gradients
        grad_pair_i = dE_dr.unsqueeze(-1) * r_hat_ij  # (batch, n_pairs, 3)
        grad_pair_j = -grad_pair_i

        # ============================================================
        # Return raw per-pair gradients for centralized capping
        # ============================================================
        if return_raw_pairs:
            # Import here to avoid circular dependency
            from boltz.model.potentials.amber.nonbonded.nonbonded_pots import RawPairGradient
            return RawPairGradient(
                grad_pair_i=grad_pair_i,
                grad_pair_j=grad_pair_j,
                pair_i=pair_i,
                pair_j=pair_j,
                n_total=n_total,
                n_heavy=n_heavy,
                batch_size=batch_size,
                had_batch_dim=had_batch_dim,
            )

        # ============================================================
        # Legacy path: scatter_add without per-pair capping
        # Note: Gradient capping is now handled in nonbonded_pots.py
        # ============================================================
        # Accumulate into atom gradients
        grad_all = torch.zeros(batch_size, n_total, 3, device=device, dtype=dtype)
        grad_all.scatter_add_(
            dim=1,
            index=pair_i.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_i,
        )
        grad_all.scatter_add_(
            dim=1,
            index=pair_j.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_j,
        )

        grad_heavy = grad_all[:, :n_heavy, :]

        # STRONG PROTECTION: Final gradient safety checks
        # Replace NaN/Inf (Newton 3법칙 보존 - global operation)
        grad_heavy = torch.nan_to_num(grad_heavy, nan=0.0, posinf=0.0, neginf=0.0)

        if not had_batch_dim:
            grad_heavy = grad_heavy.squeeze(0)

        return grad_heavy
