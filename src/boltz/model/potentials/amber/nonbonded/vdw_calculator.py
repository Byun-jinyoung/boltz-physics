"""VDW Calculator using static methods for Lennard-Jones interactions.

This module implements VDWCalculator with static methods for computing
VDW (Lennard-Jones) energy and gradients.

Design Philosophy:
- Static methods = truly testable without mocks
- Explicit parameters = all dependencies visible
- No implicit state = pure functional approach
- VDW-specific filtering = Calculator's responsibility
"""

import torch
from typing import Dict, Any, Tuple, Optional, List, Union, TYPE_CHECKING
from rdkit import Chem

if TYPE_CHECKING:
    from boltz.model.potentials.amber.nonbonded.nonbonded_pots import RawPairGradient


class VDWCalculator:
    """
    Static calculator for Lennard-Jones VDW energy and gradients.

    Constants:
    - DISTANCE_MIN: Minimum distance cutoff (2.0 Å)
    - DISTANCE_MAX: Maximum distance cutoff (12.0 Å)
    - ENERGY_CAP: Per-pair energy cap to prevent explosions (100.0 kcal/mol)
    """

    # Distance cutoffs (Angstroms)
    DISTANCE_MIN = 2.0
    DISTANCE_MAX = 12.0

    # Energy cap per pair (kcal/mol)
    ENERGY_CAP = 100.0

    # ========================================
    # VDW-Specific Helper Methods
    # ========================================

    @staticmethod
    def _lj_potential(
        distances: torch.Tensor,
        sigma: torch.Tensor,
        epsilon: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Lennard-Jones potential energy (AMBER form).

        Formula: E = ε[(R_min/r)^12 - 2(R_min/r)^6]

        Note: The 'sigma' parameter holds AMBER R_min values (= 2 × R*),
        NOT the standard LJ σ. R_min is the equilibrium distance where
        dE/dr = 0 and E = -ε.

        Args:
            distances: Pairwise distances [batch, n_pairs]
            sigma: AMBER R_min values for pairs [n_pairs]
            epsilon: LJ well depths for pairs [n_pairs]

        Returns:
            Energy values [batch, n_pairs]
        """
        # Use 0.1 Å minimum distance to ensure energy-gradient consistency
        distances_safe = torch.clamp(distances, min=0.1)
        ratio = torch.clamp(sigma / distances_safe, max=1e6)  # R_min/r
        ratio6 = ratio.pow(6)
        ratio12 = ratio6 * ratio6

        energy = epsilon * (ratio12 - 2.0 * ratio6)

        return energy

    @staticmethod
    def _lj_potential_derivative(
        distances: torch.Tensor,
        sigma: torch.Tensor,
        epsilon: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Lennard-Jones potential energy and derivative (AMBER form).

        Formula:
            E = ε[(R_min/r)^12 - 2(R_min/r)^6]
            dE/dr = 12ε/r × [(R_min/r)^6 - (R_min/r)^12]

        Note: The 'sigma' parameter holds AMBER R_min values (= 2 × R*),
        NOT the standard LJ σ. R_min is the equilibrium distance where
        dE/dr = 0 and E = -ε.

        Args:
            distances: Pairwise distances [batch, n_pairs]
            sigma: AMBER R_min values for pairs [n_pairs]
            epsilon: LJ well depths for pairs [n_pairs]

        Returns:
            energy: Energy values [batch, n_pairs]
            derivative: Energy derivatives dE/dr [batch, n_pairs]
        """
        # Use 0.1 Å minimum distance to ensure energy-gradient consistency
        distances_safe = torch.clamp(distances, min=0.1)
        ratio = torch.clamp(sigma / distances_safe, max=1e6)  # R_min/r
        ratio6 = ratio.pow(6)
        ratio12 = ratio6 * ratio6

        energy = epsilon * (ratio12 - 2.0 * ratio6)
        derivative = 12.0 * epsilon * (ratio6 - ratio12) / distances_safe

        return energy, derivative

    @staticmethod
    def _switching_function(
        distances: torch.Tensor,
        r_switch: float,
        r_cutoff: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute OpenMM-style switching function S(r) and derivative dS/dr.

        Formula: S(x) = 1 - 6x^5 + 15x^4 - 10x^3
        where x = (r - r_switch) / (r_cutoff - r_switch)

        Properties:
            - S(r_switch) = 1, S(r_cutoff) = 0
            - dS/dr = 0 at both endpoints (smooth transition)
            - Continuous first and second derivatives

        Reference:
            OpenMM User Guide - Lennard-Jones Interaction
            https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html

        Args:
            distances: Pairwise distances [batch, n_pairs]
            r_switch: Distance where switching begins (Angstroms)
            r_cutoff: Distance where potential goes to zero (Angstroms)

        Returns:
            S: Switching function values [batch, n_pairs], range [0, 1]
            dS_dr: Derivative dS/dr [batch, n_pairs]
        """
        # Compute scaled distance x = (r - r_switch) / (r_cutoff - r_switch)
        delta = r_cutoff - r_switch
        x = (distances - r_switch) / delta
        x = torch.clamp(x, min=0.0, max=1.0)  # Enforce [0, 1] range

        # Compute powers efficiently
        x2 = x * x
        x3 = x2 * x
        x4 = x3 * x
        x5 = x4 * x

        # S(x) = 1 - 6x^5 + 15x^4 - 10x^3
        S = 1.0 - 6.0 * x5 + 15.0 * x4 - 10.0 * x3

        # dS/dx = -30x^4 + 60x^3 - 30x^2
        # dS/dr = dS/dx / delta
        dS_dx = -30.0 * x4 + 60.0 * x3 - 30.0 * x2
        dS_dr = dS_dx / delta

        return S, dS_dr

    @staticmethod
    def _apply_vdw_filtering(
        base_pairs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        sigma_all: torch.Tensor,
        epsilon_all: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply VDW-specific parameter filtering to base pairs.

        This method takes topology-only pairs from base class and applies
        VDW-specific filtering (sigma > 0, epsilon > 0) and combining rules.
        The is_14_mask is propagated through filtering unchanged.
        Uses integer indexing for better performance.

        Args:
            base_pairs: (pair_i, pair_j, is_14_mask) from base class (1-2, 1-3 excluded)
            sigma_all: AMBER R_min values (= 2 × R*) for all atoms (n_total,)
            epsilon_all: LJ well depths for all atoms (n_total,)
            device: Target device

        Returns:
            pair_i: Filtered first atom indices (n_valid_pairs,)
            pair_j: Filtered second atom indices (n_valid_pairs,)
            sigma_ij: Combined sigma for pairs (n_valid_pairs,)
            epsilon_ij: Combined epsilon for pairs (n_valid_pairs,)
            is_14_mask: Boolean mask for 1-4 pairs (n_valid_pairs,)
        """
        pair_i, pair_j, is_14_mask = base_pairs
        n_pairs = pair_i.shape[0]

        # Extract VDW parameters for each pair
        sigma_i = sigma_all[pair_i]
        sigma_j = sigma_all[pair_j]
        epsilon_i = epsilon_all[pair_i]
        epsilon_j = epsilon_all[pair_j]

        # Filter: Valid VDW parameters (must be > 0)
        valid_sigma = (sigma_i > 0) & (sigma_j > 0)
        valid_epsilon = (epsilon_i > 0) & (epsilon_j > 0)

        # Combine filters
        valid_mask = valid_sigma & valid_epsilon

        if not torch.any(valid_mask):
            # No valid pairs - return empty tensors
            empty = torch.empty(0, dtype=torch.long, device=device)
            empty_float = torch.empty(0, dtype=sigma_all.dtype, device=device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=device)

            return empty, empty, empty_float, empty_float, empty_bool

        # Convert boolean mask to integer indices for efficient filtering
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)

        # Apply integer indexing (faster than boolean indexing)
        pair_i = pair_i[valid_indices]
        pair_j = pair_j[valid_indices]
        sigma_i = sigma_i[valid_indices]
        sigma_j = sigma_j[valid_indices]
        epsilon_i = epsilon_i[valid_indices]
        epsilon_j = epsilon_j[valid_indices]
        is_14_mask = is_14_mask[valid_indices]  # Propagate 1-4 mask

        # Apply Lorentz-Berthelot combining rules
        sigma_ij = 0.5 * (sigma_i + sigma_j)       # Arithmetic mean
        epsilon_ij = torch.sqrt(epsilon_i * epsilon_j)  # Geometric mean

        return pair_i, pair_j, sigma_ij, epsilon_ij, is_14_mask

    # ========================================
    # Core API Methods
    # ========================================

    @staticmethod
    def prepare_lj_parameters(
        feature_cache: Dict[str, Any],
        match_result: Any,  # HydrogenMatchResult
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare Lennard-Jones parameters (R_min, epsilon) for all atoms.

        Extracts VDW parameters from AMBER topology:
        - sigma_all: AMBER R_min values (= 2 × R*) for all atoms (heavy + hydrogen).
          Despite the name 'sigma', this holds the equilibrium distance R_min,
          used directly in the AMBER LJ form: E = ε[(R_min/r)^12 - 2(R_min/r)^6].
        - epsilon_all: LJ well depths for all atoms

        Args:
            feature_cache: Cached features with AMBER parameters
            match_result: HydrogenMatchResult with AmberAtom matches
            device: Target device

        Returns:
            (sigma_all, epsilon_all): VDW parameters for all atoms
        """
        # Get hydrogen info to determine total atom count
        hydrogen_info: Optional[List] = feature_cache.get("rdkit_hydrogen_info")
        hydrogen_info = hydrogen_info or []
        n_hydrogen = len(hydrogen_info)

        n_heavy = feature_cache.get("n_heavy")
        n_total = n_heavy + n_hydrogen

        # Initialize VDW arrays for all atoms (heavy + hydrogen)
        sigma_all = torch.zeros(n_total, dtype=torch.float32, device=device)
        epsilon_all = torch.zeros(n_total, dtype=torch.float32, device=device)

        # Fill heavy atoms VDW using atom_indices mapping
        vdw_radii = feature_cache.get("vdw_radii")
        vdw_epsilon = feature_cache.get("vdw_epsilon")
        atom_indices = feature_cache.get("atom_indices")

        print(f"[VDWCalculator] prepare_lj_parameters called")
        print(f"  n_heavy={n_heavy}, n_hydrogen={n_hydrogen}, n_total={n_total}")
        print(f"  vdw_radii: {vdw_radii.shape if vdw_radii is not None else 'None'}")
        print(f"  vdw_epsilon: {vdw_epsilon.shape if vdw_epsilon is not None else 'None'}")
        print(f"  atom_indices: {atom_indices.shape if atom_indices is not None else 'None'}")

        filled_count = 0
        if vdw_radii is not None and vdw_epsilon is not None and atom_indices is not None:
            # atom_indices maps VDW array position to atom index
            for i, atom_idx in enumerate(atom_indices):
                if atom_idx < n_total:
                    sigma_all[atom_idx] = (vdw_radii[i] * 2.0).to(device=device, dtype=torch.float32)
                    epsilon_all[atom_idx] = vdw_epsilon[i].to(device=device, dtype=torch.float32)
                    filled_count += 1
            print(f"  Filled {filled_count} heavy atom VDW parameters")

        # Fill matched hydrogens VDW directly from AmberAtom objects
        # This handles sparse matching correctly (same logic as export_structure_to_pdb)
        hydrogen_filled = 0
        if match_result and match_result.matches: # match_result.get("matches")
            for h_idx, amber_atom in match_result.matches.items():
                if n_heavy <= h_idx < n_total:
                    # amber_atom should have r_vdw and epsilon attributes
                    sigma_all[h_idx] = 2.0 * amber_atom.r_vdw
                    epsilon_all[h_idx] = amber_atom.epsilon
                    hydrogen_filled += 1
        print(f"  Filled {hydrogen_filled} hydrogen VDW parameters")

        # Count non-zero params
        nonzero_sigma = (sigma_all != 0).sum().item()
        nonzero_epsilon = (epsilon_all != 0).sum().item()
        print(f"  Final: {nonzero_sigma} non-zero sigma, {nonzero_epsilon} non-zero epsilon")

        # Cache for future use
        feature_cache["lj_sigma"] = sigma_all
        feature_cache["lj_epsilon"] = epsilon_all

        return sigma_all, epsilon_all

    @staticmethod
    def compute_lj_energy(
        pair_data: 'PairData',  # Type hint (forward reference to avoid circular import)
        sigma_all: torch.Tensor,
        epsilon_all: torch.Tensor,
        cutoff_min: float = 1.0,
        cutoff_max: float = 12.0,
        max_energy_per_pair: float = 100.0,
        r_switch: float = 10.0,
        use_switching: bool = True,
    ) -> torch.Tensor:
        """
        Compute Lennard-Jones energy with pre-computed distances.

        Optimization: Distances are pre-computed in base.py, eliminating redundant
        distance calculations between VDW and Electrostatic calculators.

        Formula: E = ε[(R_min/r)^12 - 2(R_min/r)^6]  (AMBER form)
                 E_14 = 0.5 × E (for 1-4 pairs, AMBER standard)
                 E_switched = E × S(r) (smooth cutoff in transition region)

        Steps:
        1. Apply VDW-specific parameter filtering (sigma > 0, epsilon > 0)
        2. Filter pre-computed distances using same mask
        3. Apply distance cutoffs (cutoff_min to cutoff_max Å)
        4. Compute LJ energy with per-pair capping
        5. Apply 1-4 scaling
        6. Apply switching function (smooth cutoff) or hard cutoff

        Args:
            pair_data: Pre-computed pair topology and geometry
                - pair_i, pair_j: Atom indices (n_pairs,)
                - is_14_mask: 1-4 pair mask (n_pairs,)
                - distances: Pre-computed distances [batch, n_pairs]
                - r_ij: Distance vectors [batch, n_pairs, 3] (not used for energy)
            sigma_all: AMBER R_min values (= 2 × R*) for all atoms (n_total,)
            epsilon_all: LJ well depths for all atoms (n_total,)
            cutoff_min: Minimum distance cutoff (Angstroms)
            cutoff_max: Maximum distance cutoff (Angstroms)
            max_energy_per_pair: Maximum energy per pair (kcal/mol)
            r_switch: Distance where switching begins (Angstroms). Default 10.0.
            use_switching: If True, apply smooth switching function. If False, hard cutoff.

        Returns:
            Total VDW energy (scalar or batch tensor)
        """
        # Unpack pair data
        distances_all = pair_data.distances  # (batch, n_pairs) or (n_pairs,)
        device = distances_all.device
        dtype = distances_all.dtype

        sigma_all = sigma_all.to(device=device, dtype=dtype)
        epsilon_all = epsilon_all.to(device=device, dtype=dtype)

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

        # Apply VDW-specific filtering to base pairs (now returns 5-tuple)
        pair_i, pair_j, sigma_ij, epsilon_ij, is_14_mask = VDWCalculator._apply_vdw_filtering(
            (pair_data.pair_i, pair_data.pair_j, pair_data.is_14_mask),
            sigma_all, epsilon_all, device,
        )

        if pair_i.numel() == 0:
            result = torch.zeros(batch_size, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Filter pre-computed distances using same VDW mask
        print(f"[VDWCalculator] Using pre-computed distances (no recalculation!)")

        # Create filtering mask
        valid_sigma = (sigma_all[pair_data.pair_i] > 0) & (sigma_all[pair_data.pair_j] > 0)
        valid_epsilon = (epsilon_all[pair_data.pair_i] > 0) & (epsilon_all[pair_data.pair_j] > 0)
        valid_mask = valid_sigma & valid_epsilon

        # Apply mask to pre-computed distances
        distances = distances_all[:, valid_mask]  # (batch, n_valid_pairs)

        # Filter by distance range BEFORE clamping
        distance_mask = (distances >= cutoff_min) & (distances < cutoff_max)
        if not torch.any(distance_mask):
            result = torch.zeros(batch_size, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Clamp distances to safe range
        distances_clamped = torch.clamp(distances, min=cutoff_min, max=cutoff_max)

        # Expand parameters to match batch size
        sigma_expanded = sigma_ij.unsqueeze(0).expand_as(distances_clamped)
        epsilon_expanded = epsilon_ij.unsqueeze(0).expand_as(distances_clamped)

        # Compute LJ energy
        energy_pairs = VDWCalculator._lj_potential(
            distances_clamped, sigma_expanded, epsilon_expanded
        )

        # Apply per-pair energy cap to prevent explosion
        energy_pairs = torch.clamp(energy_pairs, min=-max_energy_per_pair, max=max_energy_per_pair)

        # Apply 1-4 scaling (AMBER standard: 0.5× for VDW)
        is_14_expanded = is_14_mask.unsqueeze(0).expand_as(energy_pairs)
        energy_pairs = torch.where(is_14_expanded, energy_pairs * 0.5, energy_pairs)

        # Apply switching function (smooth cutoff) or hard cutoff
        if use_switching and r_switch < cutoff_max:
            # Compute switching function S(r)
            S, _ = VDWCalculator._switching_function(distances, r_switch, cutoff_max)

            # Region masks
            in_switch_region = (distances >= r_switch) & (distances < cutoff_max)
            beyond_cutoff = distances >= cutoff_max

            # Apply switching: E_switched = E × S in transition region
            energy_pairs = torch.where(in_switch_region, energy_pairs * S, energy_pairs)
            # Zero out beyond cutoff
            energy_pairs = torch.where(beyond_cutoff, torch.zeros_like(energy_pairs), energy_pairs)
            # Apply minimum distance mask (cutoff_min)
            energy_pairs = energy_pairs * (distances >= cutoff_min).to(dtype=dtype)
        else:
            # Legacy hard cutoff behavior
            energy_pairs = energy_pairs * distance_mask.to(dtype=dtype)

        total_energy = energy_pairs.sum(dim=-1)  # (batch,)

        # Restore original batch structure
        if not had_batch_dim:
            # Input was 2D (N_atom, 3) -> return scalar
            total_energy = total_energy.squeeze(0)

        return total_energy

    @staticmethod
    def compute_lj_gradient(
        pair_data: 'PairData',  # Type hint (forward reference)
        sigma_all: torch.Tensor,
        epsilon_all: torch.Tensor,
        n_heavy: int,
        n_total: int,
        n_atoms_input: int,
        cutoff_min: float = 1.0,
        cutoff_max: float = 12.0,
        max_energy_per_pair: float = 100.0,
        r_switch: float = 10.0,
        use_switching: bool = True,
        chain_ids: list = None,  # Phase 3-A: Inter-chain 분석용
        residue_indices: torch.Tensor = None,  # Phase 3-B: Per-pair 분석용
        residue_names: list = None,
        atom_names: list = None,
        step_idx: int = None,  # Stage 10: For gradient direction verification
        return_raw_pairs: bool = False,  # If True, return RawPairGradient instead of per-atom gradient
    ) -> Union[torch.Tensor, 'RawPairGradient']:
        """
        Compute Lennard-Jones gradient with pre-computed distance vectors.

        Optimization: Uses pre-computed r_ij (distance vectors) from base.py,
        eliminating redundant calculations for gradient chain rule.

        Formula: ∇E = 12ε/r * [(R_min/r)^6 - (R_min/r)^12] * (r_ij/r)  (AMBER form)
                 ∇E_14 = 0.5 × ∇E (for 1-4 pairs, AMBER standard)
                 ∇(E×S) = ∇E × S + E × ∇S (product rule for switching)

        Gradient chain rule: ∂E/∂x = (∂E/∂r) × (∂r/∂x)
        where ∂r/∂x = r_ij / ||r_ij|| (unit vector)

        Args:
            pair_data: Pre-computed pair topology and geometry
                - pair_i, pair_j: Atom indices (n_pairs,)
                - is_14_mask: 1-4 pair mask (n_pairs,)
                - distances: Pre-computed distances [batch, n_pairs]
                - r_ij: Distance vectors [batch, n_pairs, 3] (CRITICAL for gradient!)
            sigma_all: AMBER R_min values (= 2 × R*) for all atoms (n_total,)
            epsilon_all: LJ well depths for all atoms (n_total,)
            n_heavy: Number of heavy atoms (for gradient extraction)
            n_total: Total number of atoms including hydrogens
            n_atoms_input: Original input size (may include padding)
            cutoff_min: Minimum distance cutoff (Angstroms)
            cutoff_max: Maximum distance cutoff (Angstroms)
            max_energy_per_pair: Maximum energy per pair (kcal/mol)
            r_switch: Distance where switching begins (Angstroms). Default 10.0.
            use_switching: If True, apply smooth switching function. If False, hard cutoff.
            chain_ids: List of chain IDs for each atom (for Inter-chain analysis)
            residue_indices: Tensor mapping atom index to residue index (Phase 3-B)
            residue_names: List of residue names (Phase 3-B)
            atom_names: List of atom names (Phase 3-B)
            return_raw_pairs: If True, return RawPairGradient for centralized capping
                in nonbonded_pots.py instead of per-atom gradient.

        Returns:
            If return_raw_pairs=False: Heavy atom gradient tensor [batch, n_atoms_input, 3]
            If return_raw_pairs=True: RawPairGradient with per-pair gradients for centralized capping
        """
        # Unpack pair data
        distances_all = pair_data.distances  # (batch, n_pairs)
        r_ij_all = pair_data.r_ij           # (batch, n_pairs, 3)
        device = distances_all.device
        dtype = distances_all.dtype

        sigma_all = sigma_all.to(device=device, dtype=dtype)
        epsilon_all = epsilon_all.to(device=device, dtype=dtype)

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

        # Apply VDW-specific filtering to base pairs (now returns 5-tuple)
        pair_i, pair_j, sigma_ij, epsilon_ij, is_14_mask = VDWCalculator._apply_vdw_filtering(
            (pair_data.pair_i, pair_data.pair_j, pair_data.is_14_mask),
            sigma_all,
            epsilon_all,
            device,
        )

        # ============================================================
        # [가설 A/B 검증] Pair 타입별 거리 분포 분석
        # ============================================================
        if pair_i.numel() > 0:
            # Pair 타입 분류
            is_heavy_i = pair_i < n_heavy
            is_heavy_j = pair_j < n_heavy

            hh_mask = is_heavy_i & is_heavy_j           # Heavy-Heavy
            hydrogen_h_mask = (~is_heavy_i) & (~is_heavy_j)  # H-H
            mixed_mask = is_heavy_i ^ is_heavy_j        # Heavy-H (XOR)

            # 각 타입별 개수 (Phase 3-A에서 사용)
            n_hh = hh_mask.sum().item()
            n_hydrogen_h = hydrogen_h_mask.sum().item()
            n_mixed = mixed_mask.sum().item()

            # AMBER form: sigma_ij holds R_min directly (equilibrium distance)
            r_min_ij = sigma_ij

            # distances 추출 (valid_mask 적용 전이므로 pair_data에서 가져옴)
            # 여기서는 pair_data.distances를 사용해야 함
            dist_for_analysis = pair_data.distances[0]  # first batch

            # valid_mask 재계산 (pair_i, pair_j는 이미 필터링됨)
            # 원본 pair_data의 인덱스와 맞춰야 함
            orig_valid_sigma = (sigma_all[pair_data.pair_i] > 0) & (sigma_all[pair_data.pair_j] > 0)
            orig_valid_epsilon = (epsilon_all[pair_data.pair_i] > 0) & (epsilon_all[pair_data.pair_j] > 0)
            orig_valid_mask = orig_valid_sigma & orig_valid_epsilon

            filtered_distances = dist_for_analysis[orig_valid_mask]

            if filtered_distances.numel() > 0 and filtered_distances.numel() == pair_i.numel():
                # repulsive 영역: r < r_min (Phase 3-A에서 사용)
                is_repulsive = filtered_distances < r_min_ij

                # ============================================================
                # [Phase 3-A] Inter-chain vs Intra-chain 분석 (FK_DEBUG로 제어)
                # ============================================================
                if chain_ids is not None and len(chain_ids) >= n_heavy:
                    # chain_ids를 tensor로 변환 (문자열 -> 숫자 인덱스)
                    chain_id_map = {}
                    for cid in chain_ids:
                        if cid not in chain_id_map:
                            chain_id_map[cid] = len(chain_id_map)

                    # 각 원자의 chain index (heavy atoms만 chain_ids에 있으므로 n_total까지 확장)
                    chain_idx_list = []
                    for i in range(n_total):
                        if i < len(chain_ids):
                            chain_idx_list.append(chain_id_map.get(chain_ids[i], 0))
                        else:
                            # Hydrogen: 연결된 heavy atom의 chain을 따름 (간단히 0으로 설정)
                            chain_idx_list.append(0)
                    chain_idx = torch.tensor(chain_idx_list, device=device)

                    # pair별 chain_id 추출
                    chain_i = chain_idx[pair_i]
                    chain_j = chain_idx[pair_j]

                    # Inter-chain mask
                    inter_chain_mask = chain_i != chain_j
                    intra_chain_mask = ~inter_chain_mask

                    n_inter = inter_chain_mask.sum().item()
                    n_intra = intra_chain_mask.sum().item()

                    # Inter-chain repulsive vs Intra-chain repulsive
                    inter_repulsive_mask = is_repulsive & inter_chain_mask
                    intra_repulsive_mask = is_repulsive & intra_chain_mask
                    inter_repulsive = inter_repulsive_mask.sum().item()
                    intra_repulsive = intra_repulsive_mask.sum().item()
                # ============================================================
        # ============================================================

        if pair_i.numel() == 0:
            print(f"  WARNING: No valid pairs after filtering! Returning zero gradient")
            result = torch.zeros(batch_size, n_heavy, 3, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Filter pre-computed distances and r_ij using same VDW mask
        # Create filtering mask
        valid_sigma = (sigma_all[pair_data.pair_i] > 0) & (sigma_all[pair_data.pair_j] > 0)
        valid_epsilon = (epsilon_all[pair_data.pair_i] > 0) & (epsilon_all[pair_data.pair_j] > 0)
        valid_mask = valid_sigma & valid_epsilon

        # Apply mask to pre-computed distances and r_ij
        distances = distances_all[:, valid_mask]  # (batch, n_valid_pairs)
        r_ij = r_ij_all[:, valid_mask, :]         # (batch, n_valid_pairs, 3)

        # Filter by distance range
        distance_mask = (distances >= cutoff_min) & (distances < cutoff_max)

        if not torch.any(distance_mask):
            result = torch.zeros(batch_size, n_heavy, 3, device=device, dtype=dtype)
            return result if had_batch_dim else result.squeeze(0)

        # Clamp distances to safe range
        distances_clamped = torch.clamp(distances, min=cutoff_min, max=cutoff_max)

        # Expand parameters to match batch size
        sigma_expanded = sigma_ij.unsqueeze(0).expand_as(distances_clamped)
        epsilon_expanded = epsilon_ij.unsqueeze(0).expand_as(distances_clamped)

        # Compute LJ energy and derivative: E and dE/dr
        # Note: energy is needed for product rule when using switching function
        energy, dE_dr = VDWCalculator._lj_potential_derivative(
            distances_clamped,
            sigma_expanded,
            epsilon_expanded
        )

        # Apply per-pair caps
        max_derivative = max_energy_per_pair / cutoff_min
        dE_dr = torch.clamp(dE_dr, min=-max_derivative, max=max_derivative)
        energy = torch.clamp(energy, min=-max_energy_per_pair, max=max_energy_per_pair)

        # Apply 1-4 scaling (AMBER standard: 0.5× for VDW)
        is_14_expanded = is_14_mask.unsqueeze(0).expand_as(dE_dr)
        dE_dr = torch.where(is_14_expanded, dE_dr * 0.5, dE_dr)
        energy = torch.where(is_14_expanded, energy * 0.5, energy)

        # Apply switching function (smooth gradient) or hard cutoff
        if use_switching and r_switch < cutoff_max:
            # Compute switching function and its derivative
            S, dS_dr = VDWCalculator._switching_function(distances, r_switch, cutoff_max)

            # Region masks
            in_switch_region = (distances >= r_switch) & (distances < cutoff_max)
            beyond_cutoff = distances >= cutoff_max

            # Product rule: d(E×S)/dr = dE/dr × S + E × dS/dr
            switched_gradient = dE_dr * S + energy * dS_dr

            # Apply switching: use switched gradient in transition region
            dE_dr = torch.where(in_switch_region, switched_gradient, dE_dr)
            # Zero out beyond cutoff
            dE_dr = torch.where(beyond_cutoff, torch.zeros_like(dE_dr), dE_dr)
            # Apply minimum distance mask (cutoff_min)
            dE_dr = dE_dr * (distances >= cutoff_min).to(dtype=dtype)
        else:
            # Legacy hard cutoff behavior
            dE_dr = dE_dr * distance_mask.to(dtype=dtype)

        # Chain rule - compute atomic gradients
        # Unit vectors: r_hat_ij = r_ij / ||r_ij||
        # FIX: Use clamp instead of addition to preserve unit vector magnitude
        # Before: distances + 0.1 → r_hat magnitude = d/(d+0.1) ≠ 1.0 (BUG)
        # After:  clamp(distances, min=0.1) → r_hat magnitude = 1.0 for d >= 0.1
        distances_safe = torch.clamp(distances, min=0.1).unsqueeze(-1)  # 0.1 Å minimum (proper clamp)
        r_hat_ij = r_ij / distances_safe  # (batch, n_pairs, 3) - now proper unit vectors

        # Gradient contributions for each pair
        # grad_i = dE/dr * (dr/dx_i) = dE/dr * r_hat_ij
        # grad_j = dE/dr * (dr/dx_j) = dE/dr * (-r_hat_ij)
        grad_pair_i = dE_dr.unsqueeze(-1) * r_hat_ij  # (batch, n_pairs, 3)
        grad_pair_j = -grad_pair_i                     # (batch, n_pairs, 3)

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
        # Accumulate gradients for all atoms
        grad_all_atoms = torch.zeros(batch_size, n_total, 3, device=device, dtype=dtype)

        # Scatter-add gradients for atom i
        grad_all_atoms.scatter_add_(
            dim=1,
            index=pair_i.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_i
        )

        # Scatter-add gradients for atom j
        grad_all_atoms.scatter_add_(
            dim=1,
            index=pair_j.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_j
        )

        # Extract heavy atom gradients only (discard hydrogen gradients)
        grad_heavy = grad_all_atoms[:, :n_heavy, :]

        # Basic NaN/Inf protection (no gradient capping in legacy path)
        grad_heavy = torch.nan_to_num(grad_heavy, nan=0.0, posinf=0.0, neginf=0.0)

        # Pad to match input coords shape (include padding atoms with zero gradients)
        if n_atoms_input > n_heavy:
            pad_size = n_atoms_input - n_heavy
            zero_pad = torch.zeros(batch_size, pad_size, 3, device=device, dtype=dtype)
            grad_heavy = torch.cat([grad_heavy, zero_pad], dim=-2)

        # Restore original batch structure
        if not had_batch_dim:
            grad_heavy = grad_heavy.squeeze(0)

        return grad_heavy
