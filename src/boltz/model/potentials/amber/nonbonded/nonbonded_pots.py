"""Base class for unified non-bonded potential using Calculator Pattern.

This module implements AmberNonbondedPotential, which unifies VDW and
Electrostatic potentials by sharing base pair generation and delegating
calculations to static Calculator classes.

Design Philosophy:
- Base pairs = topology-only (1-2, 1-3 exclusions)
- VDW/Electrostatic-specific filtering = Calculator's responsibility
- Single inheritance (no MRO complexity)
- Explicit dependencies (all parameters passed to Calculators)
"""

import os
import numpy as np

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List, NamedTuple

import torch

_GB_DEBUG = os.environ.get("BOLTZ_GB_DEBUG", "0") == "1"

# Default GB intrinsic radius for unmapped atoms (carbon mbondi2 value).
# Zero radius produces unphysical rho=-0.09 that corrupts HCT descreening.
GB_DEFAULT_RADIUS = 1.70

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from boltz.model.potentials.potentials import DistancePotential
from boltz.model.potentials.amber.base import AmberPotential


# nonbonded calculation modules
from .vdw_calculator import VDWCalculator
from .electrostatic_calculator import ElectrostaticCalculator
from .gb_solvation_calculator import GBSolvationCalculator
from .neighbor_search import (
    NeighborSearch,
    NeighborSearchFactory,
    TORCH_CLUSTER_AVAILABLE,
)

from boltz.data import const
from boltz.data.amber.types import AmberAtom

from boltz.model.potentials.helper import (
    prepare_tensor, ensure_1d, normalize_coords, extract_hydrogen_coords,
    _decode_elements, _decode_chain_ids, _decode_atom_names, _decode_residue_names, _decode_atom_to_token,
)
from boltz.model.potentials.amber.rdkit.io import dump_struct_with_H, overwrite_conformer
from boltz.model.potentials.amber.rdkit.mol_build import build_rdkit_mol, sanitize_molecule
from boltz.model.potentials.amber.utils import (
    load_amber_topology_payload,
    AmberTopologyPayload,
    HydrogenInfo,
    HydrogenMatchResult,
    _construct_rdkit_bond_connectivity,
    extract_rdkit_hydrogen_info,
    match_rdkit_hydrogens,
)
from boltz.model.potentials.amber.utils.residue_templates import infer_bond_orders
from boltz.model.potentials.amber.utils.topology_utils import _resolve_amber_directory
from boltz.model.potentials.utils.gradient_protection import GradientProtection



class PairData(NamedTuple):
    """Pre-computed pair topology and geometry for nonbonded calculations.

    This structure encapsulates all pair-related data needed for VDW and
    Electrostatic potential calculations, computed once in the base class
    to avoid redundant distance calculations.

    Attributes:
        pair_i: First atom indices of pairs
            Shape: (n_pairs,)
            Type: torch.Tensor (long)

        pair_j: Second atom indices of pairs
            Shape: (n_pairs,)
            Type: torch.Tensor (long)

        is_14_mask: Boolean mask indicating 1-4 pairs for scaling
            Shape: (n_pairs,)
            Type: torch.Tensor (bool)
            Usage: AMBER 1-4 scaling (VDW: 0.5×, Electrostatic: 0.833×)

        distances: Pre-computed pairwise distances
            Shape: (batch, n_pairs) or (n_pairs,)
            Type: torch.Tensor (float)
            Formula: ||coords[pair_i] - coords[pair_j]||

        r_ij: Distance vectors (for gradient calculations)
            Shape: (batch, n_pairs, 3) or (n_pairs, 3)
            Type: torch.Tensor (float)
            Formula: coords[pair_i] - coords[pair_j]
            Usage: Gradient chain rule ∂E/∂x = (∂E/∂r) × (∂r/∂x)

    Design Rationale:
        - Computed once in base class → Eliminates redundant distance calculations
        - Immutable NamedTuple → Thread-safe, no accidental modification
        - Type hints → IDE auto-completion, type checking
        - Shared by VDW and Electrostatic → Consistent data flow
    """
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    is_14_mask: torch.Tensor
    distances: torch.Tensor
    r_ij: torch.Tensor


class RawPairGradient(NamedTuple):
    """Raw per-pair gradients returned by Calculator for centralized capping.

    This structure enables centralized gradient capping in nonbonded_pots.py
    instead of per-Calculator capping. The Newton's 3rd Law is preserved by
    applying log_compress_per_pair() to paired gradients (grad_pair_i, grad_pair_j).

    Workflow:
        1. Calculator computes raw per-pair gradients (no capping)
        2. Returns RawPairGradient to nonbonded_pots.py
        3. nonbonded_pots.py applies GradientProtection.log_compress_per_pair()
        4. scatter_add converts per-pair → per-atom gradients

    Attributes:
        grad_pair_i: Gradient contribution for atom i in each pair
            Shape: (batch, n_pairs, 3)
            Type: torch.Tensor (float)
            Formula: (dE/dr) × (r_hat_ij)

        grad_pair_j: Gradient contribution for atom j in each pair
            Shape: (batch, n_pairs, 3)
            Type: torch.Tensor (float)
            Formula: -(dE/dr) × (r_hat_ij) = -grad_pair_i (Newton 3rd Law)

        pair_i: First atom indices
            Shape: (n_pairs,)
            Type: torch.Tensor (long)

        pair_j: Second atom indices
            Shape: (n_pairs,)
            Type: torch.Tensor (long)

        n_total: Total number of atoms (heavy + hydrogen)
            Type: int

        n_heavy: Number of heavy atoms (output gradient size)
            Type: int

        batch_size: Batch dimension size
            Type: int

        had_batch_dim: Whether input had batch dimension (for output shape restoration)
            Type: bool
    """
    grad_pair_i: torch.Tensor
    grad_pair_j: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    n_total: int
    n_heavy: int
    batch_size: int
    had_batch_dim: bool


class AmberNonbondedPotential(AmberPotential, DistancePotential):
    """
    Unified non-bonded potential using Calculator Pattern.

    Combines VDW and Electrostatic interactions with shared base pair
    generation for improved performance.

    Features:
    - Shared topology-based pair generation
    - VDWCalculator for Lennard-Jones energy/gradient
    - ElectrostaticCalculator for Coulomb energy/gradient
    - Configurable activation thresholds
    """

    def __init__(
        self,
        enable_vdw: Optional[bool] = None,  # None=auto-detect from feats, True=required, False=disabled
        enable_electrostatic: Optional[bool] = None,  # None=auto-detect from feats, True=required, False=disabled
        enable_gb_solvation: Optional[bool] = None,  # None=auto-detect from feats (amber_gb_radii)
        activation_threshold: float = 0.7, # step_idx / total_steps for activating nonbonded potential
        distance_cutoff: float = 12.0,     # distance cutoff for pair generation [Å]
        r_switch: float = 10.0,            # switching function start distance [Å]
        neighbor_search_method: str = "auto",  # "auto", "torch_cluster", "cll", "brute"
        **kwargs
    ):
        """
        Initialize unified non-bonded potential.

        Args:
            enable_vdw: Whether to compute VDW interactions
                - None (default): Auto-detect from feats (enable if VDW data exists)
                - True: Required (error if VDW data missing)
                - False: Disabled (never compute VDW)
            enable_electrostatic: Whether to compute electrostatic interactions
                - None (default): Auto-detect from feats (enable if charge data exists)
                - True: Required (error if charge data missing)
                - False: Disabled (never compute electrostatic)
            activation_threshold: Confidence threshold for applying potential
            distance_cutoff: Distance cutoff for pair generation [Å] (default 999.0 for no cutoff)
            r_switch: Distance where switching function begins [Å] (default 10.0)
                - Smooth transition from r_switch to distance_cutoff
                - Uses OpenMM-style switching: S(x) = 1 - 6x^5 + 15x^4 - 10x^3
            neighbor_search_method: Method for finding neighbor pairs
                - "auto": torch_cluster if available, else CLL (recommended)
                - "torch_cluster": Optimized CUDA kernel (fastest)
                - "cll": Cell Linked List O(N) (pure PyTorch fallback)
                - "brute": O(N²) torch.cdist (baseline)
            **kwargs: Additional arguments for DistancePotential
        """
        super().__init__(**kwargs)

        self.debug_enabled = kwargs.get("debug_enabled", False)

        # Initialize AmberPotential parameters for per-pair gradient capping
        self._init_amber_params(
            threshold=50.0,
            max_cap=50.0,
            alpha=12.0,
            max_grad_norm=50.0,
        )

        self.enable_vdw = enable_vdw  # May be None, resolved in prepare_features()
        self.enable_electrostatic = enable_electrostatic  # May be None, resolved in prepare_features()
        self.enable_gb_solvation = enable_gb_solvation  # May be None, resolved in compute_gradient()
        self.activation_threshold = activation_threshold
        self.distance_cutoff = distance_cutoff
        self.r_switch = r_switch
        self.neighbor_search_method = neighbor_search_method

        # Create neighbor search instance (Strategy pattern)
        # Reused across forward() calls for efficiency
        self._neighbor_searcher: NeighborSearch = NeighborSearchFactory.create(
            method=neighbor_search_method,
            cutoff=distance_cutoff,
        )

        # Validate: at least one must not be explicitly disabled
        # (Both can be None for auto-detect, but not both False)
        if self.enable_vdw is False and self.enable_electrostatic is False:
            assert False, "At least one of VDW or Electrostatic must be enabled (not both False)"

        # Set gradient norm threshold to prevent exploding gradients (legacy, kept for compatibility)
        self.max_gradient_norm = 50.0  # Gradient capping threshold [dimensionless]

        # Feature cache for topology and parameters
        self._feature_cache: Dict[str, Any] = {}

        # Caching variables (from AmberVDWPotential)
        self._static_prepared = False
        self._n_heavy: Optional[int] = None
        self._last_cache_key = (-1, -1)  # (step_idx, guidance_step)
        self._cached_compute_args = None

        # Configuration (from AmberVDWPotential.__init__)
        mol_dir_param = kwargs.get("mol_dir")
        self._mol_dir = Path(mol_dir_param) if mol_dir_param else Path.home() / ".boltz" / "mols"
        self._processed_dir: Optional[Path] = kwargs.get("processed_dir")
        self._residue_bond_templates: Dict = {}

    def compute(self, coords: torch.Tensor, feats: Dict, parameters: Dict) -> torch.Tensor:
        """
        Compute unified non-bonded energy.

        Prepares coordinates and topology once, then delegates to VDWCalculator and ElectrostaticCalculator.

        Args:
            coords: Heavy atom coordinates (batch, n_heavy, 3) or (n_heavy, 3)
            feats: Feature dictionary
            parameters: Computation parameters (step_idx, total_steps, etc.)

        Returns:
            Total non-bonded energy (VDW + optional Electrostatic)
        """
        device = coords.device

        # Phase 5: σ-based activation (preferred) or fallback to progress-based
        # Reference: 06_IMPLEMENTATION_PHASE5.md Section 7.3
        step_idx = parameters.get("step_idx", 0)
        total_steps = parameters.get("total_steps", 1)
        if not self._is_active(parameters, log=False):
            batch_shape = coords.shape[:-2] if coords.ndim > 2 else ()
            return torch.zeros(batch_shape, device=device, dtype=coords.dtype)

        # Auto-detect GB solvation from feats (if enable_gb_solvation is None)
        if self.enable_gb_solvation is None:
            self.enable_gb_solvation = feats.get("amber_gb_radii") is not None

        # VDW-only 모드 허용: VDW, bond, 또는 GB 데이터 중 하나라도 있으면 진행
        has_vdw = feats.get("amber_vdw_atom_indices") is not None
        has_bonds = feats.get("amber_bond_atom_index") is not None
        has_gb = self.enable_gb_solvation
        if not has_vdw and not has_bonds and not has_gb:
            batch_shape = coords.shape[:-2] if coords.ndim > 2 else ()
            return torch.zeros(batch_shape, device=device, dtype=coords.dtype)

        # Build RDKit molecule with hydrogens (via compute_args for caching)
        mol_with_h, match_result = self.compute_args(coords, feats, parameters)

        # Get atom counts from coords shape
        # n_heavy = coords.shape[-2]  # Works for both (n_heavy, 3) and (batch, n_heavy, 3)
        # n_total = mol_with_h.GetNumAtoms()
        if self._n_heavy is None:
            n_heavy = self._resolve_n_heavy(feats, coords)
        else:
            n_heavy = self._n_heavy
        n_total = mol_with_h.GetNumAtoms()
        
        # Prepare coordinates (ONCE)
        all_coords, had_batch_dim = self._prepare_all_coords(
            coords, mol_with_h, n_heavy, device
        )

        # Generate base pairs (ONCE) - with distance filtering
        pair_i, pair_j, is_14_mask, pair_i_all, pair_j_all = self._get_base_pairs(mol_with_h, n_total, device, all_coords, cutoff=self.distance_cutoff)

        # Apply region-based filtering (if specified)
        pair_i, pair_j, is_14_mask = self._apply_region_filter((pair_i, pair_j, is_14_mask), n_total, device)

        # Compute pair distances (ONCE) - distances + vectors

        # Extract coordinates for each pair
        coords_i = all_coords[:, pair_i, :]  # (batch, n_pairs, 3)
        coords_j = all_coords[:, pair_j, :]  # (batch, n_pairs, 3)

        # Compute distance vectors (contains direction information for gradients!)
        r_ij = coords_i - coords_j  # (batch, n_pairs, 3)

        # Compute distances (magnitudes)
        distances = torch.norm(r_ij, dim=-1)  # (batch, n_pairs)

        # Package into PairData for Calculator delegation
        pair_data = PairData(
            pair_i=pair_i, pair_j=pair_j, is_14_mask=is_14_mask,
            distances=distances, r_ij=r_ij,
        )

        ## Calculate nonbonded energy
        # Initialize total energy (use dynamic dtype from all_coords)
        total_energy = torch.zeros(
            all_coords.shape[:-2],  # Batch shape
            device=device,
            dtype=all_coords.dtype  # Dynamic dtype for AMP support
        )

        # VDW Energy (if enabled)
        if self.enable_vdw:
            # Prepare VDW parameters (same pattern as Electrostatic!)
            sigma_all, epsilon_all = VDWCalculator.prepare_lj_parameters(
                self._feature_cache, match_result, device
            )

            # Compute VDW energy
            vdw_energy = VDWCalculator.compute_lj_energy(
                pair_data=pair_data,
                sigma_all=sigma_all,
                epsilon_all=epsilon_all,
                cutoff_min=1.0,
                cutoff_max=self.distance_cutoff,
                max_energy_per_pair=100.0,
                r_switch=self.r_switch,
                use_switching=True,
            )
            total_energy = total_energy + vdw_energy

        # Electrostatic Energy (if enabled)
        if self.enable_electrostatic:
            # Prepare charges (same pattern as VDW!)
            charges_all = ElectrostaticCalculator.prepare_charges(
                feature_cache=self._feature_cache,
                match_result=match_result,
                device=device
            )

            # Compute Coulomb energy 
            elec_energy = ElectrostaticCalculator.compute_coulomb_energy(
                pair_data=pair_data,
                charges=charges_all,
                n_heavy=n_heavy,
            )
            total_energy = total_energy + elec_energy

        # GB Solvation Energy (if enabled)
        # Per-sample pair filtering to avoid cross-sample pair contamination
        if self.enable_gb_solvation:
            gb_result = self._prepare_gb_params(feats, match_result, n_heavy, n_total, device, step_idx)
            if gb_result is not None:
                intrinsic_radii, gb_charges_full, gb_mapped_mask_e = gb_result

                gb_energies = []
                for s in range(all_coords.shape[0]):
                    pair_i_s, pair_j_s, dist_s_valid = self._filter_gb_pairs_for_sample(
                        all_coords[s], pair_i_all, pair_j_all
                    )

                    born_radii_s = GBSolvationCalculator.compute_born_radii(
                        pair_i_s, pair_j_s, dist_s_valid, intrinsic_radii, n_total
                    )
                    gb_energy_s = GBSolvationCalculator.compute_gb_energy(
                        pair_i_s, pair_j_s, dist_s_valid, born_radii_s, gb_charges_full
                    )
                    gb_energies.append(gb_energy_s)

                    if (_GB_DEBUG or step_idx == 0) and s == 0:
                        if gb_mapped_mask_e.any():
                            br_mapped = born_radii_s[gb_mapped_mask_e]
                            print(f"  [GB-BORN] min={br_mapped.min():.3f} max={br_mapped.max():.3f} "
                                  f"mean={br_mapped.mean():.3f} (mapped={gb_mapped_mask_e.sum().item()})")
                        print(f"  [GB-ENERGY] {gb_energy_s.item():.4f} kcal/mol "
                              f"(pairs={pair_i_s.numel()}, sample={s})")

                gb_energy = torch.stack(gb_energies, dim=0)  # (batch,)
                total_energy = total_energy + gb_energy

        # Remove batch dimension if input didn't have one
        if not had_batch_dim:
            total_energy = total_energy.squeeze(0)

        return total_energy

    def compute_gradient(self, coords: torch.Tensor, feats: Dict, parameters: Dict,
    ) -> torch.Tensor:
        """
        Compute unified non-bonded gradient (forces on heavy atoms).

        Reuses same coordinate/topology preparation as compute() for consistency.

        Args:
            coords: Heavy atom coordinates (batch, n_heavy, 3) or (n_heavy, 3)
            feats: Feature dictionary
            parameters: Computation parameters (step_idx, total_steps, etc.)

        Returns:
            Gradient tensor for heavy atoms only (batch, n_heavy, 3) or (n_heavy, 3)
            Note: Hydrogen gradients are NOT returned as H coords are regenerated each step

        Raises:
            ValueError: If neither VDW nor Electrostatic is enabled
        """
        device = coords.device

        # Phase 5: σ-based activation (preferred) or fallback to progress-based
        # Reference: 06_IMPLEMENTATION_PHASE5.md Section 7.3
        sigma = parameters.get("sigma", None)
        step_idx = parameters.get("step_idx", 0)
        total_steps = parameters.get("total_steps", 1)

        if not self._is_active(parameters, log=True):
            return torch.zeros_like(coords)

        # Auto-detect GB solvation from feats (if enable_gb_solvation is None)
        if self.enable_gb_solvation is None:
            self.enable_gb_solvation = feats.get("amber_gb_radii") is not None

        # VDW-only 모드 허용: VDW, bond, 또는 GB 데이터 중 하나라도 있으면 진행
        has_vdw = feats.get("amber_vdw_atom_indices") is not None
        has_bonds = feats.get("amber_bond_atom_index") is not None
        has_gb = self.enable_gb_solvation
        if not has_vdw and not has_bonds and not has_gb:
            return torch.zeros_like(coords)

        # Build RDKit molecule with hydrogens (via compute_args for caching)
        mol_with_h, match_result = self.compute_args(coords, feats, parameters)

        if mol_with_h is None:
            return torch.zeros_like(coords)

        # Get atom counts
        n_atoms_input = coords.shape[-2]  # Original input size (may include padding)
        n_heavy = self._n_heavy
        n_total = mol_with_h.GetNumAtoms()

        # ========================================
        # Step 1: Prepare coordinates (ONCE)
        # ========================================
        all_coords, had_batch_dim = self._prepare_all_coords(
            coords, mol_with_h, n_heavy, device
        )

        # ========================================
        # Step 2: Generate base pairs (ONCE) - with distance filtering
        # Returns both excluded pairs (VDW/Elec) and all pairs (GB solvation)
        # ========================================
        pair_i, pair_j, is_14_mask, pair_i_all, pair_j_all = self._get_base_pairs(mol_with_h, n_total, device, all_coords, cutoff=self.distance_cutoff)

        # ========================================
        # Step 2.5: Apply region-based filtering (if specified)
        # ========================================
        pair_i, pair_j, is_14_mask = self._apply_region_filter((pair_i, pair_j, is_14_mask), n_total, device)

        # ========================================
        # Step 2.7: Compute pair geometry (ONCE) - distances + vectors
        # ========================================

        # Extract coordinates for each pair
        coords_i = all_coords[:, pair_i, :]  # (batch, n_pairs, 3)
        coords_j = all_coords[:, pair_j, :]  # (batch, n_pairs, 3)

        # Compute distance vectors (CRITICAL for gradient calculations!)
        r_ij = coords_i - coords_j  # (batch, n_pairs, 3)

        # Compute distances (magnitudes)
        distances = torch.norm(r_ij, dim=-1)  # (batch, n_pairs)

        # Package into PairData for Calculator delegation
        pair_data = PairData(
            pair_i=pair_i,
            pair_j=pair_j,
            is_14_mask=is_14_mask,
            distances=distances,
            r_ij=r_ij,
        )

        # Initialize total gradient (with padding to match input shape)
        batch_size = all_coords.shape[0]
        total_gradient = torch.zeros(
            (batch_size, n_atoms_input, 3), dtype=torch.float32, device=device
        )

        # ========================================
        # Step 3: VDW Gradient (if enabled)
        # ========================================
        if self.enable_vdw:
            # Prepare VDW parameters (same pattern as Electrostatic!)
            sigma_all, epsilon_all = VDWCalculator.prepare_lj_parameters(
                self._feature_cache, match_result, device
            )

            # Compute VDW gradient using refactored Calculator (with pre-computed r_ij!)
            # Phase 3-A: chain_ids 전달하여 Inter-chain 분석 활성화
            # Phase 3-B: atom 정보 추가 전달하여 Per-pair 분석 활성화
            chain_ids = self._feature_cache.get("chain_ids")
            residue_indices = self._feature_cache.get("residue_indices")
            residue_names = self._feature_cache.get("residue_names")
            atom_names = self._feature_cache.get("atom_names")

            # Get raw per-pair gradients for centralized capping
            raw_vdw = VDWCalculator.compute_lj_gradient(
                pair_data=pair_data,  # Pre-computed distances + r_ij vectors
                sigma_all=sigma_all,
                epsilon_all=epsilon_all,
                n_heavy=n_heavy,
                n_total=n_total,
                n_atoms_input=n_atoms_input,
                cutoff_min=1.0,
                cutoff_max=self.distance_cutoff,
                max_energy_per_pair=100.0,
                r_switch=self.r_switch,
                use_switching=True,
                chain_ids=chain_ids,  # Phase 3-A: Inter-chain 분석용
                residue_indices=residue_indices,  # Phase 3-B: Per-pair 분석용
                residue_names=residue_names,
                atom_names=atom_names,
                step_idx=step_idx,  # Stage 10: For gradient direction verification
                return_raw_pairs=True,  # NEW: Return raw per-pair gradients
            )

            # Apply centralized per-pair capping and scatter_add
            vdw_gradient = self._apply_per_pair_capping_and_scatter(
                raw_vdw, n_atoms_input, device, label="VDW"
            )

            total_gradient = total_gradient + vdw_gradient

        # ========================================
        # Step 4: Electrostatic Gradient (if enabled)
        # ========================================
        if self.enable_electrostatic:
            # Prepare charges (same pattern as VDW!)
            charges_all = ElectrostaticCalculator.prepare_charges(
                feature_cache=self._feature_cache,
                match_result=match_result,
                device=device
            )

            # Get raw per-pair gradients for centralized capping
            raw_elec = ElectrostaticCalculator.compute_coulomb_gradient(
                pair_data=pair_data,  # Pre-computed distances + r_ij vectors
                charges=charges_all,
                n_heavy=n_heavy,
                n_total=n_total,
                step_idx=step_idx,  # Stage 10: For gradient direction verification
                return_raw_pairs=True,  # NEW: Return raw per-pair gradients
            )

            # Apply centralized per-pair capping and scatter_add
            elec_gradient = self._apply_per_pair_capping_and_scatter(
                raw_elec, n_atoms_input, device, label="Elec"
            )

            total_gradient = total_gradient + elec_gradient

        # ========================================
        # Step 5: GB Solvation Gradient (if enabled)
        # Uses all pairs (no bonded exclusions) for Born radii calculation
        # Analytical gradient → RawPairGradient → centralized capping (same as VDW/Elec)
        # ========================================
        if self.enable_gb_solvation:
            gb_result = self._prepare_gb_params(feats, match_result, n_heavy, n_total, device, step_idx)
            if gb_result is not None:
                intrinsic_radii, gb_charges_all, gb_mapped_mask = gb_result

                # Compute batched distances for GB pairs (no bonded exclusions)
                gb_coords_i = all_coords[:, pair_i_all, :]  # (batch, n_gb_pairs, 3)
                gb_coords_j = all_coords[:, pair_j_all, :]  # (batch, n_gb_pairs, 3)
                gb_r_ij = gb_coords_i - gb_coords_j          # (batch, n_gb_pairs, 3)
                gb_distances = torch.norm(gb_r_ij, dim=-1)    # (batch, n_gb_pairs)

                # Get raw per-pair gradients (analytical, batched)
                raw_gb = GBSolvationCalculator.compute_gb_gradient(
                    pair_i=pair_i_all,
                    pair_j=pair_j_all,
                    distances=gb_distances,
                    r_ij=gb_r_ij,
                    intrinsic_radii=intrinsic_radii,
                    charges=gb_charges_all,
                    n_atoms=n_total,
                    n_heavy=n_heavy,
                )

                # Apply centralized per-pair capping and scatter_add
                gb_gradient = self._apply_per_pair_capping_and_scatter(
                    raw_gb, n_atoms_input, device, label="GB"
                )

                total_gradient = total_gradient + gb_gradient

                if _GB_DEBUG or step_idx == 0:
                    for s_idx in range(min(batch_size, 3)):
                        g = gb_gradient[s_idx][:n_heavy] if gb_gradient.dim() > 2 else gb_gradient[:n_heavy]
                        has_nan = torch.isnan(g).any().item()
                        has_inf = torch.isinf(g).any().item()
                        print(
                            f"  [GB] step={step_idx} sample={s_idx}: "
                            f"grad_norm={g.norm():.4f} max={g.abs().max():.4f} "
                            f"nan={has_nan} inf={has_inf} "
                            f"(mapped={gb_mapped_mask.sum().item()}, "
                            f"pairs={pair_i_all.numel()})"
                        )

        # Remove batch dimension if input didn't have one
        if not had_batch_dim:
            total_gradient = total_gradient.squeeze(0)

        # Apply gradient protection (3-layer protection)
        # Layer 1: NaN/Inf detection with fallback
        # Layer 2: Gradient norm capping
        # Layer 3: Store previous gradient for next iteration
        # Note: Base class _apply_gradient_protection() now handles debug output
        total_gradient = self._apply_gradient_protection(total_gradient)

        return total_gradient

    def _is_active(self, parameters: Dict, *, log: bool) -> bool:
        """
        Check whether nonbonded potential should be active for the current step.

        Parameters
        ----------
        parameters (Dict):
            Computation parameters (sigma, step_idx, total_steps).
        log (bool):
            Whether to emit activation logs.

        Returns
        -------
        bool:
            True if active, False otherwise.
        """
        sigma = parameters.get("sigma", None)
        step_idx = parameters.get("step_idx", 0)
        total_steps = parameters.get("total_steps", 1)

        if sigma is not None:
            is_active = sigma <= 10.0
            activation_mode = "σ-based"
            threshold_info = f"σ={sigma:.4f}Å (threshold=10Å)"
        else:
            diffusion_progress = step_idx / max(total_steps, 1)
            is_active = diffusion_progress >= self.activation_threshold
            activation_mode = "progress-based"
            threshold_info = f"progress={diffusion_progress:.2f} (threshold={self.activation_threshold})"

        return is_active

    def _filter_gb_pairs_for_sample(
        self,
        coords_s: torch.Tensor,
        pair_i_all: torch.Tensor,
        pair_j_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Filter union pair list to pairs within cutoff for a single sample.

        Returns:
            (pair_i_valid, pair_j_valid, dist_valid)
        """
        dist_s = torch.norm(
            coords_s[pair_i_all] - coords_s[pair_j_all], dim=-1
        )
        valid_mask = dist_s < self.distance_cutoff
        return pair_i_all[valid_mask], pair_j_all[valid_mask], dist_s[valid_mask]

    @staticmethod
    def _prepare_gb_params(
        feats: Dict,
        match_result,
        n_heavy: int,
        n_total: int,
        device: torch.device,
        step_idx: int = 0,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Prepare GB intrinsic radii and charges arrays for all atoms (heavy + H).

        Returns:
            (intrinsic_radii, gb_charges, mapped_mask) of shape (n_total,), or None if data missing.
            mapped_mask: bool tensor, True for atoms with assigned GB radii (explicit or inferred).
        """
        gb_radii = feats.get("amber_gb_radii")
        gb_charges = feats.get("amber_gb_charges")
        gb_atom_indices = feats.get("amber_gb_atom_indices")

        if gb_radii is None or gb_charges is None or gb_atom_indices is None:
            return None

        intrinsic_radii = torch.full((n_total,), GB_DEFAULT_RADIUS, device=device, dtype=torch.float32)
        gb_charges_out = torch.zeros(n_total, device=device, dtype=torch.float32)
        mapped_mask = torch.zeros(n_total, device=device, dtype=torch.bool)

        gb_atom_indices = gb_atom_indices.to(device)
        gb_radii = gb_radii.to(device)
        gb_charges = gb_charges.to(device)

        valid_mask = gb_atom_indices < n_heavy
        valid_indices = gb_atom_indices[valid_mask]
        intrinsic_radii[valid_indices] = gb_radii[valid_mask]
        gb_charges_out[valid_indices] = gb_charges[valid_mask]
        mapped_mask[valid_indices] = True

        # Fill matched hydrogen GB params
        n_h_mapped = 0
        n_h_missing_radius = 0
        if match_result and match_result.matches:
            for h_idx, amber_atom in match_result.matches.items():
                if n_heavy <= h_idx < n_total:
                    h_gb_radius = getattr(amber_atom, 'gb_radius', 0.0)
                    if h_gb_radius == 0.0:
                        # Unset: infer from parent (mbondi2: H-N=1.30, H-C/O/S=1.20)
                        parent_name = getattr(amber_atom, 'parent_atom_name', '')
                        h_gb_radius = 1.30 if parent_name.startswith('N') else 1.20
                        n_h_missing_radius += 1
                    h_charge = getattr(amber_atom, 'charge', 0.0)
                    intrinsic_radii[h_idx] = h_gb_radius
                    gb_charges_out[h_idx] = h_charge
                    mapped_mask[h_idx] = True
                    n_h_mapped += 1
                    if _GB_DEBUG and n_h_mapped <= 5:
                        h_name = getattr(amber_atom, 'name', '?')
                        print(f"  [GB-H-MAP] h_idx={h_idx} name={h_name} "
                              f"gb_radius={h_gb_radius:.3f} charge={h_charge:.4f}")

        if _GB_DEBUG or step_idx == 0:
            n_heavy_mapped = mapped_mask[:n_heavy].sum().item()
            n_h_with_radii = mapped_mask[n_heavy:].sum().item()
            n_fallback = int(n_total) - int(mapped_mask.sum().item())
            n_charged = (gb_charges_out.abs() > 1e-6).sum().item()
            print(f"  [GB-PARAM] heavy_mapped={n_heavy_mapped}/{n_heavy} "
                  f"H_mapped={n_h_mapped} (inferred_radius={n_h_missing_radius}) "
                  f"H_radii={n_h_with_radii}/{n_total-n_heavy} "
                  f"fallback={n_fallback} charged={n_charged}/{n_total}")

        return intrinsic_radii, gb_charges_out, mapped_mask

    def compute_args(self, coords, feats: Dict, parameters: Dict):
        """
        Prepare generic data for ALL calculators.
        
        This method prepares shared data (mol_with_h, match_result) that are 
        used by all calculators. Calculator-specific parameters (VDW, Electrostatic)
        are prepared by their respective calculators.
        
        Returns:
            Tuple[Chem.Mol, HydrogenMatchResult]:
                - mol_with_h: RDKit molecule with hydrogens
                - match_result: Hydrogen matching result
        """
        device = coords.device
        step_idx = parameters.get("step_idx", -1)
        guidance_step = parameters.get("guidance_step", 0)
        cache_key = (step_idx, guidance_step)

        # Check cache (step + guidance_step composite key)
        if cache_key == self._last_cache_key and self._cached_compute_args is not None:
            return self._cached_compute_args
        
        if not self._static_prepared:
            self.prepare_features(coords, feats)
        if self._n_heavy is None:
            raise RuntimeError("Heavy atom count is not initialized before RDKit build.")

        # Build molecule with hydrogens (expensive operation - cache!)
        mol_with_h = build_rdkit_mol(
            coords=coords,
            feature_cache=self._feature_cache,
            n_heavy=self._n_heavy,
            debug_enabled=self.debug_enabled,
        )

        # Hydrogen matching (moderate cost - cache!)
        match_result = self.ensure_hydrogen_matching(mol_with_h)

        # Export hydrogen structure to PDB (only on first inner iteration to avoid I/O overhead)
        output_dir = parameters.get("output_dir")
        structure_id = parameters.get("structure_id", "structure")
        if output_dir and guidance_step == 0:
            from pathlib import Path
            hydrogen_dir = Path(output_dir) / "predictions" / structure_id / "hydrogen"
            hydrogen_dir.mkdir(parents=True, exist_ok=True)
            pdb_path = hydrogen_dir / f"step_{step_idx:03d}.pdb"
            dump_struct_with_H(
                mol_with_h,
                pdb_path,
                self.debug_enabled,
                match_result=match_result,
            )

        # Update cache (generic data only - no calculator-specific parameters!)
        self._last_cache_key = cache_key
        self._cached_compute_args = (mol_with_h, match_result)

        return mol_with_h, match_result

    def get_hydrogen_pdb_string(self) -> Optional[str]:
        """Get PDB string of the last computed molecule with hydrogens.

        Returns the molecule with explicit hydrogens in PDB format.
        This method uses the cached mol_with_h from the last compute_args() call.

        Returns
        -------
        Optional[str]
            PDB format string of the molecule with hydrogens,
            or None if no molecule has been computed yet.
        """
        if self._cached_compute_args is None:
            return None
        mol_with_h, _ = self._cached_compute_args
        try:
            return Chem.MolToPDBBlock(mol_with_h)
        except Exception:
            # Fallback: remove aromaticity flags (PDB format doesn't store bond orders)
            try:
                mol_copy = Chem.RWMol(mol_with_h)
                for bond in mol_copy.GetBonds():
                    if bond.GetIsAromatic():
                        bond.SetIsAromatic(False)
                        bond.SetBondType(Chem.BondType.SINGLE)
                for atom in mol_copy.GetAtoms():
                    atom.SetIsAromatic(False)
                return Chem.MolToPDBBlock(mol_copy.GetMol())
            except Exception:
                return None

    def compute_function(self, value, *args, compute_derivative=False):
        """
        Compute function for Potential base class framework.
        
        This method is required by the Potential base class but is NOT used
        in our implementation. We override compute() and compute_gradient() directly.
        
        Returns zero energy/gradient.
        """
        if compute_derivative:
            return torch.tensor(0.0, device=value.device), torch.tensor(0.0, device=value.device)
        return torch.tensor(0.0, device=value.device)

    def _compute_three_step_connectivity(
        self,
        adjacency: torch.Tensor,
        two_step: torch.Tensor,
        n_total: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Compute three-step connectivity matrix (1-4 pairs).
        
        Formula: three_step = two_step @ adjacency
        
        Args:
            adjacency: 1-2 bond connectivity matrix [n_total, n_total]
            two_step: 1-3 connectivity matrix [n_total, n_total]
            n_total: Total number of atoms
            device: Target device
        
        Returns:
            three_step: Boolean tensor [n_total, n_total] indicating 1-4 connections
        """
        cache_key = f"three_step_connectivity_{n_total}"
        three_step = self._feature_cache.get(cache_key)

        if three_step is None:
            if adjacency.any():
                # Matrix multiplication to find atoms connected via 3 bonds
                two_step_float = two_step.to(dtype=torch.float32)
                adjacency_float = adjacency.to(dtype=torch.float32)

                three_step = torch.matmul(two_step_float, adjacency_float) > 0
                three_step = three_step.to(device=device)

                # Remove already counted connections
                three_step &= ~adjacency     # Remove 1-2 bonds
                three_step &= ~two_step      # Remove 1-3 bonds
                three_step.fill_diagonal_(False)
            else:
                three_step = torch.zeros_like(adjacency)

            # Cache on GPU (no .cpu() transfer)
            self._feature_cache[cache_key] = three_step

        return three_step

    def _get_base_pairs(
        self,
        mol_with_h: Chem.Mol,
        n_total: int,
        device: torch.device,
        all_coords: torch.Tensor,
        cutoff: float = 12.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate base topology pairs with distance-based pre-filtering.

        Returns both exclusion-applied pairs (for VDW/Electrostatic) and
        pre-exclusion all pairs (for GB solvation). Neighbor search runs once.

        Design: Distance-first approach
        1. Compute distance matrix
        2. Generate pairs within cutoff (12Å default)
        3. Return all pairs (for GB — needs 1-2/1-3 pairs for Born radii)
        4. Apply topology exclusions (1-2, 1-3) → excluded pairs (for VDW/Elec)
        5. Mark 1-4 pairs for scaling

        Args:
            mol_with_h: RDKit Mol with hydrogens
            n_total: Total number of atoms
            device: Target device
            all_coords: Coordinates with hydrogens [batch, n_total, 3]
            cutoff: Distance cutoff in Angstroms (default: 12.0)

        Returns:
            (pair_i, pair_j, is_14_mask, pair_i_all, pair_j_all):
                - pair_i, pair_j: Excluded pairs for VDW/Elec [n_excluded_pairs]
                - is_14_mask: Boolean mask for 1-4 pairs [n_excluded_pairs]
                - pair_i_all, pair_j_all: All neighbor pairs (no exclusions, for GB) [n_all_pairs]
        """
        # Build adjacency matrix (1-2 bonds) - CACHED
        adjacency = self._build_adjacency_matrix_with_hydrogens(n_total, mol_with_h, device)

        # Two-step connectivity (1-3 bonds) - CACHED
        cache_key = f"two_step_connectivity_{n_total}"
        two_step = self._feature_cache.get(cache_key)

        if two_step is None:
            if adjacency.any():
                # Matrix multiplication to find atoms connected via 2 bonds
                adjacency_float = adjacency.to(dtype=torch.float32)
                two_step = torch.matmul(adjacency_float, adjacency_float) > 0
                two_step = two_step.to(device=device)
                two_step &= ~adjacency  # Remove direct bonds (already in adjacency)
                two_step.fill_diagonal_(False)
            else:
                two_step = torch.zeros_like(adjacency)

            # Cache on GPU (no .cpu() transfer)
            self._feature_cache[cache_key] = two_step
        # GPU caching - no transfer needed (else clause removed)

        # Three-step connectivity (1-4 bonds) - CACHED + NEW
        three_step = self._compute_three_step_connectivity(
            adjacency, two_step, n_total, device
        )

        # ========================================
        # Distance-based pair generation (per-sample union)
        # ========================================
        # Each sample may have different nearby pairs due to different conformations.
        # Taking the union ensures no interaction is missed for any sample.
        batch_size = all_coords.shape[0]
        all_pair_i, all_pair_j = [], []
        for s in range(batch_size):
            pi, pj = self._neighbor_searcher.find_pairs(all_coords[s])
            all_pair_i.append(pi)
            all_pair_j.append(pj)

        pair_i_cat = torch.cat(all_pair_i)
        pair_j_cat = torch.cat(all_pair_j)

        # Deduplicate: find_pairs guarantees pair_i < pair_j (upper triangle)
        # so pair_i * n_total + pair_j is a unique key per pair
        pair_keys = pair_i_cat * n_total + pair_j_cat
        unique_keys = torch.unique(pair_keys, sorted=True)
        pair_i = unique_keys // n_total
        pair_j = unique_keys % n_total

        # Pre-exclusion pairs (all neighbors within cutoff, for GB solvation)
        pair_i_all = pair_i
        pair_j_all = pair_j

        # ========================================
        # Topology exclusions (VDW/Electrostatic)
        # ========================================
        # Apply exclusion masks
        bonded_mask = adjacency[pair_i, pair_j]     # 1-2 bonds
        angle_mask = two_step[pair_i, pair_j]       # 1-3 angles

        # Combine exclusions
        valid_mask = ~bonded_mask & ~angle_mask

        if not torch.any(valid_mask):
            # No valid pairs after exclusion - return empty for VDW/Elec, but keep all pairs for GB
            empty = torch.empty(0, dtype=torch.long, device=device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=device)
            print(f"[Final pairs after exclusions: 0")
            return empty, empty, empty_bool, pair_i_all, pair_j_all

        # Apply filter to get valid pairs only
        pair_i = pair_i[valid_mask]
        pair_j = pair_j[valid_mask]

        # Generate 1-4 mask for valid pairs
        is_14_mask = three_step[pair_i, pair_j]

        return pair_i, pair_j, is_14_mask, pair_i_all, pair_j_all

    def _apply_region_filter(
        self,
        base_pairs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        n_total: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply region-based filtering to base pairs.

        Filters pairs using permissive strategy: keep pair if AT LEAST ONE atom
        is in a target residue.

        Args:
            base_pairs: (pair_i, pair_j, is_14_mask) from _get_base_pairs()
            n_total: Total number of atoms (including hydrogens)
            device: Target device

        Returns:
            (filtered_pair_i, filtered_pair_j, filtered_is_14_mask)
        """
        target_atom_mask = self._feature_cache.get("target_atom_mask")

        if target_atom_mask is None:
            # No filtering - return original pairs
            return base_pairs

        pair_i, pair_j, is_14_mask = base_pairs
        original_pair_count = pair_i.numel()

        # Extend mask from [n_heavy] to [n_total] with zeros for hydrogens
        # Conservative approach: H atoms get False, rely on H-heavy pair filtering
        n_heavy = target_atom_mask.numel()
        mask_extended = torch.zeros(n_total, dtype=torch.bool, device=device)
        mask_extended[:n_heavy] = target_atom_mask

        # Permissive filtering: keep pair if (mask[i] | mask[j])
        pair_mask = mask_extended[pair_i] | mask_extended[pair_j]

        # Apply filter to all three tensors
        filtered_pair_i = pair_i[pair_mask]
        filtered_pair_j = pair_j[pair_mask]
        filtered_is_14_mask = is_14_mask[pair_mask]

        # Performance logging
        filtered_pair_count = filtered_pair_i.numel()
        reduction_pct = 100.0 * (1.0 - filtered_pair_count / max(original_pair_count, 1))
        print(
            f"[AmberNonbondedPotential] Region filtering: {original_pair_count:,} → "
            f"{filtered_pair_count:,} pairs ({reduction_pct:.1f}% reduction)"
        )

        return filtered_pair_i, filtered_pair_j, filtered_is_14_mask

    def _apply_per_pair_capping_and_scatter(
        self,
        raw_gradient: 'RawPairGradient',
        n_atoms_input: int,
        device: torch.device,
        label: str = "",
    ) -> torch.Tensor:
        """Apply centralized per-pair gradient capping and scatter_add.

        This method centralizes the gradient capping logic that was previously
        distributed across VDW and Electrostatic calculators. Capping is applied
        at the per-pair level to preserve Newton's 3rd Law, then scatter_add
        converts to per-atom gradients.

        Workflow:
            1. Stack per-pair gradients: (batch, n_pairs, 3) → (2, batch*n_pairs, 3)
            2. Apply log compression (GradientProtection.log_compress_per_pair)
            3. Replace NaN/Inf values
            4. Unstack and reshape
            5. scatter_add to accumulate per-atom gradients
            6. Pad to match input shape if needed

        Args:
            raw_gradient: RawPairGradient from Calculator
            n_atoms_input: Original input size (may include padding)
            device: Target device
            label: Label for debug logging (e.g., "VDW", "Elec")

        Returns:
            Per-atom gradient tensor [batch, n_atoms_input, 3]
        """
        # Handle early-exit case: calculator returned a plain tensor (0 valid pairs)
        if isinstance(raw_gradient, torch.Tensor):
            return raw_gradient

        grad_pair_i = raw_gradient.grad_pair_i
        grad_pair_j = raw_gradient.grad_pair_j
        pair_i = raw_gradient.pair_i
        pair_j = raw_gradient.pair_j
        n_total = raw_gradient.n_total
        n_heavy = raw_gradient.n_heavy
        batch_size = raw_gradient.batch_size
        had_batch_dim = raw_gradient.had_batch_dim

        dtype = grad_pair_i.dtype

        # ============================================================
        # Step 1: Apply per-pair gradient capping (Newton 3rd Law preserving)
        # ============================================================
        n_pairs = grad_pair_i.shape[1]
        grad_stacked = torch.stack([
            grad_pair_i.reshape(-1, 3),  # (batch*n_pairs, 3)
            grad_pair_j.reshape(-1, 3),  # (batch*n_pairs, 3)
        ], dim=0)  # (2, batch*n_pairs, 3)

        # Apply log compression using AmberPotential parameters
        grad_capped = GradientProtection.log_compress_per_pair(
            grad_stacked,
            threshold=self.per_pair_threshold,
            alpha=self.per_pair_alpha,
            max_cap=self.per_pair_max_cap,
        )

        # Unstack and reshape back
        grad_pair_i_capped = grad_capped[0].reshape(batch_size, n_pairs, 3)
        grad_pair_j_capped = grad_capped[1].reshape(batch_size, n_pairs, 3)

        # Replace NaN/Inf values
        grad_pair_i_capped = GradientProtection.replace_nan_inf(grad_pair_i_capped)
        grad_pair_j_capped = GradientProtection.replace_nan_inf(grad_pair_j_capped)

        # ============================================================
        # Step 2: scatter_add to accumulate per-atom gradients
        # ============================================================
        grad_all_atoms = torch.zeros(batch_size, n_total, 3, device=device, dtype=dtype)

        grad_all_atoms.scatter_add_(
            dim=1,
            index=pair_i.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_i_capped,
        )
        grad_all_atoms.scatter_add_(
            dim=1,
            index=pair_j.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, 3),
            src=grad_pair_j_capped,
        )

        # Extract heavy atom gradients only
        grad_heavy = grad_all_atoms[:, :n_heavy, :]

        # Basic NaN/Inf protection
        grad_heavy = torch.nan_to_num(grad_heavy, nan=0.0, posinf=0.0, neginf=0.0)

        # ============================================================
        # Step 3: Pad to match input shape
        # ============================================================
        if n_atoms_input > n_heavy:
            pad_size = n_atoms_input - n_heavy
            zero_pad = torch.zeros(batch_size, pad_size, 3, device=device, dtype=dtype)
            grad_heavy = torch.cat([grad_heavy, zero_pad], dim=-2)

        # Restore original batch structure
        if not had_batch_dim:
            grad_heavy = grad_heavy.squeeze(0)

        return grad_heavy

    def _prepare_all_coords(
        self,
        coords: torch.Tensor,
        mol_with_h: Chem.Mol,
        n_heavy: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, bool]:
        """Prepare complete coordinate tensor (heavy + hydrogen atoms).

        Combines heavy atom coordinates with hydrogen coordinates from RDKit molecule.
        For batch_size > 1, generates per-sample hydrogen coordinates to avoid
        using sample 0's H positions for all samples.

        Args:
            coords: Heavy atom coordinates (batch, n_heavy, 3) or (n_heavy, 3)
            mol_with_h: RDKit Mol with hydrogens added
            n_heavy: Number of heavy atoms
            device: Target device

        Returns:
            all_coords: Combined coordinates (batch, n_total, 3)
            had_batch_dim: True if input had batch dimension

        Raises:
            ValueError: If coordinate dimensions are invalid
            RuntimeError: If cached rdkit_mol is missing or H count is inconsistent
        """
        # Normalize heavy atom coords to (batch, n_heavy, 3)
        coords_normalized, had_batch_dim = normalize_coords(coords)

        # Remove padding, keep only n_heavy atoms
        coords_heavy = coords_normalized[:, :n_heavy, :]  # [batch, n_heavy, 3]
        batch_size = coords_heavy.shape[0]

        # Per-sample H coordinate generation
        # Each sample has different heavy-atom positions, so H placement must be independent.
        base_mol = self._feature_cache.get("rdkit_mol")
        if base_mol is None:
            raise RuntimeError(
                "_prepare_all_coords: cached 'rdkit_mol' (heavy-atom mol) is None. "
                "Ensure prepare_features() was called before compute_gradient()."
            )

        # Reference H count from sample 0 (topology is identical across samples)
        n_H_expected = mol_with_h.GetNumAtoms() - n_heavy

        h_coords_list = []
        for s in range(batch_size):
            # Copy base mol to protect the cache
            mol_copy = Chem.RWMol(base_mol).GetMol()

            # Overwrite conformer with this sample's heavy-atom coords (2D tensor)
            overwrite_conformer(
                mol=mol_copy,
                coords=coords_heavy[s],  # [n_heavy, 3]
                n_heavy=n_heavy,
            )

            # Add hydrogens with 3D coords based on this sample's geometry
            mol_s_with_h = Chem.AddHs(mol_copy, addCoords=True)
            sanitize_molecule(
                mol=mol_s_with_h,
                label=f"H-add sample {s}",
                debug_enabled=False,
            )

            # Extract H coordinates for this sample
            h_coords_s = extract_hydrogen_coords(mol_s_with_h, n_heavy, device)

            # Topology consistency check
            n_H_s = h_coords_s.shape[0]
            if n_H_s != n_H_expected:
                raise RuntimeError(
                    f"_prepare_all_coords: sample {s} produced {n_H_s} hydrogens, "
                    f"expected {n_H_expected}. Topology inconsistency detected."
                )

            h_coords_list.append(h_coords_s)

        # Stack: list of (n_H, 3) -> (batch, n_H, 3)
        h_coords_batched = torch.stack(h_coords_list, dim=0)
        h_coords_batched = h_coords_batched.to(dtype=coords_heavy.dtype)

        # Concatenate: (batch, n_heavy, 3) + (batch, n_H, 3) -> (batch, n_total, 3)
        all_coords = torch.cat([coords_heavy, h_coords_batched], dim=1)

        return all_coords, had_batch_dim

    # ========================================
    # Topology Methods
    # ========================================

    def _build_bond_pairs_from_topology(
        self,
        n_total: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build 1-2 bonded pairs from cached topology (NO RDKit GetBonds call).

        ★ Key: Reuses data already extracted in prepare_features() ★
        - Heavy-heavy: self._extract_heavy_atom_bonds_from_features(feats) result
        - Heavy-hydrogen: extract_rdkit_hydrogen_info(mol_with_h) result

        Args:
            n_total: Total atoms (n_heavy + n_hydrogen)
            device: Target device

        Returns:
            Bond pairs tensor of shape (n_bonds_total, 2) - all 1-2 connections
        """
        # Check cache first
        cache_key = "bond_pairs_all"
        cached = self._feature_cache.get(cache_key)

        if cached is not None:
            return cached.to(device)

        # Get cached topology data
        bond_pairs = self._feature_cache.get("bond_pairs")  # numpy (n_bonds, 2)
        hh_bonds = torch.from_numpy(bond_pairs).to(dtype=torch.long, device=device)

        hydrogen_info = self._feature_cache.get("rdkit_hydrogen_info") or []
        assert hydrogen_info is not None, "hydrogen_info must be not None"

        h_indices = torch.tensor(
            [h.hydrogen_idx for h in hydrogen_info],
            dtype=torch.long, device=device
        )
        p_indices = torch.tensor(
            [h.parent_idx for h in hydrogen_info],
            dtype=torch.long, device=device
        )

        # Range check mask (vectorized)
        valid_mask = (h_indices < n_total) & (p_indices < n_total)

        if valid_mask.any():
            # Build hydrogen bond pairs (parent, hydrogen)
            hh_bond_tensor = torch.stack([
                p_indices[valid_mask],
                h_indices[valid_mask]
            ], dim=1)

            # Concatenate heavy-heavy and heavy-hydrogen bonds
            bond_tensor = torch.cat([hh_bonds, hh_bond_tensor], dim=0)
        else:
            bond_tensor = hh_bonds

        if bond_tensor.numel() == 0:
            raise RuntimeError("No bonds found in bond_tensor")

        self._feature_cache[cache_key] = bond_tensor

        return bond_tensor

    def _build_adjacency_matrix_with_hydrogens(
        self,
        n_total: int,
        mol_with_h: Chem.Mol,
        device: torch.device,
    ) -> torch.Tensor:
        """Build adjacency matrix (1-2 bonds) from cached topology - CACHED.

        Args:
            n_total: Total atom count (heavy + hydrogen)
            mol_with_h: RDKit molecule (not used, kept for API consistency)
            device: Target device

        Returns:
            Adjacency matrix of shape (n_total, n_total) - bool tensor
        """
        # Check cache first
        cache_key = f"adjacency_matrix_{n_total}"
        cached = self._feature_cache.get(cache_key)

        if cached is not None:
            # GPU caching - no transfer needed
            return cached

        # Get bond pairs from topology (this call is already cached)
        bond_pairs = self._build_bond_pairs_from_topology(n_total, device)

        # Build adjacency matrix
        adjacency = torch.zeros((n_total, n_total), dtype=torch.bool, device=device)

        if bond_pairs.numel() > 0:
            # Create bidirectional indices in a single operation
            # For each bond (i, j), we need both (i, j) and (j, i)
            all_i = torch.cat([bond_pairs[:, 0], bond_pairs[:, 1]], dim=0)
            all_j = torch.cat([bond_pairs[:, 1], bond_pairs[:, 0]], dim=0)

            # Single assignment for both directions
            adjacency[all_i, all_j] = True

        # Diagonal should be False (no self-bonds)
        adjacency.fill_diagonal_(False)

        # Cache on GPU (no .cpu() transfer)
        self._feature_cache[cache_key] = adjacency

        return adjacency

    # ========================================
    # Common Helper Methods (Layer 0)
    # Shared by VDW and Electrostatic calculators
    # ========================================

    def _resolve_n_heavy(self, feats: Dict, coords: torch.Tensor) -> int:
        mask = feats.get("atom_pad_mask")

        if coords.dim() < 2:
            raise ValueError("Coordinate tensor rank must be at least 2.")
        total_atoms = coords.shape[-2]        

        if mask.numel() % total_atoms != 0:
            raise RuntimeError("atom_pad_mask size is incompatible with coordinate atom dimension.")

        per_atom_mask = mask.reshape(-1, total_atoms)[0]

        if per_atom_mask.dtype != torch.bool:
            per_atom_mask = per_atom_mask > 0.5

        n_heavy = int(per_atom_mask.sum().item())
        if n_heavy <= 0:
            raise RuntimeError("atom_pad_mask does not contain any heavy atoms.")
        self._n_heavy = n_heavy
        print(f"[AmberNonbondedPotential] Heavy atoms resolved: {n_heavy}")
        
        return n_heavy

    def _get_ff_topology(self, feats: Dict) -> Dict[Tuple[str, int, str], Any]:
        """Return cached Amber atominfo entries, loading them if necessary."""
        cached = self._feature_cache.get("amber_atominfo")
        if cached is not None:
            return cached

        def _infer_chain_id(path: Any) -> str:
            stem = path.stem  # e.g., chain_A_topology
            parts = stem.split("_")
            if len(parts) >= 3 and parts[0] == "chain":
                return parts[1]
            return "A"

        metadata = feats.get("metadata") or {}
        processed_dir = metadata.get("processed_dir") or metadata.get("processed_path")
        if processed_dir is None and self._processed_dir is not None:
            processed_dir = str(self._processed_dir)

        cached_payloads = self._feature_cache.get("amber_topology_payloads")
        payloads: Dict[str, Any] = (
            cached_payloads if isinstance(cached_payloads, dict) else {}
        )

        if not payloads:
            amber_dir: Optional[Path] = None
            try:
                resolved = _resolve_amber_directory(Path(processed_dir) if processed_dir else None)
                amber_dir = resolved
            except FileNotFoundError:
                amber_dir = None

            if amber_dir is not None and amber_dir.exists():
                json_files = sorted(amber_dir.glob("chain_*_topology.json"))
                if not json_files:
                    default_json = amber_dir / "chain_topology.json"
                    if default_json.exists():
                        json_files = [default_json]

                for json_path in json_files:
                    chain_id = _infer_chain_id(json_path)
                    try:
                        payload = load_amber_topology_payload(amber_dir, chain_id)
                        payloads[chain_id] = payload
                        print(
                            f"[AmberNonbondedPotential] Loaded topology payload for chain {chain_id}:"
                            f" atoms={len(payload.atoms)}, hydrogens={len(payload.hydrogens)}"
                        )
                    except Exception as exc:
                        if self.debug_enabled:
                            print(f"[AmberNonbondedPotential] Failed to load topology artifact {json_path}: {exc}")

        topology_cache: Dict[Tuple[str, int, str], Any] = {}
        for payload in payloads.values():
            topology_cache.update(payload.atoms)

        if topology_cache:
            print(f"[AmberNonbondedPotential] Topology cache size: {len(topology_cache)} entries")

        if not topology_cache and self.debug_enabled:
            print("[AmberNonbondedPotential] Amber topology artifacts unavailable; hydrogen mapping will use defaults")

        self._feature_cache["amber_topology_payloads"] = payloads or None
        self._feature_cache["amber_atominfo"] = topology_cache
        return topology_cache

    def _calculate_amber_hydrogen_counts(self) -> Dict[Tuple[str, int, str], int]:
        """Calculate expected hydrogen count for each heavy atom from Amber topology.

        Returns:
            Dictionary mapping (chain_id, residue_number, atom_name) -> hydrogen_count
            Note: residue_number is 1-based (as stored in Amber topology)
        """
        h_counts: Dict[Tuple[str, int, str], int] = {}
        payloads: Dict[str, Any] = self._feature_cache.get("amber_topology_payloads") or {}

        total_hydrogens = 0
        for chain_id, payload in payloads.items():
            # payload.hydrogens structure: {hydrogen_key: parent_key}
            # We need to reverse map: {parent_key: count_of_hydrogens}
            for hydrogen_key, parent_key in payload.hydrogens.items():
                if parent_key not in h_counts:
                    h_counts[parent_key] = 0
                h_counts[parent_key] += 1
                total_hydrogens += 1

        if h_counts and self.debug_enabled:
            print(
                f"[AmberNonbondedPotential] Calculated hydrogen counts: "
                f"{len(h_counts)} heavy atoms with {total_hydrogens} total hydrogens"
            )

        return h_counts

    def prepare_features(self, coords: torch.Tensor, feats: Dict) -> None:
        """Load VDW tensors from `feats` and cache them for later use."""
        if self._static_prepared:
            return

        device = coords.device
        n_heavy = self._resolve_n_heavy(feats, coords)        
        self._get_ff_topology(feats)

        # ------------------------------
        # System topology information
        # ------------------------------
        elements      = _decode_elements(feats, n_heavy)
        atom_names    = _decode_atom_names(feats, n_heavy)
        atom_to_token = _decode_atom_to_token(feats, device, n_heavy)
        chain_ids     = _decode_chain_ids(feats, atom_to_token, n_heavy)        
        residue_indices = atom_to_token.argmax(dim=-1)
        num_residues = int(residue_indices.max().item()) + 1 if residue_indices.numel() > 0 else 0
        residue_names  = _decode_residue_names(feats, num_residues)
        assert num_residues > 0, "Failed to extract residue indices from atom_to_token"

        # Early cache: decoded topology vars (needed by _extract_bonds_from_topology_payload fallback)
        self._feature_cache.update({
            "n_heavy": n_heavy,
            "atom_names": atom_names,
            "chain_ids": chain_ids,
            "residue_indices": residue_indices,
            "residue_names": residue_names,
            "elements": elements,
            "atom_to_token": atom_to_token,
        })

        # Store ligand bond pairs and H params from feats (for VDW-only mode fallback)
        _lbp = feats.get("ligand_bond_pairs")
        if _lbp is not None and _lbp.numel() > 0:
            _lbp_2d = _lbp[0] if _lbp.dim() == 3 else _lbp  # handle batch dim
            self._feature_cache["ligand_bond_pairs"] = _lbp_2d.cpu().numpy().astype(np.int32)
            _lbo = feats.get("ligand_bond_orders")
            if _lbo is not None and _lbo.numel() > 0:
                _lbo_1d = _lbo[0] if _lbo.dim() == 2 else _lbo
                self._feature_cache["ligand_bond_orders"] = _lbo_1d.cpu().numpy()

        _lhp = feats.get("ligand_h_parent_indices")
        if _lhp is not None and _lhp.numel() > 0:
            _lhp_1d = _lhp[0] if _lhp.dim() == 2 else _lhp
            _lhr = feats.get("ligand_h_radii")
            _lhe = feats.get("ligand_h_epsilon")
            _lhc = feats.get("ligand_h_charges")
            if _lhr is not None and _lhe is not None:
                _lhr_1d = _lhr[0] if _lhr.dim() == 2 else _lhr
                _lhe_1d = _lhe[0] if _lhe.dim() == 2 else _lhe
                self._feature_cache["ligand_h_parent_indices"] = _lhp_1d.cpu()
                self._feature_cache["ligand_h_radii"] = _lhr_1d.cpu()
                self._feature_cache["ligand_h_epsilon"] = _lhe_1d.cpu()
                if _lhc is not None and _lhc.numel() > 0:
                    _lhc_1d = _lhc[0] if _lhc.dim() == 2 else _lhc
                    self._feature_cache["ligand_h_charges"] = _lhc_1d.cpu()
                    if self.debug_enabled:
                        n_nz = int((_lhc_1d.abs() > 1e-6).sum().item())
                        print(f"[AmberNonbondedPotential] Ligand H charges cached: {len(_lhc_1d)} entries, {n_nz} non-zero")

        # bond (i, j) pairs are extracted from the topology
        bond_pairs = self._extract_heavy_atom_bonds_from_features(feats)

        # Merge ligand bonds into bond_pairs (fixes PRIMARY path where
        # amber_bond_atom_index contains protein-only bonds, causing ligand
        # 1-2/1-3 pairs to be missing from the exclusion adjacency matrix)
        _lig_bp_merge = self._feature_cache.get("ligand_bond_pairs")
        if _lig_bp_merge is not None and len(_lig_bp_merge) > 0:
            existing = set(map(tuple, bond_pairs.tolist()))
            new_bonds = [p for p in _lig_bp_merge if tuple(p) not in existing]
            if new_bonds:
                bond_pairs = np.concatenate(
                    [bond_pairs, np.array(new_bonds, dtype=np.int32)], axis=0
                )

        # infer_bond_orders infers the bond orders from the bond pairs
        bond_orders, aromatic_bond, conjugated_bond = infer_bond_orders(
            bonds=bond_pairs,
            residue_indices=residue_indices,
            residue_names=residue_names,
            atom_names=atom_names,
            mol_dir=self._mol_dir,
            template_cache=self._residue_bond_templates,
        )

        # Override ligand bond orders with SMILES-derived values (infer_bond_orders returns 1.0
        # for unknown residues; ligand atoms have correct orders from extract_full_params)
        _lig_bp_np = self._feature_cache.get("ligand_bond_pairs")
        _lig_bo_np = self._feature_cache.get("ligand_bond_orders")
        if _lig_bp_np is not None and _lig_bo_np is not None and len(_lig_bp_np) > 0:
            # Build global-pair → index in bond_pairs lookup
            bp_lookup: Dict[tuple, int] = {}
            for m, (pi, pj) in enumerate(bond_pairs):
                bp_lookup[(int(pi), int(pj))] = m
            for k, (li, lj) in enumerate(_lig_bp_np):
                lig_order = float(_lig_bo_np[k])
                key = (min(int(li), int(lj)), max(int(li), int(lj)))
                idx = bp_lookup.get(key)
                if idx is not None:
                    bond_orders[idx] = lig_order
                    if abs(lig_order - 1.5) < 0.1:  # aromatic
                        aromatic_bond.append(key)

        if self.debug_enabled:
            print(f"[AmberNonbondedPotential] bonds: {bond_pairs.shape[0]}, non-default orders: {(bond_orders != 1.0).sum()}")

        # -----------------------------
        # VDW feature tensors
        # -----------------------------
        # prepare_tensor, ensure_1d imported at top-level from boltz.model.potentials.helper
        atom_indices = prepare_tensor(
            feats.get("amber_vdw_atom_indices"), torch.long, "amber_vdw_atom_indices"
        )
        vdw_radii = prepare_tensor(
            feats.get("amber_vdw_radii"), torch.float32, "amber_vdw_radii"
        )
        vdw_epsilon = prepare_tensor(
            feats.get("amber_vdw_epsilon"), torch.float32, "amber_vdw_epsilon"
        )

        has_vdw_data = (vdw_radii is not None and vdw_epsilon is not None
                       and vdw_radii.numel() > 0 and vdw_epsilon.numel() > 0)

        # Auto-detect logic for enable_vdw (same pattern as electrostatic)
        if self.enable_vdw is None:
            # Auto-detect: enable if VDW data exists
            if has_vdw_data:
                print("[AmberNonbondedPotential] Auto-detect: VDW data found → enabling VDW")
                self.enable_vdw = True
            else:
                print("[AmberNonbondedPotential] Auto-detect: No VDW data → disabling VDW")
                self.enable_vdw = False
        elif self.enable_vdw is True and not has_vdw_data:
            # Explicitly enabled but no data → error
            assert False, "[AmberNonbondedPotential] enable_vdw=True but no VDW features found in featurizer!"
        # else: enable_vdw=False → do nothing (VDW disabled)

        if has_vdw_data:
            vdw_radii = ensure_1d(vdw_radii.to(device))
            vdw_epsilon = ensure_1d(vdw_epsilon.to(device))
            atom_indices = ensure_1d(atom_indices.to(device))

            # Sanity checks (only if features exist)
            if atom_indices.numel() != vdw_radii.numel() or atom_indices.numel() != vdw_epsilon.numel():
                raise ValueError(
                    "Inconsistent VDW feature lengths: indices, radii, epsilon must align one-to-one."
                )
            if (atom_indices < 0).any() or (atom_indices >= n_heavy).any():
                raise ValueError(
                    f"VDW atom indices out of range (0-{n_heavy-1}). Received indices: {atom_indices.tolist()[:5]}"
                )
        else:
            # No VDW data - create empty tensors
            vdw_radii = torch.empty(0, dtype=torch.float32, device=device)
            vdw_epsilon = torch.empty(0, dtype=torch.float32, device=device)
            atom_indices = torch.empty(0, dtype=torch.long, device=device)

        # -----------------------------
        # Electrostatic charges (with auto-detection support)
        # -----------------------------
        charge_atom_indices = prepare_tensor(
            feats.get("amber_atom_indices"), torch.long, "amber_atom_indices"
        )
        heavy_atom_charges = prepare_tensor(
            feats.get("amber_atom_charges"), torch.float32, "amber_atom_charges"
        )

        has_charge_data = (heavy_atom_charges is not None and charge_atom_indices is not None
                          and heavy_atom_charges.numel() > 0 and charge_atom_indices.numel() > 0)

        # Auto-detect logic for enable_electrostatic
        if self.enable_electrostatic is None:
            # Auto-detect: enable if charge data exists
            if has_charge_data:
                print("[AmberNonbondedPotential] Auto-detect: Charge data found → enabling electrostatic")
                self.enable_electrostatic = True
            else:
                print("[AmberNonbondedPotential] Auto-detect: No charge data → disabling electrostatic")
                self.enable_electrostatic = False
        elif self.enable_electrostatic is True and not has_charge_data:
            # Explicitly enabled but no data → error
            assert False, "[AmberNonbondedPotential] enable_electrostatic=True but no charges found in featurizer!"
        # else: enable_electrostatic=False → do nothing (electrostatic disabled)

        if has_charge_data:
            heavy_atom_charges = ensure_1d(heavy_atom_charges.to(device))
            charge_atom_indices = ensure_1d(charge_atom_indices.to(device))

            # Validation
            if charge_atom_indices.numel() != heavy_atom_charges.numel():
                print(
                    f"[AmberNonbondedPotential] WARNING: Charge indices/values mismatch: "
                    f"{charge_atom_indices.numel()} vs {heavy_atom_charges.numel()}"
                )
            if (charge_atom_indices < 0).any() or (charge_atom_indices >= n_heavy).any():
                print(
                    f"[AmberNonbondedPotential] WARNING: Charge atom indices out of range (0-{n_heavy-1})"
                )
        else:
            # No charge data - create empty tensors
            heavy_atom_charges = torch.empty(0, dtype=torch.float32, device=device)
            charge_atom_indices = torch.empty(0, dtype=torch.long, device=device)

        # --------------------------------
        # Calculate Amber hydrogen counts
        # --------------------------------
        amber_h_counts = self._calculate_amber_hydrogen_counts()

        # -----------------------------
        # Target residue mask for region-based filtering
        # -----------------------------
        res_token = feats.get("amber_res_token", None)
        target_atom_mask = None

        if res_token is not None and res_token.numel() > 0:  # Tensor check
            # Handle batch dimension: [B, 2, N_target] -> [2, N_target]
            if res_token.dim() == 3:
                res_token = res_token[0]

            n_target = res_token.shape[1]  # Shape: (2, N_target)
            print(f"[AmberNonbondedPotential] Region filtering: {n_target} target residues specified")

            # Extract chain_idx and res_idx from Tensor (Row 0: chain_idx, Row 1: res_idx)
            target_chain_indices = res_token[0].cpu().numpy()  # (N_target,)
            target_res_indices = res_token[1].cpu().numpy()  # (N_target,)

            # Build target residue set: {(chain_idx, res_idx), ...}
            target_residues = set()
            for chain_idx, res_idx in zip(target_chain_indices, target_res_indices):
                target_residues.add((int(chain_idx), int(res_idx)))

            # For logging, convert chain_idx to chain_id for display
            target_residues_display = []
            for chain_idx, res_idx in sorted(target_residues):
                chain_id = chr(ord("A") + (chain_idx % 26))
                target_residues_display.append((chain_id, res_idx))

            print(f"[AmberNonbondedPotential]   Target residues: {target_residues_display}")

            # Get chain_idx for each atom using asym_id
            asym_id = feats.get("asym_id")
            if asym_id.dim() == 2:
                asym_id = asym_id[0]

            atom_to_token_data = atom_to_token
            token_indices = atom_to_token_data[:n_heavy].argmax(dim=-1).to(dtype=torch.long)
            atom_chain_indices = asym_id.to(dtype=torch.long).index_select(0, token_indices)

            # Create atom-level mask [n_heavy]
            target_atom_mask_list = []

            for atom_idx in range(n_heavy):
                # Get atom's chain index and residue
                atom_chain_idx = int(atom_chain_indices[atom_idx].item())
                atom_res = int(residue_indices[atom_idx].item()) if atom_idx < len(residue_indices) else None

                # Check if atom belongs to a target residue
                is_target = (atom_chain_idx, atom_res) in target_residues
                target_atom_mask_list.append(is_target)

            target_atom_mask = torch.tensor(target_atom_mask_list, dtype=torch.bool, device=device)

            # Debug logging: verify 0-based indexing alignment
            num_target_atoms = target_atom_mask.sum().item()
            print(f"[AmberNonbondedPotential]   Target atoms: {num_target_atoms}/{n_heavy} ({100.0*num_target_atoms/n_heavy:.1f}%)")

            # Sample verification (first 3 target atoms)
            target_atom_indices = torch.where(target_atom_mask)[0]
            if len(target_atom_indices) > 0:
                print(f"[AmberNonbondedPotential]   Sample target atoms (first 3):")
                for i in range(min(3, len(target_atom_indices))):
                    idx = int(target_atom_indices[i].item())
                    atom_chain_idx = int(atom_chain_indices[idx].item())
                    atom_chain_id = chr(ord("A") + (atom_chain_idx % 26))
                    atom_res = int(residue_indices[idx].item())
                    atom_name = atom_names[idx] if idx < len(atom_names) else "???"
                    print(f"[AmberNonbondedPotential]     Atom {idx}: chain={atom_chain_id} (idx={atom_chain_idx}), res={atom_res}, name={atom_name}")
        else:
            print("[AmberNonbondedPotential] No res_token specified - using all atoms")

        self._feature_cache.update(
            {
                "n_heavy": n_heavy,
                "atom_indices": atom_indices,
                "elements": elements,
                "vdw_radii": vdw_radii,
                "vdw_epsilon": vdw_epsilon,
                "atom_to_token": atom_to_token,
                "residue_indices": residue_indices,
                "atom_names": atom_names,
                "residue_names": residue_names,
                "chain_ids": chain_ids,
                "bond_pairs": bond_pairs,
                "bond_orders": bond_orders,
                "aromatic_bond": aromatic_bond,
                "conjugated_bond": conjugated_bond,
                "rdkit_mol": None,
                "amber_atominfo": self._feature_cache.get("amber_atominfo"),
                "amber_expected_h_counts": amber_h_counts,
                # Electrostatic charges (for ElectrostaticCalculator)
                "heavy_atom_charges": heavy_atom_charges,
                "charge_atom_indices": charge_atom_indices,
                # Region-based filtering
                "target_atom_mask": target_atom_mask,
            }
        )
        self._static_prepared = True

        vdw_entries = int(atom_indices.numel()) if atom_indices is not None else 0
        print(
            f"[AmberNonbondedPotential] VDW cache prepared: heavy={n_heavy}, vdw_entries={vdw_entries}, bonds={int(bond_pairs.shape[0])}"
        )

        if self.debug_enabled:
            print(
                "[AmberNonbondedPotential] cache ready:",
                {
                    "n_heavy": n_heavy,
                    "vdw_entries": int(atom_indices.numel()) if atom_indices is not None else 0,
                    "bond_pairs": int(bond_pairs.shape[0]),
                },
            )

    def _extract_bonds_from_topology_payload(self) -> np.ndarray:
        """Protein heavy-atom bonds from AmberTopologyPayload (protein only).

        Used when amber_bond_atom_index is absent (VDW-only mode).
        Ligand bonds are NOT included here — they are merged separately
        in prepare_features() after this call returns.
        Requires feature_cache to contain decoded topology (set early in prepare_features).
        """
        payloads: Dict[str, Any] = self._feature_cache.get("amber_topology_payloads") or {}

        if not payloads:
            return np.zeros((0, 2), dtype=np.int32)

        n_heavy = self._feature_cache.get("n_heavy", 0)
        chain_ids = self._feature_cache.get("chain_ids") or []
        atom_names = self._feature_cache.get("atom_names") or []
        residue_indices = self._feature_cache.get("residue_indices")
        if residue_indices is None:
            return np.zeros((0, 2), dtype=np.int32)

        # Build (chain_id, per_chain_res_number, atom_name_upper) → global_atom_index
        chain_first_res: Dict[str, int] = {}
        for i in range(n_heavy):
            cid = chain_ids[i] if i < len(chain_ids) else ""
            res_idx = int(residue_indices[i].item())
            if cid not in chain_first_res:
                chain_first_res[cid] = res_idx

        lookup: Dict[tuple, int] = {}
        for i in range(n_heavy):
            cid = chain_ids[i] if i < len(chain_ids) else ""
            res_idx = int(residue_indices[i].item())
            aname = (atom_names[i] if i < len(atom_names) else "?").upper()
            per_chain_res = res_idx - chain_first_res.get(cid, 0) + 1
            lookup[(cid, per_chain_res, aname)] = i

        # Protein bonds from AmberTopologyPayload
        bond_set: set[tuple[int, int]] = set()
        for chain_id, payload in payloads.items():
            for atom_key, neighbors in payload.bonds.items():
                # Normalize atom name to upper for lookup
                norm_key = (atom_key[0], atom_key[1], atom_key[2].upper())
                idx_i = lookup.get(norm_key)
                if idx_i is None:
                    continue
                for neighbor_key in neighbors:
                    norm_nb = (neighbor_key[0], neighbor_key[1], neighbor_key[2].upper())
                    idx_j = lookup.get(norm_nb)
                    if idx_j is None or idx_j <= idx_i:
                        continue  # upper triangle; H not in lookup → skipped
                    bond_set.add((idx_i, idx_j))

        if not bond_set:
            print("[AmberNonbondedPotential] _extract_bonds_from_topology_payload: no protein bonds found")
            return np.zeros((0, 2), dtype=np.int32)

        arr = np.array(sorted(bond_set), dtype=np.int32)
        print(
            f"[AmberNonbondedPotential] _extract_bonds_from_topology_payload: "
            f"{len(arr)} protein topology bonds"
        )
        return arr

    def _extract_heavy_atom_bonds_from_features(self, feats: Dict) -> Any:
        n_heavy = self._n_heavy
        if "amber_bond_atom_index" not in feats or feats["amber_bond_atom_index"] is None:
            # VDW-only mode: use AmberTopologyPayload bonds + ligand bonds from feature_cache
            return self._extract_bonds_from_topology_payload()

        bonds = feats["amber_bond_atom_index"] # [B, 2, n_bonds]
        if bonds.dim() == 3:
            bonds = bonds[0]
        if bonds.dim() != 2:
            return np.zeros((0, 2), dtype=np.int32)
        
        if bonds.shape[0] != 2 and bonds.shape[1] == 2:
            bonds = bonds.T
        if bonds.shape[0] != 2:
            return np.zeros((0, 2), dtype=np.int32)

        valid_mask = (bonds >= 0) & (bonds < n_heavy)
        valid_mask = valid_mask.all(dim=0)
        if valid_mask.numel() == 0 or not valid_mask.any():
            raise RuntimeError("No valid bonds found in amber_bond_atom_index")

        bonds_valid = bonds[:, valid_mask].T
        bonds_sorted = torch.sort(bonds_valid, dim=1).values

        bond_array = bonds_sorted.cpu().numpy().astype(np.int32)
        order = np.lexsort((bond_array[:, 1], bond_array[:, 0]))
        return bond_array[order]

    
    # ========================================
    # Hydrogen Matching Methods: Hydrogen topology validation
    # ========================================
    def ensure_hydrogen_matching(
        self,
        mol_with_h: Chem.Mol,
        *,
        force: bool = False,
    ) -> Any:
        """Ensure hydrogen matching between RDKit and Amber topology.
        
        Args:
            mol_with_h: RDKit molecule with hydrogens already added
            force: Force re-matching even if cached result exists
            
        Returns:
            HydrogenMatchResult with matching information
        """
        if not force:
            cached = self._feature_cache.get("hydrogen_match_result")
            if cached is not None:
                return cached

        if self.debug_enabled:
            print(
                "[AmberNonbondedPotential] Hydrogen matching start: "
                f"atoms={mol_with_h.GetNumAtoms()} bonds={mol_with_h.GetNumBonds()}"
            )

        
        hydrogen_info = extract_rdkit_hydrogen_info(
            mol_with_h,
            default_residue="UNK",
            debug=self.debug_enabled,
        )

        connectivity = _construct_rdkit_bond_connectivity(mol_with_h, hydrogen_info)

        payloads: Dict[str, Any] = self._feature_cache.get("amber_topology_payloads") or {}

        matches: Dict[int, Any] = {}
        unmatched_rdkit: Dict[int, Any] = {}
        unmatched_amber: set[Tuple[str, int, str]] = set()
        matched_ids: set[int] = set()

        for chain_id, payload in payloads.items():
            chain_records = {key: records for key, records in connectivity.items() if key[0] == chain_id}
            if not chain_records:
                continue

            result = match_rdkit_hydrogens(payload, chain_records, strict=False)
            matches.update(result.matches)
            matched_ids.update(result.matches.keys())
            for record in result.unmatched_rdkit:
                if record.hydrogen_idx not in unmatched_rdkit:
                    unmatched_rdkit[record.hydrogen_idx] = record
            unmatched_amber.update(result.unmatched_amber)

        for parent_key, records in connectivity.items():
            for record in records:
                if record.hydrogen_idx in matched_ids:
                    continue
                if record.hydrogen_idx not in unmatched_rdkit:
                    unmatched_rdkit[record.hydrogen_idx] = record

        # Ligand H VDW+charge matching: parent global idx가 GAFF lookup에 있으면 ligand H
        # chain 순서에 무관하게 동작 (protein-ligand-protein 등 임의 배치 지원)
        lig_h_parents = self._feature_cache.get("ligand_h_parent_indices")
        lig_h_radii_c = self._feature_cache.get("ligand_h_radii")
        lig_h_eps_c = self._feature_cache.get("ligand_h_epsilon")
        lig_h_charges_c = self._feature_cache.get("ligand_h_charges")

        if lig_h_parents is not None and lig_h_radii_c is not None and lig_h_eps_c is not None:
            import types

            # Build lookup: parent_global_idx → (r_vdw, epsilon, charge)
            lig_h_param_by_parent: dict[int, tuple[float, float, float]] = {}
            for k in range(len(lig_h_parents)):
                pidx = int(lig_h_parents[k].item())
                h_charge = 0.0
                if lig_h_charges_c is not None and k < len(lig_h_charges_c):
                    h_charge = float(lig_h_charges_c[k].item())
                lig_h_param_by_parent[pidx] = (
                    float(lig_h_radii_c[k].item()),
                    float(lig_h_eps_c[k].item()),
                    h_charge,
                )

            n_matched_lig_h = 0
            for atom in mol_with_h.GetAtoms():
                if atom.GetAtomicNum() != 1:
                    continue
                h_idx = atom.GetIdx()
                if h_idx in matches:
                    continue  # already matched as protein H
                neighbors = atom.GetNeighbors()
                if not neighbors:
                    continue
                parent_idx = neighbors[0].GetIdx()
                if parent_idx in lig_h_param_by_parent:
                    r_vdw, eps, h_charge = lig_h_param_by_parent[parent_idx]
                    matches[h_idx] = types.SimpleNamespace(
                        r_vdw=r_vdw, epsilon=eps, charge=h_charge, name="H",
                        gb_radius=1.20,  # default H Born radius (mbondi2)
                    )
                    n_matched_lig_h += 1
            if self.debug_enabled:
                print(f"[AmberNonbondedPotential] Ligand H VDW+charge: {n_matched_lig_h} atoms matched via GAFF params")

        result = HydrogenMatchResult(
            matches=matches,
            unmatched_rdkit=list(unmatched_rdkit.values()),
            unmatched_amber=list(unmatched_amber),
        )

        self._feature_cache["rdkit_hydrogen_info"] = hydrogen_info or None
        self._feature_cache["rdkit_hydrogen_connectivity"] = connectivity or None
        self._feature_cache["hydrogen_match_result"] = result

        return result

