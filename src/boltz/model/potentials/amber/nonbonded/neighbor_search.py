"""
Neighbor search algorithms for nonbonded interactions.

This module provides efficient neighbor search implementations with a unified
abstract interface (NeighborSearch ABC) and three concrete implementations:

1. TorchClusterSearch (recommended):
   - Optimized CUDA kernel via torch_cluster.radius
   - O(N) complexity, 2-3x faster than alternatives on GPU

2. CellLinkedListSearch (fallback):
   - Pure PyTorch O(N) implementation
   - For environments without torch_cluster

3. BruteForceSearch (small systems):
   - Simple O(N²) approach via torch.cdist
   - Best for systems < 10,000 atoms due to minimal overhead

Performance (RTX 3090, 20K atoms, cutoff=12Å):
    | Method        | Time   | Memory  | Speedup |
    |---------------|--------|---------|---------|
    | brute         | 17.6ms | 2,396MB | 1.0x    |
    | cll           | 10.5ms | 2,024MB | 1.68x   |
    | torch_cluster |  8.0ms |   885MB | 2.22x   |

Usage:
    # Factory pattern (recommended)
    searcher = NeighborSearchFactory.create(method="auto", cutoff=12.0)
    pair_i, pair_j = searcher.find_pairs(coords)

    # Direct instantiation
    searcher = TorchClusterSearch(cutoff=12.0)
    pair_i, pair_j = searcher.find_pairs(coords)

    # Convenience function (backward compatible)
    pair_i, pair_j = find_neighbor_pairs(coords, cutoff=12.0, method="auto")
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Tuple, Union

import torch

# Type aliases for clarity
PairIndices = Tuple[torch.Tensor, torch.Tensor]
PairIndicesWithDistances = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]

# Try to import torch_cluster for optimized radius search
try:
    from torch_cluster import radius as torch_cluster_radius
    TORCH_CLUSTER_AVAILABLE = True
except ImportError:
    TORCH_CLUSTER_AVAILABLE = False


# =============================================================================
# Abstract Base Class
# =============================================================================

class NeighborSearch(ABC):
    """
    Abstract base class for neighbor search algorithms.

    All implementations must find atom pairs within a specified cutoff distance.
    Results are guaranteed to be in upper-triangle format (pair_i < pair_j).

    Data Flow:
        Input:  coords [n_atoms, 3] - Atomic coordinates (float32)
        Output: (pair_i, pair_j) - Pair indices (long tensors)
                pair_i[k] < pair_j[k] for all k (upper triangle invariant)

    Attributes:
        cutoff: Distance cutoff in Angstroms for pair interactions
    """

    def __init__(self, cutoff: float = 12.0):
        """
        Initialize neighbor search with cutoff distance.

        Args:
            cutoff: Distance cutoff in Angstroms (default: 12.0)
        """
        if cutoff <= 0:
            raise ValueError(f"cutoff must be positive, but got {cutoff}")
        self.cutoff = cutoff

    @abstractmethod
    def find_pairs(self, coords: torch.Tensor) -> PairIndices:
        """
        Find all atom pairs within cutoff distance.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i: First atom indices [n_pairs] (long)
            pair_j: Second atom indices [n_pairs] (long)

        Invariant:
            pair_i[k] < pair_j[k] for all k
        """
        raise NotImplementedError

    def find_pairs_with_distances(self, 
        coords: torch.Tensor
    ) -> PairIndicesWithDistances:
        """
        Find all atom pairs within cutoff distance, including distances.

        Default implementation calls find_pairs() and computes distances.
        Subclasses may override for efficiency if distances are computed internally.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i: First atom indices [n_pairs] (long)
            pair_j: Second atom indices [n_pairs] (long)
            distances: Pair distances [n_pairs] (float)
        """
        pair_i, pair_j = self.find_pairs(coords)

        if pair_i.numel() > 0:
            distances = torch.norm(coords[pair_i] - coords[pair_j], dim=-1)
        else:
            distances = torch.empty(0, dtype=coords.dtype, device=coords.device)

        return pair_i, pair_j, distances

    @staticmethod
    def _ensure_upper_triangle(
        pair_i: torch.Tensor, pair_j: torch.Tensor
    ) -> PairIndices:
        """
        Ensure pair indices satisfy pair_i < pair_j (upper triangle format).

        Args:
            pair_i: First atom indices [n_pairs]
            pair_j: Second atom indices [n_pairs]

        Returns:
            Reordered (pair_i, pair_j) with pair_i < pair_j
        """
        swap = pair_i > pair_j
        new_i = torch.where(swap, pair_j, pair_i)
        new_j = torch.where(swap, pair_i, pair_j)
        return new_i, new_j


# =============================================================================
# Concrete Implementations
# =============================================================================

class BruteForceSearch(NeighborSearch):
    """
    O(N²) brute force neighbor search using torch.cdist.

    Best for small systems (< 10,000 atoms) where the overhead of more
    sophisticated algorithms isn't worth it.

    Algorithm:
        1. Compute N×N distance matrix with torch.cdist: O(N²)
        2. Apply cutoff mask and extract upper triangle: O(N²)
        3. Return pair indices: O(n_pairs)

    Memory: O(N²) for distance matrix
    """

    def find_pairs(self, coords: torch.Tensor) -> PairIndices:
        """
        Find pairs using full distance matrix computation.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i, pair_j: Pair indices with pair_i < pair_j
        """
        # Compute full distance matrix: [1, n_atoms, n_atoms] -> [n_atoms, n_atoms]
        distances_matrix = torch.cdist(
            coords.unsqueeze(0), coords.unsqueeze(0)
        )[0]

        # Upper triangle within cutoff
        mask = torch.triu(distances_matrix < self.cutoff, diagonal=1)
        pair_i, pair_j = torch.where(mask)

        return pair_i, pair_j

    def find_pairs_with_distances(
        self, coords: torch.Tensor
    ) -> PairIndicesWithDistances:
        """
        Find pairs with distances (optimized: reuse distance matrix).

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i, pair_j, distances: Pair indices and distances
        """

        distances_matrix = torch.cdist(
            coords.unsqueeze(0), coords.unsqueeze(0)
        )[0]

        mask = torch.triu(distances_matrix < self.cutoff, diagonal=1)
        pair_i, pair_j = torch.where(mask)
        distances = distances_matrix[pair_i, pair_j]

        return pair_i, pair_j, distances


class TorchClusterSearch(NeighborSearch):
    """
    Optimized neighbor search using torch_cluster.radius CUDA kernel.

    This is the fastest method when torch_cluster is available.
    2-3x faster than alternatives with lower memory usage.

    Algorithm:
        1. Call torch_cluster.radius() for GPU-accelerated search: O(N)
        2. Filter self-loops and ensure upper triangle: O(n_edges)

    Memory: O(n_edges) - no distance matrix

    Raises:
        ImportError: If torch_cluster is not installed
    """

    def __init__(self, cutoff: float = 12.0):
        """
        Initialize TorchClusterSearch.

        Args:
            cutoff: Distance cutoff in Angstroms (default: 12.0)

        Raises:
            ImportError: If torch_cluster is not available
        """
        if not TORCH_CLUSTER_AVAILABLE:
            raise ImportError(
                "torch_cluster is not installed. "
                "Install with: pip install torch-cluster"
            )
        super().__init__(cutoff)

    def _estimate_max_neighbors(self, n_atoms: int) -> int:
        """
        Estimate maximum neighbors per atom based on protein-like density.

        For globular proteins: ~0.11 atoms/ų
        Volume of sphere: (4/3)πr³
        Expected neighbors: density × volume × safety_margin

        Args:
            n_atoms: Number of atoms in the system

        Returns:
            Estimated max neighbors (clamped to [64, n_atoms-1])
        """
        sphere_volume = (4 / 3) * math.pi * (self.cutoff ** 3)
        expected_neighbors = int(0.11 * sphere_volume * 1.5)  # 50% margin
        return max(64, min(expected_neighbors, n_atoms - 1))

    def find_pairs(self, coords: torch.Tensor) -> PairIndices:
        """
        Find pairs using torch_cluster.radius.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i, pair_j: Pair indices with pair_i < pair_j
        """
        n_atoms = coords.shape[0]
        max_num_neighbors = self._estimate_max_neighbors(n_atoms)

        # radius() returns edge_index [2, n_edges] with both directions
        edge_index = torch_cluster_radius(
            coords, coords, r=self.cutoff,
            max_num_neighbors=max_num_neighbors
        )

        source = edge_index[0]
        target = edge_index[1]

        # Remove self-loops and keep upper triangle
        mask = source < target
        return source[mask], target[mask]


class CellLinkedListSearch(NeighborSearch):
    """
    O(N) Cell Linked List for efficient neighbor search.

    Uses sorting-based cell assignment with padded batch processing
    to minimize Python loops while maintaining O(N) memory complexity.

    Algorithm:
        Phase 1: Cell Assignment - O(N)
            Assign each atom to a 3D grid cell based on position
        Phase 2: Sort & Build Index - O(N log N)
            Sort atoms by cell ID, build cell boundary table
        Phase 3: Generate Pairs - O(N × density)
            Process same-cell and neighbor-cell pairs with vectorized ops
        Phase 4: Concatenate Results - O(n_pairs)

    Memory: O(N) - no N×N distance matrix

    Attributes:
        cutoff: Distance cutoff for pair interactions
        cell_size: Size of each cell (= cutoff for optimal efficiency)
    """

    def __init__(self, cutoff: float = 12.0):
        """
        Initialize CellLinkedListSearch.

        Args:
            cutoff: Distance cutoff in Angstroms (default: 12.0)
        """
        super().__init__(cutoff)
        self.cell_size = cutoff  # Optimal: cell_size = cutoff

    def find_pairs(self, coords: torch.Tensor) -> PairIndices:
        """
        Find all atom pairs within cutoff distance using Cell Linked List.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            pair_i, pair_j: Pair indices with pair_i < pair_j
        """
        n_atoms = coords.shape[0]
        device = coords.device
        cutoff_sq = self.cutoff ** 2

        # Edge case: very small systems
        if n_atoms < 2:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )

        # Phase 1: Cell Assignment
        cell_data = self._assign_cells(coords)

        # Phase 2: Sort & Build Index
        cell_index = self._build_cell_index(cell_data, n_atoms, device)

        # Phase 3: Generate Pairs
        all_pairs_i = []
        all_pairs_j = []

        # 3a. Same-cell pairs
        self._process_same_cell_pairs(
            cell_index, cutoff_sq, device, all_pairs_i, all_pairs_j
        )

        # 3b. Neighbor-cell pairs
        self._process_neighbor_cell_pairs(
            cell_data, cell_index, cutoff_sq, device, all_pairs_i, all_pairs_j
        )

        # Phase 4: Concatenate Results
        if all_pairs_i:
            pair_i = torch.cat(all_pairs_i)
            pair_j = torch.cat(all_pairs_j)
        else:
            pair_i = torch.empty(0, dtype=torch.long, device=device)
            pair_j = torch.empty(0, dtype=torch.long, device=device)

        return pair_i, pair_j

    # -------------------------------------------------------------------------
    # Phase 1: Cell Assignment
    # -------------------------------------------------------------------------

    def _assign_cells(self, coords: torch.Tensor) -> dict:
        """
        Assign atoms to 3D grid cells.

        Args:
            coords: Atomic coordinates [n_atoms, 3]

        Returns:
            Dictionary containing cell assignment data:
                - cell_id: 1D cell indices [n_atoms]
                - cell_idx_3d: 3D cell indices [n_atoms, 3]
                - n_cells_xyz: Grid dimensions (n_x, n_y, n_z)
        """
        box_min = coords.min(dim=0).values - 1e-6
        box_max = coords.max(dim=0).values + 1e-6

        cell_idx_3d = torch.floor((coords - box_min) / self.cell_size).long()

        n_cells = ((box_max - box_min) / self.cell_size).ceil().long() + 1
        n_cells_x = n_cells[0].item()
        n_cells_y = n_cells[1].item()
        n_cells_z = n_cells[2].item()

        # 1D cell ID for efficient lookup
        cell_id = (
            cell_idx_3d[:, 0] * n_cells_y * n_cells_z +
            cell_idx_3d[:, 1] * n_cells_z +
            cell_idx_3d[:, 2]
        )

        return {
            "cell_id": cell_id,
            "cell_idx_3d": cell_idx_3d,
            "n_cells_xyz": (n_cells_x, n_cells_y, n_cells_z),
            "coords": coords,
        }

    # -------------------------------------------------------------------------
    # Phase 2: Sort & Build Index
    # -------------------------------------------------------------------------

    def _build_cell_index(
        self, cell_data: dict, n_atoms: int, device: torch.device
    ) -> dict:
        """
        Sort atoms by cell ID and build cell boundary table.

        Args:
            cell_data: Output from _assign_cells()
            n_atoms: Number of atoms
            device: PyTorch device

        Returns:
            Dictionary containing sorted data and cell boundaries:
                - sorted_idx: Original atom indices in sorted order
                - sorted_coords: Coordinates in sorted order
                - sorted_cell_3d: 3D cell indices in sorted order
                - unique_cell_ids: Unique cell IDs with atoms
                - cell_starts: Start indices for each cell
                - cell_counts: Atom count for each cell
        """
        cell_id = cell_data["cell_id"]
        coords = cell_data["coords"]
        cell_idx_3d = cell_data["cell_idx_3d"]

        sorted_idx = torch.argsort(cell_id)
        sorted_cell_id = cell_id[sorted_idx]
        sorted_coords = coords[sorted_idx]
        sorted_cell_3d = cell_idx_3d[sorted_idx]

        # Find cell boundaries using consecutive differences
        if n_atoms == 1:
            unique_cell_ids = sorted_cell_id
            cell_starts = torch.tensor([0, 1], dtype=torch.long, device=device)
        else:
            diff_mask = torch.ones(n_atoms, dtype=torch.bool, device=device)
            diff_mask[1:] = sorted_cell_id[1:] != sorted_cell_id[:-1]

            boundary_indices = torch.where(diff_mask)[0]
            unique_cell_ids = sorted_cell_id[boundary_indices]

            cell_starts = torch.zeros(
                len(boundary_indices) + 1, dtype=torch.long, device=device
            )
            cell_starts[:-1] = boundary_indices
            cell_starts[-1] = n_atoms

        cell_counts = cell_starts[1:] - cell_starts[:-1]

        return {
            "sorted_idx": sorted_idx,
            "sorted_coords": sorted_coords,
            "sorted_cell_3d": sorted_cell_3d,
            "unique_cell_ids": unique_cell_ids,
            "cell_starts": cell_starts,
            "cell_counts": cell_counts,
        }

    # -------------------------------------------------------------------------
    # Phase 3a: Same-Cell Pairs
    # -------------------------------------------------------------------------

    def _process_same_cell_pairs(
        self,
        cell_index: dict,
        cutoff_sq: float,
        device: torch.device,
        all_pairs_i: list,
        all_pairs_j: list,
    ) -> None:
        """
        Process pairs within the same cell using padded batching.

        Args:
            cell_index: Output from _build_cell_index()
            cutoff_sq: Squared cutoff distance
            device: PyTorch device
            all_pairs_i: List to append pair_i results
            all_pairs_j: List to append pair_j results
        """
        sorted_idx = cell_index["sorted_idx"]
        sorted_coords = cell_index["sorted_coords"]
        cell_starts = cell_index["cell_starts"]
        cell_counts = cell_index["cell_counts"]

        # Only cells with 2+ atoms can have pairs
        multi_atom_cells = torch.where(cell_counts >= 2)[0]
        n_cells = multi_atom_cells.numel()

        if n_cells == 0:
            return

        max_count = cell_counts[multi_atom_cells].max().item()

        # Pad all cells to max_count
        starts = cell_starts[multi_atom_cells]
        counts = cell_counts[multi_atom_cells]

        # Build padded indices: [n_cells, max_count]
        offsets = torch.arange(max_count, device=device).unsqueeze(0)
        indices = starts.unsqueeze(1) + offsets

        # Valid mask (non-padding atoms)
        valid_mask = offsets < counts.unsqueeze(1)
        indices = indices.clamp(max=sorted_idx.numel() - 1)

        # Gather coordinates and indices
        batch_coords = sorted_coords[indices.flatten()].view(n_cells, max_count, 3)
        batch_idx = sorted_idx[indices.flatten()].view(n_cells, max_count)

        # Generate all pair combinations within max_count
        local_i, local_j = torch.triu_indices(
            max_count, max_count, offset=1, device=device
        )
        n_pairs = local_i.numel()

        if n_pairs == 0:
            return

        # Compute squared distances
        coords_i = batch_coords[:, local_i, :]
        coords_j = batch_coords[:, local_j, :]
        diff = coords_i - coords_j
        dist_sq = (diff ** 2).sum(dim=-1)

        # Valid pair mask
        valid_i = valid_mask[:, local_i]
        valid_j = valid_mask[:, local_j]
        pair_valid = valid_i & valid_j

        # Combined mask: valid AND within cutoff
        final_mask = pair_valid & (dist_sq < cutoff_sq)

        if not final_mask.any():
            return

        # Extract valid pairs
        cell_idx, pair_idx = torch.where(final_mask)
        pi = batch_idx[cell_idx, local_i[pair_idx]]
        pj = batch_idx[cell_idx, local_j[pair_idx]]

        # Ensure upper triangle
        pi, pj = self._ensure_upper_triangle(pi, pj)
        all_pairs_i.append(pi)
        all_pairs_j.append(pj)

    # -------------------------------------------------------------------------
    # Phase 3b: Neighbor-Cell Pairs
    # -------------------------------------------------------------------------

    # Half-neighbor offsets (13 directions for asymmetric search)
    _HALF_NEIGHBOR_OFFSETS = [
        [0, 0, 1], [0, 1, -1], [0, 1, 0], [0, 1, 1],
        [1, -1, -1], [1, -1, 0], [1, -1, 1],
        [1, 0, -1], [1, 0, 0], [1, 0, 1],
        [1, 1, -1], [1, 1, 0], [1, 1, 1]
    ]

    def _process_neighbor_cell_pairs(
        self,
        cell_data: dict,
        cell_index: dict,
        cutoff_sq: float,
        device: torch.device,
        all_pairs_i: list,
        all_pairs_j: list,
    ) -> None:
        """
        Process pairs between neighboring cells.

        Uses dense lookup table for O(1) cell existence check.
        All 13 half-neighbor directions processed with vectorized operations.

        Args:
            cell_data: Output from _assign_cells()
            cell_index: Output from _build_cell_index()
            cutoff_sq: Squared cutoff distance
            device: PyTorch device
            all_pairs_i: List to append pair_i results
            all_pairs_j: List to append pair_j results
        """
        unique_cell_ids = cell_index["unique_cell_ids"]
        n_unique_cells = unique_cell_ids.numel()

        if n_unique_cells == 0:
            return

        n_cells_x, n_cells_y, n_cells_z = cell_data["n_cells_xyz"]

        # Build dense lookup table: cell_id -> index in unique_cell_ids
        n_cells_total = n_cells_x * n_cells_y * n_cells_z
        cell_to_idx = torch.full((n_cells_total,), -1, dtype=torch.long, device=device)
        cell_to_idx[unique_cell_ids] = torch.arange(n_unique_cells, device=device)

        # Convert 1D cell IDs to 3D
        cell_3d = torch.zeros(n_unique_cells, 3, dtype=torch.long, device=device)
        cell_3d[:, 0] = unique_cell_ids // (n_cells_y * n_cells_z)
        remainder = unique_cell_ids % (n_cells_y * n_cells_z)
        cell_3d[:, 1] = remainder // n_cells_z
        cell_3d[:, 2] = remainder % n_cells_z

        # Half-neighbor offsets
        half_offsets = torch.tensor(
            self._HALF_NEIGHBOR_OFFSETS, dtype=torch.long, device=device
        )

        # Compute neighbor cell positions: [n_unique_cells, 13, 3]
        neighbor_3d = cell_3d.unsqueeze(1) + half_offsets.unsqueeze(0)

        # Boundary check
        valid = (
            (neighbor_3d[:, :, 0] >= 0) & (neighbor_3d[:, :, 0] < n_cells_x) &
            (neighbor_3d[:, :, 1] >= 0) & (neighbor_3d[:, :, 1] < n_cells_y) &
            (neighbor_3d[:, :, 2] >= 0) & (neighbor_3d[:, :, 2] < n_cells_z)
        )

        # Compute neighbor cell IDs (clamp for invalid cells)
        neighbor_3d_clamped = neighbor_3d.clamp(min=0)
        neighbor_3d_clamped[:, :, 0] = neighbor_3d_clamped[:, :, 0].clamp(max=n_cells_x - 1)
        neighbor_3d_clamped[:, :, 1] = neighbor_3d_clamped[:, :, 1].clamp(max=n_cells_y - 1)
        neighbor_3d_clamped[:, :, 2] = neighbor_3d_clamped[:, :, 2].clamp(max=n_cells_z - 1)

        neighbor_id = (
            neighbor_3d_clamped[:, :, 0] * n_cells_y * n_cells_z +
            neighbor_3d_clamped[:, :, 1] * n_cells_z +
            neighbor_3d_clamped[:, :, 2]
        )

        # Dense lookup
        neighbor_idx = cell_to_idx[neighbor_id.flatten()].view(n_unique_cells, 13)

        # Valid neighbor: within bounds AND exists
        exists = (neighbor_idx >= 0) & valid

        if not exists.any():
            return

        # Extract valid (cell_i, cell_j) pairs
        cell_local_i, direction_idx = torch.where(exists)
        cell_j_indices = neighbor_idx[cell_local_i, direction_idx]

        # Process cell pairs with batching
        self._process_cell_pair_batch(
            cell_index, cell_local_i, cell_j_indices,
            cutoff_sq, device, all_pairs_i, all_pairs_j
        )

    def _process_cell_pair_batch(
        self,
        cell_index: dict,
        cell_i_indices: torch.Tensor,
        cell_j_indices: torch.Tensor,
        cutoff_sq: float,
        device: torch.device,
        all_pairs_i: list,
        all_pairs_j: list,
        chunk_size: int = 10000,
    ) -> None:
        """
        Process cell pairs using chunked padded batching.

        Args:
            cell_index: Output from _build_cell_index()
            cell_i_indices: First cell indices for each pair
            cell_j_indices: Second cell indices for each pair
            cutoff_sq: Squared cutoff distance
            device: PyTorch device
            all_pairs_i: List to append pair_i results
            all_pairs_j: List to append pair_j results
            chunk_size: Number of cell pairs per chunk (memory limit)
        """
        sorted_idx = cell_index["sorted_idx"]
        sorted_coords = cell_index["sorted_coords"]
        cell_starts = cell_index["cell_starts"]
        cell_counts = cell_index["cell_counts"]

        n_total_pairs = cell_i_indices.numel()
        if n_total_pairs == 0:
            return

        # Process in chunks to limit memory
        for start in range(0, n_total_pairs, chunk_size):
            end = min(start + chunk_size, n_total_pairs)

            chunk_cell_i = cell_i_indices[start:end]
            chunk_cell_j = cell_j_indices[start:end]
            n_pairs = chunk_cell_i.numel()

            counts_i = cell_counts[chunk_cell_i]
            counts_j = cell_counts[chunk_cell_j]

            max_i = counts_i.max().item()
            max_j = counts_j.max().item()

            if max_i == 0 or max_j == 0:
                continue

            starts_i = cell_starts[chunk_cell_i]
            starts_j = cell_starts[chunk_cell_j]

            offsets_i = torch.arange(max_i, device=device)
            offsets_j = torch.arange(max_j, device=device)

            indices_i = starts_i.unsqueeze(1) + offsets_i
            indices_j = starts_j.unsqueeze(1) + offsets_j

            valid_i = offsets_i.unsqueeze(0) < counts_i.unsqueeze(1)
            valid_j = offsets_j.unsqueeze(0) < counts_j.unsqueeze(1)

            indices_i = indices_i.clamp(max=sorted_idx.numel() - 1)
            indices_j = indices_j.clamp(max=sorted_idx.numel() - 1)

            coords_i = sorted_coords[indices_i.flatten()].view(n_pairs, max_i, 3)
            coords_j = sorted_coords[indices_j.flatten()].view(n_pairs, max_j, 3)
            idx_i = sorted_idx[indices_i.flatten()].view(n_pairs, max_i)
            idx_j = sorted_idx[indices_j.flatten()].view(n_pairs, max_j)

            # Compute all pairwise distances
            diff = coords_i.unsqueeze(2) - coords_j.unsqueeze(1)
            dist_sq = (diff ** 2).sum(dim=-1)

            pair_valid = valid_i.unsqueeze(2) & valid_j.unsqueeze(1)
            final_mask = pair_valid & (dist_sq < cutoff_sq)

            if not final_mask.any():
                continue

            pair_idx, local_i, local_j = torch.where(final_mask)

            pi = idx_i[pair_idx, local_i]
            pj = idx_j[pair_idx, local_j]

            # Ensure upper triangle
            pi, pj = self._ensure_upper_triangle(pi, pj)
            all_pairs_i.append(pi)
            all_pairs_j.append(pj)


# =============================================================================
# Factory
# =============================================================================

class NeighborSearchFactory:
    """
    Factory for creating NeighborSearch instances.

    Provides automatic method selection based on system size and availability.

    Selection Logic:
        - If torch_cluster available: TorchClusterSearch (always fastest)
        - Else if n_atoms < 10,000: BruteForceSearch (minimal overhead)
        - Else: CellLinkedListSearch (O(N) scaling)
    """

    @staticmethod
    def create(
        method: str = "auto",
        cutoff: float = 12.0,
        n_atoms: int = 0,
    ) -> NeighborSearch:
        """
        Create a NeighborSearch instance.

        Args:
            method: Search method
                - "auto": Automatic selection (recommended)
                - "torch_cluster": Optimized CUDA kernel
                - "cll": Cell Linked List O(N)
                - "brute": O(N²) brute force
            cutoff: Distance cutoff in Angstroms
            n_atoms: Number of atoms (used for "auto" selection)

        Returns:
            NeighborSearch instance

        Raises:
            ImportError: If torch_cluster requested but not available
            ValueError: If unknown method specified
        """
        if method == "auto":
            if TORCH_CLUSTER_AVAILABLE:
                method = "torch_cluster"
            elif n_atoms > 0 and n_atoms < 10000:
                method = "brute"
            else:
                method = "cll"

        if method == "torch_cluster":
            return TorchClusterSearch(cutoff=cutoff)
        elif method == "cll":
            return CellLinkedListSearch(cutoff=cutoff)
        elif method == "brute":
            return BruteForceSearch(cutoff=cutoff)
        else:
            raise ValueError(
                f"Unknown method: {method}. "
                "Use 'auto', 'torch_cluster', 'cll', or 'brute'."
            )


# =============================================================================
# Convenience Function (Backward Compatible)
# =============================================================================

def find_neighbor_pairs(
    coords: torch.Tensor,
    cutoff: float = 12.0,
    method: str = "auto",
) -> PairIndices:
    """
    Find all atom pairs within cutoff distance.

    This is a convenience function that creates a NeighborSearch instance
    and calls find_pairs(). For repeated calls, prefer using the factory
    to create and reuse an instance.

    Args:
        coords: Atomic coordinates [n_atoms, 3]
        cutoff: Distance cutoff in Angstroms
        method: Search method
            - "auto": Automatic selection based on system size (recommended)
            - "torch_cluster": Optimized CUDA kernel (fastest for large systems)
            - "cll": Cell Linked List O(N) (pure PyTorch fallback)
            - "brute": O(N²) torch.cdist (fastest for small systems)

    Returns:
        pair_i, pair_j: Pair indices with pair_i < pair_j

    Example:
        >>> coords = torch.rand(1000, 3)
        >>> pair_i, pair_j = find_neighbor_pairs(coords, cutoff=12.0)
    """
    n_atoms = coords.shape[0]
    searcher = NeighborSearchFactory.create(
        method=method, cutoff=cutoff, n_atoms=n_atoms
    )
    return searcher.find_pairs(coords)
