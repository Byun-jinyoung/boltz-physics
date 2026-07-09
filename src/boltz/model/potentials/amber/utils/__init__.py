"""Shared utilities for Amber potential modules."""

from .topology_utils import (
    AmberTopologyPayload,
    load_amber_topology_payload,
    load_amber_topology_map,
    load_hydrogen_parent_map,
    _construct_cpptraj_bond_connectivity,
    _construct_rdkit_bond_connectivity,
)
from .hydrogen_utils import (
    HydrogenInfo,
    HydrogenMatchResult,
    extract_rdkit_hydrogen_info,
    match_rdkit_hydrogens,
)

# Note: GradientProtection moved to boltz.model.potentials.utils.gradient_protection
# Import from there: from boltz.model.potentials.utils import GradientProtection

__all__ = [
    "AmberTopologyPayload",
    "HydrogenMatchResult",
    "load_amber_topology_payload",
    "load_amber_topology_map",
    "load_hydrogen_parent_map",
    "match_rdkit_hydrogens",
    "_construct_cpptraj_bond_connectivity",
    "_construct_rdkit_bond_connectivity",
    "HydrogenInfo",
    "extract_rdkit_hydrogen_info",
    "match_rdkit_hydrogens",
]
