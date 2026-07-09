"""
Global registry for CPPTRAJ topology information.

This module provides a centralized registry to store and retrieve CPPTRAJ
topology and extractor objects, allowing different parts of the codebase
to access topology information without passing objects around.
"""

from typing import Dict, Optional
from boltz.data.amber.cpptraj_parser import AmberTopology


class CpptrajRegistry:
    """
    Global registry for CPPTRAJ topology and extractor objects.

    Provides centralized storage and retrieval of topology information
    for different protein chains, enabling access across the codebase.
    """

    def __init__(self):
        """Initialize empty registry."""
        self._topologies: Dict[str, AmberTopology] = {}
        self._extractors: Dict[str, object] = {}  # CpptrajHydrogenExtractor objects

    def register_topology(self, chain_id: str, topology: AmberTopology) -> None:
        """
        Register a CPPTRAJ topology for a specific chain.

        Parameters
        ----------
        chain_id : str
            Chain identifier (e.g., 'A', 'B')
        topology : AmberTopology
            Parsed topology object containing atoms, bonds, charges
        """
        self._topologies[chain_id] = topology

    def get_topology(self, chain_id: str) -> Optional[AmberTopology]:
        """
        Retrieve topology for a specific chain.

        Parameters
        ----------
        chain_id : str
            Chain identifier

        Returns
        -------
        AmberTopology or None
            Topology object if registered, None otherwise
        """
        return self._topologies.get(chain_id)

    def has_topology(self, chain_id: str) -> bool:
        """
        Check if topology is registered for a chain.

        Parameters
        ----------
        chain_id : str
            Chain identifier

        Returns
        -------
        bool
            True if topology is registered
        """
        return chain_id in self._topologies

    def register_extractor(self, chain_id: str, extractor: object) -> None:
        """
        Register a hydrogen extractor for a specific chain.

        Parameters
        ----------
        chain_id : str
            Chain identifier
        extractor : object
            CpptrajHydrogenExtractor instance
        """
        self._extractors[chain_id] = extractor

    def get_extractor(self, chain_id: str) -> Optional[object]:
        """
        Retrieve extractor for a specific chain.

        Parameters
        ----------
        chain_id : str
            Chain identifier

        Returns
        -------
        object or None
            Extractor if registered, None otherwise
        """
        return self._extractors.get(chain_id)

    def clear(self) -> None:
        """Clear all registered topologies and extractors."""
        self._topologies.clear()
        self._extractors.clear()

    def get_all_chain_ids(self) -> list:
        """
        Get list of all registered chain IDs.

        Returns
        -------
        list of str
            List of chain identifiers with registered topologies
        """
        return list(self._topologies.keys())


# Global singleton instance
cpptraj_registry = CpptrajRegistry()
