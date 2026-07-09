"""
Cpptraj hydrogen information extractor for fragment-based hydrogen prediction.

This module extracts hydrogen atom information from cpptraj topology
and creates mappings for use in hydrogen prediction.
"""

import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

from .types import AmberAtom, AmberTopology
from .cpptraj_parser import CpptrajParser


@dataclass
class HydrogenInfo:
    """Container for hydrogen atom information."""
    atom_name: str
    atom_type: str
    charge: float
    parent_atom: Optional[str] = None  # Heavy atom it's bonded to
    residue_index: int = 0
    residue_name: str = ""
    

@dataclass 
class ResidueHydrogenInfo:
    """Hydrogen information for a specific residue."""
    residue_index: int
    residue_name: str
    hydrogen_atoms: Dict[str, HydrogenInfo]  # {atom_name: HydrogenInfo}
    heavy_atoms: Dict[str, AmberAtom]  # {atom_name: AmberAtom}
    

class CpptrajHydrogenExtractor:
    """Extract hydrogen information from cpptraj topology."""
    
    def __init__(self, topology: AmberTopology):
        """Initialize with parsed topology.
        
        Parameters
        ----------
        topology : AmberTopology
            Parsed topology from CpptrajParser
        """
        self.topology = topology
        self.residue_hydrogen_info = self._extract_hydrogen_info()
        
    def _extract_hydrogen_info(self) -> Dict[int, ResidueHydrogenInfo]:
        """Extract hydrogen information organized by residue.
        
        Returns
        -------
        Dict[int, ResidueHydrogenInfo]
            Mapping from residue index to hydrogen information
        """
        residue_info = {}
        
        # Group atoms by residue
        for atom in self.topology.atoms:
            res_idx = atom.residue_index
            
            if res_idx not in residue_info:
                residue_info[res_idx] = ResidueHydrogenInfo(
                    residue_index=res_idx,
                    residue_name=atom.residue_name,
                    hydrogen_atoms={},
                    heavy_atoms={}
                )
                
            # Check if hydrogen
            if self._is_hydrogen(atom.name):
                h_info = HydrogenInfo(
                    atom_name=atom.name,
                    atom_type=atom.type,
                    charge=atom.charge,
                    parent_atom=self._get_parent_atom(atom.name),
                    residue_index=res_idx,
                    residue_name=atom.residue_name
                )
                residue_info[res_idx].hydrogen_atoms[atom.name] = h_info
            else:
                residue_info[res_idx].heavy_atoms[atom.name] = atom
                
        return residue_info
        
    def _is_hydrogen(self, atom_name: str) -> bool:
        """Check if atom is hydrogen based on name."""
        return atom_name.startswith('H')
        
    def _get_parent_atom(self, h_atom_name: str) -> Optional[str]:
        """Infer parent heavy atom from hydrogen name.
        
        Parameters
        ----------
        h_atom_name : str
            Hydrogen atom name (e.g., 'HB1', 'HN', 'HA')
            
        Returns
        -------
        Optional[str]
            Parent heavy atom name or None
        """
        # Common patterns
        if h_atom_name == 'H' or h_atom_name == 'HN':
            return 'N'
        elif h_atom_name == 'HA':
            return 'CA'
        elif h_atom_name.startswith('HB'):
            return 'CB'
        elif h_atom_name.startswith('HG'):
            # Could be CG or OG/SG
            if h_atom_name == 'HG':
                # Likely hydroxyl or thiol
                return None  # Will need to check residue type
            else:
                return 'CG'  # HG1, HG2, etc.
        elif h_atom_name.startswith('HD'):
            return 'CD'
        elif h_atom_name.startswith('HE'):
            return 'CE'
        elif h_atom_name.startswith('HZ'):
            return 'CZ' if 'Z' in h_atom_name else 'NZ'
        elif h_atom_name.startswith('HH'):
            # Arginine NH1/NH2
            if '1' in h_atom_name:
                return 'NH1'
            elif '2' in h_atom_name:
                return 'NH2'
        else:
            # Try to extract parent from name
            # Remove 'H' prefix and any digits
            parent = h_atom_name[1:].rstrip('0123456789')
            return parent if parent else None
            
    def get_residue_hydrogen_info(self, residue_index: int) -> Optional[ResidueHydrogenInfo]:
        """Get hydrogen information for a specific residue.
        
        Parameters
        ----------
        residue_index : int
            Residue index (0-based)
            
        Returns
        -------
        Optional[ResidueHydrogenInfo]
            Hydrogen information or None if residue not found
        """
        return self.residue_hydrogen_info.get(residue_index)
        
    def get_hydrogen_charge(self, residue_index: int, h_atom_name: str) -> float:
        """Get charge for a specific hydrogen atom.
        
        Parameters
        ----------
        residue_index : int
            Residue index (0-based)
        h_atom_name : str
            Hydrogen atom name
            
        Returns
        -------
        float
            Partial charge or 0.0 if not found
        """
        res_info = self.get_residue_hydrogen_info(residue_index)
        if res_info and h_atom_name in res_info.hydrogen_atoms:
            return res_info.hydrogen_atoms[h_atom_name].charge
        return 0.0
        
    def get_hydrogen_charge_by_parent(self, residue_index: int, parent_atom_name: str, h_index: int = 0) -> float:
        """Get charge for a hydrogen bonded to a specific parent atom.

        Parameters
        ----------
        residue_index : int
            Residue index (0-based)
        parent_atom_name : str
            Parent heavy atom name (e.g., 'CA', 'CB', 'N')
        h_index : int
            Index of hydrogen if multiple hydrogens on same parent (0-based)

        Returns
        -------
        float
            Partial charge or 0.0 if not found
        """
        res_info = self.get_residue_hydrogen_info(residue_index)
        if not res_info:
            return 0.0

        # Find hydrogens bonded to this parent
        matching_hydrogens = []
        for h_name, h_info in res_info.hydrogen_atoms.items():
            if h_info.parent_atom == parent_atom_name:
                matching_hydrogens.append((h_name, h_info))

        # Sort by name for consistency
        matching_hydrogens.sort(key=lambda x: x[0])

        # Return charge for requested index
        if 0 <= h_index < len(matching_hydrogens):
            return matching_hydrogens[h_index][1].charge

        return 0.0

    def get_all_hydrogen_charges(self, residue_index: int) -> Dict[str, float]:
        """Get all hydrogen charges for a residue.

        Parameters
        ----------
        residue_index : int
            Residue index (0-based)

        Returns
        -------
        Dict[str, float]
            Mapping from hydrogen name to charge
        """
        res_info = self.get_residue_hydrogen_info(residue_index)
        if res_info:
            return {name: h.charge for name, h in res_info.hydrogen_atoms.items()}
        return {}


def create_atom_index_mapping(
    topology: AmberTopology,
    coord_indices: List[int]
) -> Dict[int, Tuple[str, int, str]]:
    """Create mapping from coordinate index to atom identity.
    
    Parameters
    ----------
    topology : AmberTopology
        Parsed topology
    coord_indices : List[int]
        List of coordinate indices in Boltz tensor
        
    Returns
    -------
    Dict[int, Tuple[str, int, str]]
        Mapping from coord index to (chain_id, residue_index, atom_name)
    """
    mapping = {}
    
    # For single chain, assume chain 'A'
    chain_id = 'A'
    
    for idx, atom_idx in enumerate(coord_indices):
        if atom_idx < len(topology.atoms):
            atom = topology.atoms[atom_idx]
            mapping[idx] = (chain_id, atom.residue_index, atom.name)
            
    return mapping
