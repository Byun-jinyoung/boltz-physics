#!/usr/bin/env python3
"""
Atom Type Mapper for DFIRE in Boltz
Converts Boltz feats (residue name, atom name) to DFIRE atom type indices

Uses helper functions from boltz.model.potentials.helper:
- _decode_atom_names: Extract atom names from ref_atom_name_chars
- _decode_residue_names: Extract residue names from res_type
- _decode_atom_to_token: Map atoms to parent residues
"""

import torch
from typing import Dict, Tuple, Optional, List

from boltz.data import const


# Standard amino acid 3-letter codes
STANDARD_AA = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'
}

# Non-standard residue name mapping (common variants)
RESIDUE_NAME_MAP = {
    'CYX': 'CYS',  # Cystine (disulfide bonded)
    'HIE': 'HIS',  # Histidine (epsilon tautomer)
    'HID': 'HIS',  # Histidine (delta tautomer)
    'HIP': 'HIS',  # Histidine (protonated)
    'HSE': 'HIS',  # CHARMM naming
    'HSD': 'HIS',  # CHARMM naming
    'HSP': 'HIS',  # CHARMM naming
    'UNK': 'ALA',  # Unknown -> Alanine as fallback
    '-': 'ALA',    # Gap -> Alanine
    '<pad>': 'ALA', # Padding -> Alanine
}


class DFIREAtomTypeMapper:
    """
    Maps Boltz feats to DFIRE atom type indices.
    
    DFIRE uses "RESNAME ATOMNAME" format (e.g., "ALA CA", "GLY N")
    """
    
    def __init__(self, type_index: Dict[str, int], device: str = 'cpu'):
        """
        Args:
            type_index: DFIRE type_index dict mapping "RESNAME ATOMNAME" -> int
            device: torch device
        """
        self.type_index = type_index
        self.device = device
        self.unknown_type_count = 0
        
    def get_atom_types_from_lists(
        self,
        res_names: List[str],
        atom_names: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert residue/atom name lists to DFIRE type indices.
        
        Args:
            res_names: List of residue names ["ALA", "GLY", "ALA", ...]
            atom_names: List of atom names ["N", "CA", "C", ...]
            
        Returns:
            atom_type_indices: [N] long tensor with DFIRE type indices
            valid_mask: [N] bool tensor indicating valid (known) types
        """
        N = len(res_names)
        assert len(atom_names) == N, f"res_names ({N}) and atom_names ({len(atom_names)}) must have same length"
        
        atom_type_indices = torch.zeros(N, dtype=torch.long, device=self.device)
        valid_mask = torch.zeros(N, dtype=torch.bool, device=self.device)
        
        for i in range(N):
            res_name = res_names[i].strip().upper()
            atom_name = atom_names[i].strip().upper()
            
            # Map non-standard residue names
            if res_name in RESIDUE_NAME_MAP:
                res_name = RESIDUE_NAME_MAP[res_name]
            
            # Skip non-standard residues (DNA, RNA, ligands)
            if res_name not in STANDARD_AA:
                continue
            
            # Create DFIRE key
            dfire_key = f"{res_name} {atom_name}"
            
            if dfire_key in self.type_index:
                atom_type_indices[i] = self.type_index[dfire_key]
                valid_mask[i] = True
            else:
                # Unknown type - will be filtered out
                self.unknown_type_count += 1
                
        return atom_type_indices, valid_mask


def extract_atom_types_from_feats(
    feats: Dict[str, torch.Tensor],
    type_index: Dict[str, int],
    device: str = 'cpu'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract DFIRE atom types from Boltz feats.
    
    This is the main entry point for DFIREPotential.compute_args().
    
    Args:
        feats: Boltz feature dictionary containing:
            - ref_atom_name_chars: [B, N, 4, 64] one-hot encoded atom names
            - res_type: [B, T, vocab] one-hot encoded residue types
            - atom_to_token: [B, N, T+1] atom to token mapping
            - atom_pad_mask: [B, N] valid atom mask
        type_index: DFIRE type_index dict mapping "RESNAME ATOMNAME" -> int
        device: torch device
        
    Returns:
        atom_type_indices: [N] DFIRE type indices (0 for unknown)
        valid_mask: [N] mask for valid DFIRE types
    """
    from boltz.model.potentials.helper import (
        _decode_atom_names,
        _decode_residue_names,
        _decode_atom_to_token,
    )
    
    # Get number of atoms from atom_pad_mask
    atom_pad_mask = feats.get("atom_pad_mask")
    if atom_pad_mask is None:
        raise ValueError("feats must contain 'atom_pad_mask'")
    
    if atom_pad_mask.dim() == 2:
        atom_pad_mask = atom_pad_mask[0]  # Remove batch dim
    
    n_atoms = int(atom_pad_mask.sum().item())
    
    # Decode atom names: [N] -> ["N", "CA", "C", ...]
    atom_names = _decode_atom_names(feats, n_atoms)
    if atom_names is None:
        raise ValueError("Failed to decode atom names from feats")
    
    # Get atom-to-token mapping
    atom_to_token = _decode_atom_to_token(feats, torch.device(device), n_atoms)
    token_indices = atom_to_token.argmax(dim=-1)  # [N] -> token index for each atom
    
    # Decode residue names: [T] -> ["ALA", "GLY", ...]
    num_tokens = feats.get("res_type").shape[-2] if feats.get("res_type").dim() >= 2 else feats.get("res_type").shape[0]
    if feats.get("res_type").dim() == 3:
        num_tokens = feats.get("res_type").shape[1]
    res_names_per_token = _decode_residue_names(feats, num_tokens)
    if res_names_per_token is None:
        raise ValueError("Failed to decode residue names from feats")
    
    # Map each atom to its parent residue name
    res_names_per_atom = []
    for i in range(n_atoms):
        token_idx = token_indices[i].item()
        if 0 <= token_idx < len(res_names_per_token):
            res_names_per_atom.append(res_names_per_token[token_idx])
        else:
            res_names_per_atom.append("UNK")
    
    # Create mapper and get types
    mapper = DFIREAtomTypeMapper(type_index, device)
    atom_type_indices, valid_mask = mapper.get_atom_types_from_lists(
        res_names_per_atom, 
        atom_names
    )
    
    return atom_type_indices, valid_mask


def get_dfire_types_simple(
    res_names: List[str],
    atom_names: List[str],
    type_index: Dict[str, int],
    device: str = 'cpu'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simple API for getting DFIRE types from string lists.
    
    This is useful for testing or when you already have decoded names.
    
    Args:
        res_names: List of residue names
        atom_names: List of atom names
        type_index: DFIRE type_index dict
        device: torch device
        
    Returns:
        atom_type_indices: [N] DFIRE type indices
        valid_mask: [N] valid type mask
    """
    mapper = DFIREAtomTypeMapper(type_index, device)
    return mapper.get_atom_types_from_lists(res_names, atom_names)
