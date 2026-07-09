"""
Residue-specific bond type definitions for accurate hydrogen placement.

This module provides bond type mappings for amino acid residues to enable
correct bond type inference when constructing Biotite AtomArray objects.

Since Amber PRMTOP files don't contain bond order/type information, we infer
bond types based on residue name and atom name patterns.

"""

from typing import Dict, List, Tuple, Set


# Aromatic ring bond definitions
# Format: residue_name -> dict with 'single' and 'double' bond lists
# Following biotite's AROMATIC_SINGLE (5) and AROMATIC_DOUBLE (6) convention
AROMATIC_RING_BONDS: Dict[str, Dict[str, List[Tuple[str, str]]]] = {
    # Phenylalanine (PHE) - 6-membered aromatic ring
    # Ring structure: CG-CD1-CE1-CZ-CE2-CD2-CG
    # Pattern observed in biotite: alternating DOUBLE(6), SINGLE(5)
    'PHE': {
        'double': [
            ('CG', 'CD1'),   # AROMATIC_DOUBLE (6)
            ('CE1', 'CZ'),   # AROMATIC_DOUBLE (6)
            ('CE2', 'CD2'),  # AROMATIC_DOUBLE (6)
        ],
        'single': [
            ('CD1', 'CE1'),  # AROMATIC_SINGLE (5)
            ('CZ', 'CE2'),   # AROMATIC_SINGLE (5)
            ('CD2', 'CG'),   # AROMATIC_SINGLE (5)
        ],
    },

    # Tyrosine (TYR) - 6-membered aromatic ring (same as PHE)
    # Ring structure: CG-CD1-CE1-CZ-CE2-CD2-CG
    # Note: CZ has OH group attached
    'TYR': {
        'double': [
            ('CG', 'CD1'),   # AROMATIC_DOUBLE (6)
            ('CE1', 'CZ'),   # AROMATIC_DOUBLE (6)
            ('CE2', 'CD2'),  # AROMATIC_DOUBLE (6)
        ],
        'single': [
            ('CD1', 'CE1'),  # AROMATIC_SINGLE (5)
            ('CZ', 'CE2'),   # AROMATIC_SINGLE (5)
            ('CD2', 'CG'),   # AROMATIC_SINGLE (5)
        ],
    },

    # Tryptophan (TRP) - Fused 5+6-membered aromatic rings (indole)
    # 6-membered ring: CD2-CE2-CZ2-CH2-CZ3-CE3-CD2
    # 5-membered ring: CG-CD1-NE1-CE2-CD2-CG
    # Pattern from 8ESV.pdb: CG has [1, 6, 5] = CB=SINGLE, CD1=DOUBLE, CD2=SINGLE
    'TRP': {
        'double': [
            # 6-membered benzene ring
            ('CD2', 'CE2'),  # AROMATIC_DOUBLE
            ('CZ2', 'CH2'),  # AROMATIC_DOUBLE
            ('CZ3', 'CE3'),  # AROMATIC_DOUBLE
            # 5-membered pyrrole ring
            ('CG', 'CD1'),   # AROMATIC_DOUBLE (6)
            ('NE1', 'CE2'),  # AROMATIC_DOUBLE
        ],
        'single': [
            # 6-membered benzene ring
            ('CE2', 'CZ2'),  # AROMATIC_SINGLE
            ('CH2', 'CZ3'),  # AROMATIC_SINGLE
            ('CE3', 'CD2'),  # AROMATIC_SINGLE
            # 5-membered pyrrole ring
            ('CD1', 'NE1'),  # AROMATIC_SINGLE
            ('CD2', 'CG'),   # AROMATIC_SINGLE (5)
        ],
    },

    # Histidine (HIS) - 5-membered aromatic ring (imidazole)
    # Ring structure: CG-ND1-CE1-NE2-CD2-CG
    # Pattern from 8ESV.pdb: CG has [1, 5, 6] = CB=SINGLE, ND1=SINGLE, CD2=DOUBLE
    # Note: HIS can be protonated (HID, HIE, HIP variants)
    'HIS': {
        'double': [
            ('ND1', 'CE1'),  # AROMATIC_DOUBLE (6)
            ('CD2', 'CG'),   # AROMATIC_DOUBLE (6)
        ],
        'single': [
            ('CG', 'ND1'),   # AROMATIC_SINGLE (5)
            ('CE1', 'NE2'),  # AROMATIC_SINGLE (5)
            ('NE2', 'CD2'),  # AROMATIC_SINGLE (5)
        ],
    },

    # HIS protonation states (same aromatic ring)
    'HID': {  # δ-nitrogen protonated
        'double': [
            ('ND1', 'CE1'),
            ('CD2', 'CG'),
        ],
        'single': [
            ('CG', 'ND1'),
            ('CE1', 'NE2'),
            ('NE2', 'CD2'),
        ],
    },
    'HIE': {  # ε-nitrogen protonated
        'double': [
            ('ND1', 'CE1'),
            ('CD2', 'CG'),
        ],
        'single': [
            ('CG', 'ND1'),
            ('CE1', 'NE2'),
            ('NE2', 'CD2'),
        ],
    },
    'HIP': {  # Both nitrogens protonated
        'double': [
            ('ND1', 'CE1'),
            ('CD2', 'CG'),
        ],
        'single': [
            ('CG', 'ND1'),
            ('CE1', 'NE2'),
            ('NE2', 'CD2'),
        ],
    },
}


# Double bond definitions (for future extension - not currently used)
# Format: residue_name -> list of (atom1, atom2) tuples for DOUBLE bonds
DOUBLE_BONDS: Dict[str, List[Tuple[str, str]]] = {
    # Asparagine (ASN) - amide C=O
    'ASN': [('CG', 'OD1')],

    # Glutamine (GLN) - amide C=O
    'GLN': [('CD', 'OE1')],

    # Aspartate (ASP) - carboxylate (resonance, both could be considered double)
    # In reality it's delocalized, but SINGLE works fine for Hydride
    'ASP': [('CG', 'OD1'), ('CG', 'OD2')],

    # Glutamate (GLU) - carboxylate (resonance)
    'GLU': [('CD', 'OE1'), ('CD', 'OE2')],

    # Arginine (ARG) - guanidinium (resonance)
    'ARG': [('CZ', 'NH1'), ('CZ', 'NH2')],
}


def get_aromatic_bond_set(residue_name: str) -> Set[Tuple[str, str]]:
    """
    Get the set of all aromatic bonds (both SINGLE and DOUBLE) for a given residue.

    Returns a set containing both (atom1, atom2) and (atom2, atom1) for
    efficient bidirectional lookup.

    Parameters
    ----------
    residue_name : str
        Three-letter residue code (e.g., 'PHE', 'TYR', 'TRP', 'HIS')

    Returns
    -------
    Set[Tuple[str, str]]
        Set of all aromatic bond atom pairs (bidirectional)
    """
    bond_dict = AROMATIC_RING_BONDS.get(residue_name, {})

    # Create bidirectional set from both single and double bonds
    bond_set = set()
    for bond_list in [bond_dict.get('single', []), bond_dict.get('double', [])]:
        for atom1, atom2 in bond_list:
            bond_set.add((atom1, atom2))
            bond_set.add((atom2, atom1))  # Add reverse direction

    return bond_set


def is_aromatic_bond(residue_name: str, atom1_name: str, atom2_name: str) -> bool:
    """
    Check if a bond between two atoms in a residue is aromatic (either SINGLE or DOUBLE).

    Parameters
    ----------
    residue_name : str
        Three-letter residue code
    atom1_name : str
        Name of first atom
    atom2_name : str
        Name of second atom

    Returns
    -------
    bool
        True if the bond is aromatic (SINGLE or DOUBLE), False otherwise
    """
    bond_set = get_aromatic_bond_set(residue_name)
    return (atom1_name, atom2_name) in bond_set


def is_aromatic_single_bond(residue_name: str, atom1_name: str, atom2_name: str) -> bool:
    """
    Check if a bond between two atoms in a residue is AROMATIC_SINGLE (5).

    Parameters
    ----------
    residue_name : str
        Three-letter residue code
    atom1_name : str
        Name of first atom
    atom2_name : str
        Name of second atom

    Returns
    -------
    bool
        True if the bond is AROMATIC_SINGLE, False otherwise
    """
    bond_dict = AROMATIC_RING_BONDS.get(residue_name, {})
    single_bonds = bond_dict.get('single', [])

    # Check bidirectional
    for atom1, atom2 in single_bonds:
        if (atom1 == atom1_name and atom2 == atom2_name) or \
           (atom1 == atom2_name and atom2 == atom1_name):
            return True
    return False


def is_aromatic_double_bond(residue_name: str, atom1_name: str, atom2_name: str) -> bool:
    """
    Check if a bond between two atoms in a residue is AROMATIC_DOUBLE (6).

    Parameters
    ----------
    residue_name : str
        Three-letter residue code
    atom1_name : str
        Name of first atom
    atom2_name : str
        Name of second atom

    Returns
    -------
    bool
        True if the bond is AROMATIC_DOUBLE, False otherwise
    """
    bond_dict = AROMATIC_RING_BONDS.get(residue_name, {})
    double_bonds = bond_dict.get('double', [])

    # Check bidirectional
    for atom1, atom2 in double_bonds:
        if (atom1 == atom1_name and atom2 == atom2_name) or \
           (atom1 == atom2_name and atom2 == atom1_name):
            return True
    return False


def get_double_bond_set(residue_name: str) -> Set[Tuple[str, str]]:
    """
    Get the set of double bonds for a given residue.

    Returns a set containing both (atom1, atom2) and (atom2, atom1) for
    efficient bidirectional lookup.

    Parameters
    ----------
    residue_name : str
        Three-letter residue code (e.g., 'ASN', 'GLN', 'ASP', 'GLU', 'ARG')

    Returns
    -------
    Set[Tuple[str, str]]
        Set of double bond atom pairs (bidirectional)
    """
    bonds = DOUBLE_BONDS.get(residue_name, [])

    # Create bidirectional set
    bond_set = set()
    for atom1, atom2 in bonds:
        bond_set.add((atom1, atom2))
        bond_set.add((atom2, atom1))  # Add reverse direction

    return bond_set


def is_double_bond(residue_name: str, atom1_name: str, atom2_name: str) -> bool:
    """
    Check if a bond between two atoms in a residue is a double bond.

    Parameters
    ----------
    residue_name : str
        Three-letter residue code
    atom1_name : str
        Name of first atom
    atom2_name : str
        Name of second atom

    Returns
    -------
    bool
        True if the bond is a double bond, False otherwise
    """
    bond_set = get_double_bond_set(residue_name)
    return (atom1_name, atom2_name) in bond_set


# Module metadata
__version__ = '1.0.0'
__author__ = 'Claude Code (PHASE E)'
__date__ = '2025-10-17'

# Supported residues for aromatic bond type inference
SUPPORTED_AROMATIC_RESIDUES = set(AROMATIC_RING_BONDS.keys())
