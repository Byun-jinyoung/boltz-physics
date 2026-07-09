"""Utility helpers for residue bond templates reused across potentials."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from rdkit import Chem


AROMATIC_RING_BONDS: Dict[str, Set[Tuple[str, str]]] = {
    key: {tuple(sorted(pair)) for pair in pairs}
    for key, pairs in {
        "PHE": [
            ("CG", "CD1"),
            ("CD1", "CE1"),
            ("CE1", "CZ"),
            ("CZ", "CE2"),
            ("CE2", "CD2"),
            ("CD2", "CG"),
        ],
        "TYR": [
            ("CG", "CD1"),
            ("CD1", "CE1"),
            ("CE1", "CZ"),
            ("CZ", "CE2"),
            ("CE2", "CD2"),
            ("CD2", "CG"),
        ],
        "TRP": [
            ("CG", "CD1"),
            ("CD1", "NE1"),
            ("NE1", "CE2"),
            ("CE2", "CD2"),
            ("CD2", "CG"),
            ("CD2", "CE2"),
            ("CE2", "CZ2"),
            ("CZ2", "CH2"),
            ("CH2", "CZ3"),
            ("CZ3", "CE3"),
            ("CE3", "CD2"),
        ],
        "HIS": [
            ("CG", "ND1"),
            ("ND1", "CE1"),
            ("CE1", "NE2"),
            ("NE2", "CD2"),
            ("CD2", "CG"),
        ],
        "HIE": [
            ("CG", "ND1"),
            ("ND1", "CE1"),
            ("CE1", "NE2"),
            ("NE2", "CD2"),
            ("CD2", "CG"),
        ],
        "HID": [
            ("CG", "ND1"),
            ("ND1", "CE1"),
            ("CE1", "NE2"),
            ("NE2", "CD2"),
            ("CD2", "CG"),
        ],
        "HIP": [
            ("CG", "ND1"),
            ("ND1", "CE1"),
            ("CE1", "NE2"),
            ("NE2", "CD2"),
            ("CD2", "CG"),
        ],
    }.items()
}


def get_residue_bond_template(
    residue_name: str,  # Residue name (e.g., "ALA")
    mol_dir: Path,  # Directory containing residue template pickle files
    cache: Optional[Dict[str, Optional[Dict[Tuple[str, str], float]]]] = None,
    *,
    debug: bool = False,
) -> Optional[Dict[Tuple[str, str], float]]:
    """Load residue bond order template derived from RDKit pickles.

    Parameters
    ----------
    residue_name (str):
        Three-letter residue identifier such as "ALA" or "HIS".
    mol_dir (Path):
        Base directory that stores pickled RDKit Mol templates (``<RES>.pkl``).
    cache (Dict[str, Optional[Dict[Tuple[str, str], float]]], optional):
        Mutable cache mapping residue names to bond templates. Updated in-place
        when provided.
    debug (bool):
        Whether to emit verbose logs when templates cannot be loaded.

    Returns
    -------
    Dict[Tuple[str, str], float] or None:
        Mapping of sorted atom-name pairs to their bond order, or ``None`` when
        the residue template is unavailable.
    """

    key = residue_name.upper()
    if cache is not None and key in cache:
        return cache[key]

    template_path = mol_dir / f"{key}.pkl"
    if not template_path.exists():
        if cache is not None:
            cache[key] = None
        if debug:
            print(f"[residue_templates] Missing residue template: {template_path}")
        return None

    try:
        with template_path.open("rb") as handle:
            mol = pickle.load(handle)
    except Exception as exc:  # Catch pickle issues gracefully
        if cache is not None:
            cache[key] = None
        if debug:
            print(f"[residue_templates] Failed to load template {template_path}: {exc}")
        return None

    if not hasattr(mol, "GetBonds"):
        if cache is not None:
            cache[key] = None
        if debug:
            print(f"[residue_templates] Template lacks bond information: {template_path}")
        return None

    template: Dict[Tuple[str, str], float] = {}
    for bond in mol.GetBonds():
        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()
        if atom1.GetAtomicNum() == 1 or atom2.GetAtomicNum() == 1:
            continue
        if not (atom1.HasProp("name") and atom2.HasProp("name")):
            continue
        name1 = atom1.GetProp("name").strip().upper()
        name2 = atom2.GetProp("name").strip().upper()
        pair = tuple(sorted((name1, name2)))
        # Store bond type as float to mirror RDKit's GetBondTypeAsDouble output.
        template[pair] = float(bond.GetBondTypeAsDouble())

    if cache is not None:
        cache[key] = template if template else None

    return template if template else None


def infer_bond_orders(
    bonds: np.ndarray,  # Sorted heavy-atom index pairs (n_bonds, 2)
    residue_indices: torch.Tensor,  # Atom → residue index mapping
    residue_names: Optional[List[str]],  # Residue names decoded from features
    atom_names: Optional[List[str]],  # Atom names decoded from features
    *,
    mol_dir: Path,
    template_cache: Optional[Dict[str, Optional[Dict[Tuple[str, str], float]]]] = None,
    aromatic_ring_defs: Optional[Dict[str, Set[Tuple[str, str]]]] = None,
    debug: bool = False,
) -> Tuple[np.ndarray, List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Infer bond orders and aromatic/conjugated flags for heavy-atom bonds.

    Parameters
    ----------
    bonds (np.ndarray):
        Array of shape (n_bonds, 2) with sorted heavy-atom indices.
    residue_indices (torch.Tensor):
        Tensor mapping atom indices to residue indices.
    residue_names (List[str] or None):
        Residue names corresponding to indices; used for template lookup.
    atom_names (List[str] or None):
        Atom names for each heavy atom.
    mol_dir (Path):
        Directory holding residue template pickles.
    template_cache (Dict[str, Optional[Dict[Tuple[str, str], float]]] or None):
        Optional cache for template lookups; updated in-place.
    aromatic_ring_defs (Dict[str, Set[Tuple[str, str]]] or None):
        Mapping of residue name to aromatic atom pairs; defaults to
        ``AROMATIC_RING_BONDS`` when omitted.
    debug (bool):
        Whether to emit verbose information during inference.

    Returns
    -------
    Tuple[np.ndarray, List[Tuple[int, int]], List[Tuple[int, int]]]:
        Bond orders, list of aromatic bonds, list of conjugated bonds.
    """

    residue_idx = residue_indices.detach().cpu().numpy()
    orders = np.ones(bonds.shape[0], dtype=np.float32)
    aromatic_bonds: List[Tuple[int, int]] = []
    conjugated_bonds: List[Tuple[int, int]] = []

    aromatic_defs = aromatic_ring_defs or AROMATIC_RING_BONDS

    for idx, (atom_a, atom_b) in enumerate(bonds):
        if atom_names is None:
            continue
        if atom_a >= len(atom_names) or atom_b >= len(atom_names):
            continue

        name_a = atom_names[atom_a]
        name_b = atom_names[atom_b]
        if not name_a or not name_b:
            continue

        res_a = int(residue_idx[atom_a]) if atom_a < residue_idx.shape[0] else -1
        res_b = int(residue_idx[atom_b]) if atom_b < residue_idx.shape[0] else -1
        if res_a < 0 or res_b < 0:
            continue

        res_name_a = residue_names[res_a] if residue_names and res_a < len(residue_names) else ""
        res_name_b = residue_names[res_b] if residue_names and res_b < len(residue_names) else ""

        upper_a = name_a.upper()
        upper_b = name_b.upper()
        names = {upper_a, upper_b}
        pair_key = tuple(sorted((upper_a, upper_b)))
        cache_key = (min(int(atom_a), int(atom_b)), max(int(atom_a), int(atom_b)))
        same_residue = res_name_a and res_name_a == res_name_b

        if same_residue:
            template = get_residue_bond_template(
                res_name_a,
                mol_dir,
                cache=template_cache,
                debug=debug,
            )
            if template:
                bond_value = template.get(pair_key)
                if bond_value is not None:
                    orders[idx] = bond_value
                    if bond_value == 1.5:
                        aromatic_bonds.append(cache_key)
                    continue

        if abs(res_a - res_b) == 1 and names == {"C", "N"}:
            orders[idx] = 1.0
            conjugated_bonds.append(cache_key)
            continue

        if same_residue:
            residue_key = res_name_a.upper()
            residue_defs = aromatic_defs.get(residue_key)
            if residue_defs and pair_key in residue_defs:
                orders[idx] = 1.5
                aromatic_bonds.append(cache_key)
                continue

        if names == {"SG"}:
            orders[idx] = 1.0

    if aromatic_bonds:
        aromatic_bonds = sorted(set(aromatic_bonds))
    if conjugated_bonds:
        conjugated_bonds = sorted(set(conjugated_bonds))

    return orders, aromatic_bonds, conjugated_bonds


# Backwards compatibility for legacy imports
_get_residue_bond_template = get_residue_bond_template

__all__ = [
    "AROMATIC_RING_BONDS",
    "get_residue_bond_template",
    "infer_bond_orders",
]

