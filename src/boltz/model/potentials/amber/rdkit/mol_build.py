"""RDKit molecule construction helpers for Amber potentials."""

from typing import Any, Dict, Optional

import torch
from rdkit import Chem

from .io import dump_struct_with_H, overwrite_conformer


def add_atoms(
    feature_cache: Dict[str, Any],  # Cached topology/features
    n_heavy: int,  # Number of heavy atoms
    debug_enabled: bool,  # Debug flag
) -> Chem.RWMol:
    """
    Add heavy atoms to a new RDKit RWMol using cached topology.

    Parameters
    ----------
    feature_cache (Dict[str, Any]):
        Cached topology/features used to build atoms.
    n_heavy (int):
        Number of heavy atoms to add.
    debug_enabled (bool):
        Whether to emit debug logs.

    Returns
    -------
    Chem.RWMol:
        RDKit RWMol with heavy atoms added.
    """
    chain_ids = feature_cache.get("chain_ids") or []
    atom_names = feature_cache.get("atom_names") or []
    residue_names = feature_cache.get("residue_names") or []
    residue_indices = feature_cache.get("residue_indices").view(-1).tolist()

    elements = feature_cache.get("elements")
    atomic_numbers = (
        elements.view(-1).tolist() if isinstance(elements, torch.Tensor)
        else list(elements) if elements else None
    )

    # NOTE: residue_indices are global (0-N), but Amber topology uses per-chain numbering (1-based).
    chain_residue_offsets: Dict[str, int] = {}
    if chain_ids:
        for idx, chain_id in enumerate(chain_ids):
            if chain_id not in chain_residue_offsets:
                chain_residue_offsets[chain_id] = residue_indices[idx]

    periodic_table = Chem.GetPeriodicTable()
    amber_h_counts = feature_cache.get("amber_expected_h_counts") or {}

    if chain_residue_offsets and debug_enabled:
        print(f"[AmberNonbondedPotential] Chain residue offsets: {chain_residue_offsets}")

    rwmol = Chem.RWMol()
    for atom_idx in range(n_heavy):
        res_idx = residue_indices[atom_idx]
        res_name = residue_names[res_idx] if res_idx < len(residue_names) else "UNK"
        atom_name = atom_names[atom_idx]

        atomic_num = (
            int(atomic_numbers[atom_idx]) if atomic_numbers and atom_idx < len(atomic_numbers)
            and atomic_numbers[atom_idx] > 0 else None
        )
        assert atomic_num is not None, "Atomic number is required"

        atom = Chem.Atom(atomic_num)
        symbol = periodic_table.GetElementSymbol(atomic_num)

        atom.SetProp("atom_name", atom_name)
        atom.SetProp("residue_name", res_name)
        atom.SetIntProp("residue_index", res_idx)

        pdb_info = Chem.AtomPDBResidueInfo()
        pdb_info.SetName((atom_name or symbol)[:4].ljust(4))
        pdb_info.SetResidueName(res_name[:3].upper())

        chain_id_value = "A"
        if chain_ids and atom_idx < len(chain_ids):
            candidate = chain_ids[atom_idx]
            if isinstance(candidate, (str, bytes)) and candidate:
                chain_id_value = candidate[0]

        chain_offset = chain_residue_offsets.get(chain_id_value, 0)
        per_chain_res_number = res_idx - chain_offset + 1

        pdb_info.SetResidueNumber(per_chain_res_number)
        pdb_info.SetChainId(chain_id_value)
        atom.SetPDBResidueInfo(pdb_info)

        parent_key = (chain_id_value, per_chain_res_number, atom_name)
        if parent_key in amber_h_counts:
            h_count = amber_h_counts[parent_key]
            # NOTE: Explicit H counts are retained for future use; currently disabled.
            _ = h_count

        rwmol.AddAtom(atom)

    return rwmol


def add_bonds(
    rwmol: Chem.RWMol,  # RDKit molecule to mutate
    feature_cache: Dict[str, Any],  # Cached topology/features
    debug_enabled: bool,  # Debug flag
) -> Chem.RWMol:
    """
    Add bonds to an RDKit RWMol from cached bond topology.

    Parameters
    ----------
    rwmol (Chem.RWMol):
        RDKit molecule to mutate.
    feature_cache (Dict[str, Any]):
        Cached topology/features used to build bonds.
    debug_enabled (bool):
        Whether to emit debug logs.

    Returns
    -------
    Chem.RWMol:
        RDKit RWMol with bonds added.
    """
    bond_pairs = feature_cache.get("bond_pairs")
    bond_orders = feature_cache.get("bond_orders")
    aromatic_bonds_cache = feature_cache.get("aromatic_bond") or []
    aromatic_bonds = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in aromatic_bonds_cache
    }
    conjugated_cache = feature_cache.get("conjugated_bond") or []
    conjugated_bonds = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in conjugated_cache
    }

    for idx, (atom_a, atom_b) in enumerate(bond_pairs):
        order = float(bond_orders[idx])

        atom_i = int(atom_a)
        atom_j = int(atom_b)
        pair_key = (min(atom_i, atom_j), max(atom_i, atom_j))
        is_aromatic = pair_key in aromatic_bonds
        is_conjugated = pair_key in conjugated_bonds

        if rwmol.GetBondBetweenAtoms(atom_i, atom_j):
            continue

        if is_aromatic:
            bond_type = Chem.BondType.AROMATIC
        elif order >= 2.5:
            bond_type = Chem.BondType.TRIPLE
        elif order >= 1.75:
            bond_type = Chem.BondType.DOUBLE
        elif order >= 1.25:
            bond_type = Chem.BondType.ONEANDAHALF
        else:
            bond_type = Chem.BondType.SINGLE

        try:
            rwmol.AddBond(atom_i, atom_j, bond_type)
            if is_aromatic:
                bond = rwmol.GetBondBetweenAtoms(atom_i, atom_j)
                if bond is not None:
                    bond.SetIsAromatic(True)
                rwmol.GetAtomWithIdx(atom_i).SetIsAromatic(True)
                rwmol.GetAtomWithIdx(atom_j).SetIsAromatic(True)
            elif is_conjugated:
                bond = rwmol.GetBondBetweenAtoms(atom_i, atom_j)
                if bond is not None:
                    bond.SetIsConjugated(True)
        except Exception as exc:
            if debug_enabled:
                print(f"[AmberNonbondedPotential] Failed to add bond ({atom_i}, {atom_j}) order={order}: {exc}")

    # Ligand bonds: from ligand_bond_pairs / ligand_bond_orders (SMILES-derived)
    # These global indices match ligand heavy atoms in the combined mol (added after protein atoms).
    lig_bp = feature_cache.get("ligand_bond_pairs")
    lig_bo = feature_cache.get("ligand_bond_orders")
    if lig_bp is not None and lig_bo is not None and len(lig_bp) > 0:
        for k, (li, lj) in enumerate(lig_bp):
            atom_i = int(li)
            atom_j = int(lj)
            if rwmol.GetBondBetweenAtoms(atom_i, atom_j):
                continue
            order = float(lig_bo[k])
            if abs(order - 1.5) < 0.1:
                bond_type = Chem.BondType.AROMATIC
            elif order >= 2.5:
                bond_type = Chem.BondType.TRIPLE
            elif order >= 1.75:
                bond_type = Chem.BondType.DOUBLE
            else:
                bond_type = Chem.BondType.SINGLE
            try:
                rwmol.AddBond(atom_i, atom_j, bond_type)
                if abs(order - 1.5) < 0.1:
                    bond = rwmol.GetBondBetweenAtoms(atom_i, atom_j)
                    if bond is not None:
                        bond.SetIsAromatic(True)
                    rwmol.GetAtomWithIdx(atom_i).SetIsAromatic(True)
                    rwmol.GetAtomWithIdx(atom_j).SetIsAromatic(True)
            except Exception as exc:
                if debug_enabled:
                    print(f"[add_bonds] Failed to add ligand bond ({atom_i}, {atom_j}): {exc}")
        if debug_enabled:
            print(f"[add_bonds] Added {len(lig_bp)} ligand bonds")

    return rwmol


def sanitize_molecule(
    mol: Chem.Mol,  # RDKit molecule to sanitize
    label: str,  # Debug label
    debug_enabled: bool,  # Debug flag
) -> bool:
    """
    Sanitize RDKit molecule with fallback to no-kekulization.

    Parameters
    ----------
    mol (Chem.Mol):
        RDKit molecule to sanitize.
    label (str):
        Label for debug messages.
    debug_enabled (bool):
        Whether to emit debug logs.

    Returns
    -------
    bool:
        True if sanitization succeeded, False otherwise.
    """
    try:
        Chem.SanitizeMol(mol)
        return True
    except Chem.rdchem.KekulizeException as exc:
        if debug_enabled:
            print(f"[AmberNonbondedPotential] {label} kekulization failed: {exc}")
            print(f"[AmberNonbondedPotential] Retrying sanitization WITHOUT kekulization...")
        try:
            Chem.SanitizeMol(
                mol,
                sanitizeOps=Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE,
            )
            if debug_enabled:
                print(f"[AmberNonbondedPotential] [OK] {label}: Sanitization without kekulization succeeded")
            return True
        except Exception as exc2:
            print(f"[AmberNonbondedPotential] [FAIL] {label}: Sanitization without kekulization also failed: {exc2}")
            return False
    except Exception as exc:
        print(f"[AmberNonbondedPotential] [FAIL] {label}: Sanitization failed: {exc}")
        return False


def build_rdkit_mol(
    coords: torch.Tensor,  # Heavy atom coordinates
    feature_cache: Dict[str, Any],  # Cached topology/features
    n_heavy: int,  # Number of heavy atoms
    debug_enabled: bool,  # Debug flag
    *,
    debug_dump: bool = False,  # Dump debug structures
    dump_path: Optional[Any] = None,  # Output path for debug files
) -> Chem.Mol:
    """
    Build RDKit molecule with hydrogens from cached topology and coordinates.

    Parameters
    ----------
    coords (torch.Tensor):
        Heavy-atom coordinates with shape (..., n_heavy, 3).
    feature_cache (Dict[str, Any]):
        Cached topology/features used to build the molecule.
    n_heavy (int):
        Number of heavy atoms.
    debug_enabled (bool):
        Whether to emit debug logs.
    debug_dump (bool):
        Whether to dump debug structures.
    dump_path (Optional[Any]):
        Output path for debug dumps.

    Returns
    -------
    Chem.Mol:
        RDKit molecule with explicit hydrogens.
    """
    cached_mol = feature_cache.get("rdkit_mol")
    if cached_mol is None:
        rwmol = add_atoms(feature_cache=feature_cache, n_heavy=n_heavy, debug_enabled=debug_enabled)
        rwmol = add_bonds(rwmol=rwmol, feature_cache=feature_cache, debug_enabled=debug_enabled)
        mol = rwmol.GetMol()

        sanitization_success = sanitize_molecule(
            mol=mol,
            label="Heavy-atom mol",
            debug_enabled=debug_enabled,
        )

        feature_cache["sanitization_success"] = sanitization_success
        feature_cache["rdkit_mol"] = mol
    else:
        mol = cached_mol

    overwrite_conformer(mol=mol, coords=coords, n_heavy=n_heavy, debug=debug_enabled)

    n_heavy_before = mol.GetNumAtoms()
    mol_with_h = Chem.AddHs(mol, addCoords=True)
    n_total_after = mol_with_h.GetNumAtoms()
    n_hydrogens = n_total_after - n_heavy_before
    if debug_enabled:
        print(
            f"[AmberNonbondedPotential] Added {n_hydrogens} hydrogens "
            f"({n_heavy_before} heavy -> {n_total_after} total atoms)"
        )

    sanitize_molecule(mol=mol_with_h, label="Hydrogenated mol", debug_enabled=debug_enabled)

    if debug_dump:
        dump_struct_with_H(mol=mol_with_h, path=dump_path, debug=debug_enabled)

    return mol_with_h
