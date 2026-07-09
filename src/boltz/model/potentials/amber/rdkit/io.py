"""RDKit I/O helpers for Amber potentials."""

from pathlib import Path
from typing import Any

import torch
from rdkit import Chem


def overwrite_conformer(
    mol: Chem.Mol,  # RDKit Mol to update
    coords: torch.Tensor,  # Coordinate tensor (..., N, 3)
    n_heavy: int,  # Number of heavy atoms
    debug: bool = False,  # Debug flag
) -> None:
    """
    Update RDKit molecule conformer with coordinates from tensor.

    Parameters
    ----------
    mol (Chem.Mol):
        RDKit Mol object to update.
    coords (torch.Tensor):
        Coordinate tensor with shape (..., N, 3).
    n_heavy (int):
        Number of heavy atoms (excluding hydrogens).
    debug (bool):
        Whether to emit debug logs.

    Returns
    -------
    None:
        This function mutates the RDKit molecule in-place.
    """
    from rdkit.Geometry import Point3D

    if coords.dim() < 2 or coords.shape[-1] != 3:
        raise ValueError(
            f"Coordinate tensor must have shape (..., N, 3); received {tuple(coords.shape)}."
        )

    coord_tensor = coords.detach()

    if coord_tensor.dim() == 2:
        pass
    elif coord_tensor.dim() == 3:
        batch_size = coord_tensor.shape[0]
        if batch_size != 1 and debug:
            print(
                f"[overwrite_conformer] Warning: Multiple batches detected ({batch_size}), "
                f"using first batch only"
            )
        coord_tensor = coord_tensor[0]
    else:
        coord_tensor = coord_tensor.reshape(-1, coord_tensor.shape[-2], coord_tensor.shape[-1])
        batch_size = coord_tensor.shape[0]
        if batch_size != 1 and debug:
            print(
                f"[overwrite_conformer] Warning: Flattened shape "
                f"({batch_size}, {coord_tensor.shape[1]}, 3), using first batch"
            )
        coord_tensor = coord_tensor[0]

    heavy_coords = coord_tensor[:n_heavy].to(torch.float64).cpu().numpy()

    conformer = Chem.Conformer(n_heavy)
    for idx, (x_val, y_val, z_val) in enumerate(heavy_coords):
        conformer.SetAtomPosition(idx, Point3D(float(x_val), float(y_val), float(z_val)))

    if mol.GetNumConformers() > 0:
        mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)


def dump_struct_with_H(
    mol: Chem.Mol,  # RDKit Mol with explicit hydrogens
    path: Any,  # Output file path
    debug: bool = False,  # Debug flag
    match_result: Any | None = None,  # Optional Amber↔RDKit hydrogen mapping
) -> None:
    """
    Save RDKit molecule to PDB file for debugging hydrogen addition.

    Parameters
    ----------
    mol (Chem.Mol):
        RDKit molecule with hydrogens added.
    path (Any):
        Output file path.
    debug (bool):
        Whether to emit debug logs.

    Returns
    -------
    None:
        This function writes a file and returns nothing.
    """
    target = Path(path)
    if target.suffix.lower() != ".pdb":
        target = target.with_suffix(".pdb")
    target.parent.mkdir(parents=True, exist_ok=True)

    # Optionally attach Amber hydrogen names before export.
    amber_name_map = None
    use_parent_counter = True
    if match_result is not None:
        amber_name_map = {}
        for hydrogen_idx, amber_atom in match_result.matches.items():
            amber_name_map[int(hydrogen_idx)] = amber_atom.name
        # Skip parent-based counting if every hydrogen has Amber naming.
        hydrogen_indices = [
            atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1
        ]
        if hydrogen_indices:
            match_ids = set(amber_name_map.keys())
            if len(match_ids.intersection(hydrogen_indices)) == len(hydrogen_indices):
                use_parent_counter = False

    # Assign PDB info for hydrogen atoms to retain residue context.
    h_count_per_parent = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue

        neighbors = atom.GetNeighbors()
        if not neighbors:
            continue

        parent = neighbors[0]
        parent_info = parent.GetPDBResidueInfo()
        if parent_info is None:
            continue

        parent_idx = parent.GetIdx()

        h_info = Chem.AtomPDBResidueInfo()
        h_info.SetChainId(parent_info.GetChainId())
        h_info.SetResidueName(parent_info.GetResidueName())
        h_info.SetResidueNumber(parent_info.GetResidueNumber())

        amber_name = None
        if amber_name_map is not None:
            amber_name = amber_name_map.get(int(atom.GetIdx()))
        if amber_name:
            h_info.SetName(str(amber_name)[:4].ljust(4))
        else:
            if use_parent_counter:
                h_count_per_parent[parent_idx] = h_count_per_parent.get(parent_idx, 0) + 1
                h_num = h_count_per_parent[parent_idx]
                h_name = f" H{h_num} " if h_num > 1 else " H   "
            else:
                h_name = " H   "
            h_info.SetName(h_name[:4])

        atom.SetPDBResidueInfo(h_info)

    try:
        Chem.MolToPDBFile(mol, str(target))
        if debug:
            n_atoms = mol.GetNumAtoms()
            n_heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1)
            n_h = n_atoms - n_heavy
            print(f"[dump_struct_with_H] Saved {n_atoms} atoms ({n_heavy} heavy + {n_h} H) to {target}")
    except Exception as exc:
        try:
            mol_copy = Chem.RWMol(mol)
            for bond in mol_copy.GetBonds():
                if bond.GetIsAromatic():
                    bond.SetIsAromatic(False)
                    bond.SetBondType(Chem.BondType.SINGLE)
            for atom in mol_copy.GetAtoms():
                atom.SetIsAromatic(False)
            Chem.MolToPDBFile(mol_copy.GetMol(), str(target))
            if debug:
                n_atoms = mol_copy.GetNumAtoms()
                n_heavy = sum(1 for atom in mol_copy.GetAtoms() if atom.GetAtomicNum() != 1)
                n_h = n_atoms - n_heavy
                print(
                    f"[dump_struct_with_H] Saved {n_atoms} atoms ({n_heavy} heavy + {n_h} H) "
                    f"to {target} (fallback)"
                )
        except Exception as exc2:
            print(f"[dump_struct_with_H] Failed to dump PDB to {target}: {exc} | fallback: {exc2}")
