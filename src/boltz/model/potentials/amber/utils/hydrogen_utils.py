"""Utilities for handling RDKit hydrogens in Amber potentials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from rdkit import Chem

from boltz.data.amber.types import AmberAtom

from .topology_utils import AmberTopologyPayload, _construct_cpptraj_bond_connectivity


@dataclass
class HydrogenInfo:
    """Metadata describing an RDKit hydrogen and its parent heavy atom."""

    hydrogen_idx: int
    parent_idx: int
    chain_id: str
    residue_name: str
    residue_id: int
    atom_name: str
    parent_atom_name: str


@dataclass(frozen=True)
class HydrogenMatchResult:
    matches: Dict[int, AmberAtom]
    unmatched_rdkit: List["HydrogenInfo"]
    unmatched_amber: List[Tuple[str, int, str]]


def extract_rdkit_hydrogen_info(
    mol: Chem.Mol,
    *,
    default_residue: str = "UNK",
    debug: bool = False,
) -> List[HydrogenInfo]:
    """Collect metadata for hydrogens in an RDKit molecule."""

    if mol is None:
        return []

    def _pdb_metadata(atom: Chem.Atom) -> Tuple[str, str, int, str]:
        name = atom.GetSymbol()
        residue = default_residue
        residue_id = -1
        chain = ""

        pdb_info = atom.GetPDBResidueInfo()
        if pdb_info is not None:
            raw_name = (pdb_info.GetName() or "").strip()
            if raw_name:
                name = raw_name
            raw_residue = (pdb_info.GetResidueName() or "").strip().upper()
            if raw_residue:
                residue = raw_residue
            try:
                residue_id = int(pdb_info.GetResidueNumber())
            except Exception:
                residue_id = -1
            raw_chain = (pdb_info.GetChainId() or "").strip()
            if raw_chain:
                chain = raw_chain
        elif atom.HasProp("atom_name"):
            prop_name = atom.GetProp("atom_name").strip()
            if prop_name:
                name = prop_name

        return name or atom.GetSymbol(), residue or default_residue, residue_id, chain

    records: Dict[int, HydrogenInfo] = {}
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtom()
        end = bond.GetEndAtom()

        if begin.GetAtomicNum() == 1 and end.GetAtomicNum() != 1:
            hydrogen_atom, parent_atom = begin, end
        elif end.GetAtomicNum() == 1 and begin.GetAtomicNum() != 1:
            hydrogen_atom, parent_atom = end, begin
        else:
            continue

        hydrogen_idx = hydrogen_atom.GetIdx()
        if hydrogen_idx in records:
            continue

        h_name, h_residue, h_residue_id, h_chain = _pdb_metadata(hydrogen_atom)
        parent_name, parent_residue, parent_residue_id, parent_chain = _pdb_metadata(parent_atom)

        residue_id = h_residue_id if h_residue_id >= 0 else parent_residue_id
        residue_name = (h_residue if h_residue_id >= 0 else parent_residue) or default_residue
        chain_id = h_chain or parent_chain

        if residue_id < 0 and debug:
            print(f"[hydrogen_utils] Missing residue id for hydrogen {hydrogen_idx}")

        records[hydrogen_idx] = HydrogenInfo(
            hydrogen_idx=hydrogen_idx,
            parent_idx=parent_atom.GetIdx(),
            chain_id=chain_id,
            residue_name=residue_name,
            residue_id=residue_id,
            atom_name=(h_name or "H").strip() or "H",
            parent_atom_name=(parent_name or parent_atom.GetSymbol()).strip() or parent_atom.GetSymbol(),
        )

    return [records[idx] for idx in sorted(records.keys())]


def match_rdkit_hydrogens(
    payload: AmberTopologyPayload,
    rdkit_connectivity: Dict[Tuple[str, int, str], List[HydrogenInfo]],
    *,
    strict: bool = False,
) -> HydrogenMatchResult:
    """Match RDKit hydrogens to Amber atoms using pre-exported connectivity."""

    amber_connectivity = _construct_cpptraj_bond_connectivity(payload)

    matches: Dict[int, AmberAtom] = {}
    unmatched_rdkit: List[HydrogenInfo] = []
    unmatched_amber: List[Tuple[str, int, str]] = []
    matched_amber_keys: set[Tuple[str, int, str]] = set()

    for parent_key, rdkit_records in rdkit_connectivity.items():
        amber_neighbors = amber_connectivity.get(parent_key, ())
        amber_hydrogens = [neighbor for neighbor in amber_neighbors if neighbor[2].startswith("H")]

        if not amber_hydrogens:
            unmatched_rdkit.extend(rdkit_records)
            continue

        amber_sorted = sorted(amber_hydrogens)
        rdkit_sorted = list(rdkit_records)

        if len(amber_sorted) != len(rdkit_sorted):
            if strict:
                raise ValueError(
                    f"Hydrogen count mismatch for parent {parent_key}: Amber={len(amber_sorted)} vs RDKit={len(rdkit_sorted)}"
                )
            limit = min(len(amber_sorted), len(rdkit_sorted))
            if len(amber_sorted) > limit:
                unmatched_amber.extend(amber_sorted[limit:])
            if len(rdkit_sorted) > limit:
                unmatched_rdkit.extend(rdkit_sorted[limit:])
        else:
            limit = len(rdkit_sorted)

        for rdkit_info, amber_key in zip(rdkit_sorted[:limit], amber_sorted[:limit]):
            entry = payload.atoms.get(amber_key)
            if entry is None:
                if strict:
                    raise KeyError(f"Amber atom not found for key {amber_key}")
                unmatched_rdkit.append(rdkit_info)
                continue
            matches[rdkit_info.hydrogen_idx] = entry
            matched_amber_keys.add(amber_key)

    seen: set[Tuple[str, int, str]] = set(unmatched_amber)
    for neighbor_set in amber_connectivity.values():
        for neighbor in neighbor_set:
            if neighbor[2].startswith("H") and neighbor not in matched_amber_keys and neighbor not in seen:
                unmatched_amber.append(neighbor)
                seen.add(neighbor)

    return HydrogenMatchResult(matches=matches, unmatched_rdkit=unmatched_rdkit, unmatched_amber=unmatched_amber)
