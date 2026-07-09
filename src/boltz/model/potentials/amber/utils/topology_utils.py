"""Utilities for loading Amber topology artifacts exported during constraint generation."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Tuple

from typing import TYPE_CHECKING

from rdkit import Chem

from boltz.data.amber.types import AmberAtom

if TYPE_CHECKING:
    from .hydrogen_utils import HydrogenInfo


@dataclass(frozen=True)
class AmberTopologyPayload:
    """In-memory representation of the exported Amber topology artifact."""

    atoms: Dict[tuple[str, int, str], AmberAtom]
    bonds: Dict[tuple[str, int, str], Tuple[tuple[str, int, str], ...]]
    hydrogens: Dict[tuple[str, int, str], tuple[str, int, str]]


def _artifact_path(amber_dir: Path, chain_id: str) -> Path:
    return amber_dir / f"chain_{chain_id}_topology.json"


def _resolve_amber_directory(processed_dir: Optional[Path]) -> Path:
    """Replicate constraint generator's search logic to locate Amber artifacts."""

    candidates: List[Path] = []

    if processed_dir is not None:
        processed_dir = Path(processed_dir)
        if processed_dir.is_dir():
            if any(processed_dir.glob("chain_*_topology.json")):
                candidates.append(processed_dir)
            amber_subdir = processed_dir / "amber"
            if amber_subdir.is_dir():
                candidates.append(amber_subdir)

    env_dir = os.environ.get("BOLTZ_OUTPUT_DIR")
    if env_dir:
        base = Path(env_dir)
        processed = base / "processed"
        amber_subdir = processed / "amber"
        if amber_subdir.is_dir():
            candidates.append(amber_subdir)
        elif processed.is_dir() and any(processed.glob("chain_*_topology.json")):
            candidates.append(processed)

    boltz_results = sorted(
        Path.cwd().glob("boltz_results_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for root in boltz_results:
        processed = root / "processed"
        amber_subdir = processed / "amber"
        if amber_subdir.is_dir():
            candidates.append(amber_subdir)
        elif processed.is_dir() and any(processed.glob("chain_*_topology.json")):
            candidates.append(processed)

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Amber topology directory not found. Provide processed_dir or set BOLTZ_OUTPUT_DIR."
    )


def _normalize_atom_name(name: str) -> str:
    return name.strip().upper()


def load_amber_topology_payload(processed_dir: Optional[Path], chain_id: str) -> AmberTopologyPayload:
    """Load topology payload exported by :class:`AmberConstraintGenerator`."""

    amber_dir = _resolve_amber_directory(processed_dir)
    artifact = _artifact_path(amber_dir, chain_id)
    if not artifact.exists():
        raise FileNotFoundError(f"Amber topology artifact not found: {artifact}")

    with artifact.open("r", encoding="utf-8") as handle:
        raw_payload = json.load(handle)

    atoms: Dict[tuple[str, int, str], AmberAtom] = {}
    for record in raw_payload.get("atoms", []):
        key = (record["chain_id"], int(record["residue_number"]), _normalize_atom_name(record["name"]))
        atoms[key] = AmberAtom(
            index=int(record["index"]),
            name=_normalize_atom_name(record["name"]),
            type=record["type"],
            charge=float(record["charge"]),
            mass=float(record["mass"]),
            residue_index=int(record["residue_index"]),
            residue_name=record["residue_name"],
            r_vdw=float(record["r_vdw"]),
            epsilon=float(record["epsilon"]),
            gb_radius=float(record.get("gb_radius", 0.0)),
        )

    bonds: Dict[tuple[str, int, str], Tuple[tuple[str, int, str], ...]] = {}
    for record in raw_payload.get("bonds", []):
        atom_key = (
            record["atom"][0],
            int(record["atom"][1]),
            _normalize_atom_name(record["atom"][2]),
        )
        neighbors = []
        for neighbor in record.get("neighbors", []):
            neighbors.append((neighbor[0], int(neighbor[1]), _normalize_atom_name(neighbor[2])))
        bonds[atom_key] = tuple(sorted(neighbors))

    hydrogens: Dict[tuple[str, int, str], tuple[str, int, str]] = {}
    for record in raw_payload.get("hydrogens", []):
        hydrogen_key = (
            record["chain_id"],
            int(record["residue_number"]),
            _normalize_atom_name(record["atom_name"]),
        )
        parent_key = (
            record["chain_id"],
            int(record["residue_number"]),
            _normalize_atom_name(record["parent_atom_name"]),
        )
        hydrogens[hydrogen_key] = parent_key

    if not atoms:
        raise ValueError(f"No atoms available in topology artifact: {artifact}")

    print(
        f"[topology_utils] loaded chain {chain_id}: atoms={len(atoms)}, hydrogens={len(hydrogens)}, bonds={len(bonds)}"
    )

    return AmberTopologyPayload(atoms=atoms, bonds=bonds, hydrogens=hydrogens)


def load_amber_topology_map(processed_dir: Path, chain_id: str) -> Dict[tuple[str, int, str], AmberAtom]:
    """Convenience accessor returning the atom map only."""

    return load_amber_topology_payload(processed_dir, chain_id).atoms


def load_hydrogen_parent_map(processed_dir: Path, chain_id: str) -> Dict[tuple[str, int, str], tuple[str, int, str]]:
    """Convenience accessor returning the hydrogen → parent mapping."""

    return load_amber_topology_payload(processed_dir, chain_id).hydrogens


def _construct_cpptraj_bond_connectivity(
    payload: AmberTopologyPayload,
) -> Dict[tuple[str, int, str], Tuple[tuple[str, int, str], ...]]:
    return payload.bonds


def _construct_rdkit_bond_connectivity(
    mol: Chem.Mol,
    hydrogens: Iterable["HydrogenInfo"],
) -> Dict[tuple[str, int, str], List["HydrogenInfo"]]:
    if mol is None:
        return {}

    hydrogen_map = {record.hydrogen_idx: record for record in hydrogens}
    if not hydrogen_map:
        return {}

    def _metadata(atom: Chem.Atom) -> Tuple[str, str, int, str]:
        pdb_info = atom.GetPDBResidueInfo()
        name = atom.GetSymbol()
        residue = ""
        chain = ""
        residue_id = -1

        if pdb_info is not None:
            raw_name = (pdb_info.GetName() or "").strip()
            if raw_name:
                name = raw_name
            residue = (pdb_info.GetResidueName() or "").strip().upper()
            try:
                residue_id = int(pdb_info.GetResidueNumber())
            except Exception:
                residue_id = -1
            chain = (pdb_info.GetChainId() or "").strip()
        elif atom.HasProp("atom_name"):
            prop_name = atom.GetProp("atom_name").strip()
            if prop_name:
                name = prop_name

        return name or atom.GetSymbol(), residue, residue_id, chain

    groups: DefaultDict[tuple[str, int, str], List["HydrogenInfo"]] = defaultdict(list)
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()

        if begin_idx in hydrogen_map and end_idx not in hydrogen_map:
            hydrogen_idx, parent_idx = begin_idx, end_idx
        elif end_idx in hydrogen_map and begin_idx not in hydrogen_map:
            hydrogen_idx, parent_idx = end_idx, begin_idx
        else:
            continue

        info = hydrogen_map[hydrogen_idx]
        parent_atom = mol.GetAtomWithIdx(parent_idx)
        parent_name, parent_residue, parent_residue_id, parent_chain = _metadata(parent_atom)

        info.parent_idx = parent_idx
        info.parent_atom_name = _normalize_atom_name(parent_name or info.parent_atom_name)

        if info.residue_id < 0:
            info.residue_id = parent_residue_id
        residue_name_candidate = parent_residue or info.residue_name or "UNK"
        info.residue_name = residue_name_candidate.strip().upper() if residue_name_candidate else "UNK"
        chain_candidate = str(info.chain_id or parent_chain or "A").strip()
        info.chain_id = chain_candidate or "A"
        info.atom_name = _normalize_atom_name(info.atom_name or "H")

        parent_key = (
            info.chain_id or "A",
            info.residue_id,
            _normalize_atom_name(info.parent_atom_name or parent_name),
        )
        groups[parent_key].append(info)

    for key in list(groups.keys()):
        groups[key].sort(key=lambda record: (_normalize_atom_name(record.atom_name), record.hydrogen_idx))

    return dict(groups)
