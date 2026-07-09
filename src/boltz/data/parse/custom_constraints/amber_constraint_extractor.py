"""
Amber constraint extractor module.

This module extracts Amber force field information from YAML schema and generates
Amber-based constraints using AmberConstraintGenerator.

Functions:
    collect_amber_info: Extract Amber config from YAML schema (protein)
    generate_amber_constraints: Generate constraints using Amber generator (protein)
    collect_ligand_amber_info: Extract GAFF config from YAML schema (ligand)
    generate_ligand_vdw_params: Generate GAFF-2.11 VDW params for ligands
"""

import traceback
from typing import Any

from boltz.data.amber import AmberConstraintGenerator, AmberForceFieldParams


def collect_amber_info(schema: dict) -> dict[str, dict[str, Any]]:
    """
    Extract Amber force field information from YAML schema.

    Args:
        schema: Parsed YAML schema dict containing sequences with amber info

    Returns:
        amber_info_by_chain: {
            chain_id: {
                sequence: str,
                force_field: str,
                constraint_types: List[str],
                weight_scale: float,
                res_token: Optional[List[int]]
            }
        }
    """
    amber_info_by_chain: dict[str, dict[str, Any]] = {}

    print('[INFO ] Collect Amber information from schema (yaml config)')

    for item in schema.get("sequences", []):
        entity_type = next(iter(item.keys())).lower()

        if entity_type == "protein" and "amber" in item[entity_type]:
            amber_info = item[entity_type]["amber"]
            chain_ids = item[entity_type]["id"]
            print(f'  INFO: there is amber info for {chain_ids} chain')
            print(f'  [DEBUG] amber_info from YAML: {amber_info}')

            if isinstance(chain_ids, str):
                chain_ids = [chain_ids]

            for chain_id in chain_ids:
                constraint_types_from_yaml = amber_info.get(
                    "constraint_types", ["bonds", "angles"]
                )
                print(f'  [DEBUG] constraint_types for chain {chain_id}: {constraint_types_from_yaml}')

                amber_info_by_chain[chain_id] = {
                    "sequence": item[entity_type]["sequence"],
                    "force_field": amber_info.get("force_field", "ff14SB"),
                    "constraint_types": constraint_types_from_yaml,
                    "weight_scale": amber_info.get("weight_scale", 1.0),
                    "res_token": amber_info.get("res_token", None)
                }

    return amber_info_by_chain


def generate_amber_constraints(
    amber_info_by_chain: dict[str, dict[str, Any]],
    chains: dict | None = None
) -> list[dict]:
    """
    Generate Amber force field constraints using AmberConstraintGenerator.

    Args:
        amber_info_by_chain: Amber info dict from collect_amber_info()
        chains: Optional chains dict (currently unused, kept for API compatibility)

    Returns:
        List of constraint dicts (amber_bond, amber_angle, amber_dihedral,
                                   amber_atom_charge, amber_vdw_param)
    """
    amber_constraints: list[dict] = []

    if not amber_info_by_chain:
        return amber_constraints

    try:
        print(f"[INFO ] Generating Amber constraints for {len(amber_info_by_chain)} chains")

        # Get first chain's config for generator initialization
        first_chain_id = list(amber_info_by_chain.keys())[0]
        first_chain_info = amber_info_by_chain[first_chain_id]

        # Create Amber constraint generator
        amber_generator = AmberConstraintGenerator(
            force_field_params=AmberForceFieldParams(
                force_field_name=first_chain_info["force_field"]
            ),
        )

        # Generate constraints for each chain
        for chain_id, info in amber_info_by_chain.items():
            print(f"[INFO ] Generating Amber constraints for chain {chain_id}")
            print(f"[DEBUG] Passing constraint_types to generator: {info['constraint_types']}")

            constraints = amber_generator.generate_constraints(
                sequence=info["sequence"],
                chain_id=chain_id,
                constraint_types=info["constraint_types"],
                solvate=False,  # Don't solvate for constraint generation
            )
            amber_constraints.extend(constraints)
            print(f"  INFO: Generated {len(constraints)} Amber constraints for chain {chain_id}")

        print(f"[INFO ] Total Amber constraints generated: {len(amber_constraints)}")

    except Exception as e:
        print(f"[WARNING] Failed to generate Amber constraints: {e}")
        traceback.print_exc()

    return amber_constraints


def collect_ligand_amber_info(schema: dict) -> dict[str, dict[str, Any]]:
    """
    Extract Amber GAFF configuration for ligand entities from YAML schema.

    Analogous to collect_amber_info() but for entity_type == "ligand".
    Only processes ligands defined via "smiles" key (CCD not supported —
    CCD atom ordering may differ from OpenFF canonical order).

    Args:
        schema: Parsed YAML schema dict

    Returns:
        {
          chain_id: {
            "smiles": str,
            "force_field": str,         # default "gaff-2.11"
            "constraint_types": list,   # e.g. ["vdw"]
          }
        }
    """
    ligand_amber_info: dict[str, dict[str, Any]] = {}

    for item in schema.get("sequences", []):
        entity_type = next(iter(item.keys())).lower()
        if entity_type != "ligand":
            continue
        entity_data = item[entity_type]
        if "amber" not in entity_data:
            continue
        if "smiles" not in entity_data:
            print("[WARN] ligand amber 설정 발견했으나 'smiles' 키 없음 "
                  "(ccd 미지원). 건너뜀.")
            continue

        amber_info = entity_data["amber"]
        chain_ids = entity_data["id"]
        if isinstance(chain_ids, str):
            chain_ids = [chain_ids]

        for chain_id in chain_ids:
            ligand_amber_info[chain_id] = {
                "smiles": entity_data["smiles"],
                "force_field": amber_info.get("force_field", "gaff-2.11"),
                "constraint_types": amber_info.get("constraint_types", ["vdw"]),
            }
            print(f"[INFO ] Ligand chain {chain_id}: GAFF amber info 수집됨")

    return ligand_amber_info


def generate_ligand_gaff_topology(
    ligand_amber_info: dict[str, dict[str, Any]],
    chains: dict,
    chain_to_idx: dict,
    atom_idx_map: dict,
) -> tuple[list, list, list, list]:
    """Generate GAFF VDW params + bond pairs + H VDW params + charges for ligand atoms.

    Returns four lists that map to StructureV2.amber_vdw_params,
    .ligand_bond_pairs, .ligand_h_params, and .amber_atom_charges.

    Atom ordering guarantee:
        LigandGAFFExtractor uses OpenFF (which uses RDKit internally) for SMILES parsing.
        Boltz uses RDKit MolFromSmiles. Both yield identical canonical heavy-atom order.
        _extract_bonds() uses the same RDKit canonical order for bond indices.

    Args:
        ligand_amber_info: Output of collect_ligand_amber_info()
        chains: dict of {chain_name: ParsedChain}
        chain_to_idx: dict of {chain_name: asym_id}
        atom_idx_map: {(chain_name, res.idx, atom.name): (chain_idx, res_idx, global_atom_idx)}

    Returns:
        (vdw_params, bond_data, h_params_data, charge_data)
        - vdw_params: list[(chain_idx, res_idx, global_atom_idx, r_vdw, epsilon)]
          compatible with AmberVDWParam dtype
        - bond_data: list[(global_i, global_j, bond_order)]
          compatible with LigandBondPair dtype
        - h_params_data: list[(parent_global_idx, r_vdw, epsilon, charge)]
          compatible with LigandHParam dtype (one per parent heavy atom)
        - charge_data: list[(chain_idx, res_idx, global_atom_idx, charge)]
          compatible with AmberAtomCharge dtype (ligand heavy atom charges)
    """
    from boltz.data.amber.ligand_gaff_extractor import LigandGAFFExtractor

    vdw_params: list[tuple[int, int, int, float, float]] = []
    bond_data: list[tuple[int, int, float]] = []
    h_params_data: list[tuple[int, float, float, float]] = []
    charge_data: list[tuple[int, int, int, float]] = []

    if not ligand_amber_info:
        return vdw_params, bond_data, h_params_data, charge_data

    for chain_id, info in ligand_amber_info.items():
        if "vdw" not in info.get("constraint_types", []):
            continue

        smiles = info["smiles"]
        force_field = info.get("force_field", "gaff-2.11")

        extractor = LigandGAFFExtractor(forcefield=force_field)
        full = extractor.extract_full_params(smiles)
        heavy_vdw = full["heavy_vdw"]
        h_vdw_by_parent = full["h_vdw_by_parent"]  # local_heavy_idx → (r_vdw, eps)
        local_bonds = full["bonds"]                  # [(local_i, local_j, bond_order)]
        heavy_charges = full["heavy_charges"]         # list[float], Gasteiger charges
        h_charges_by_parent = full["h_charges_by_parent"]  # local_heavy_idx → charge

        if not heavy_vdw:
            raise RuntimeError(
                f"chain '{chain_id}': GAFF VDW 파라미터 추출 결과 비어있음 "
                f"(SMILES='{smiles[:60]}'). antechamber PATH 및 SMILES 확인."
            )

        # Remap GAFF params when warhead transform removed leaving group atoms
        transformed_smiles = info.get("transformed_smiles")
        if transformed_smiles is not None:
            from rdkit import Chem
            mol_orig = Chem.MolFromSmiles(smiles)
            mol_trans = Chem.MolFromSmiles(transformed_smiles)
            # Clean atom map numbers from warhead transform
            for atom in mol_trans.GetAtoms():
                atom.SetAtomMapNum(0)
            # match[i] = index in mol_orig for atom i in mol_trans
            match = mol_orig.GetSubstructMatch(mol_trans)
            if len(match) != mol_trans.GetNumAtoms():
                # Fallback: MCS with bond-order-agnostic matching
                # Handles warhead transforms that change bond order (e.g. aldehyde C=O → C-O)
                from rdkit.Chem import rdFMCS
                mcs = rdFMCS.FindMCS(
                    [mol_orig, mol_trans],
                    bondCompare=rdFMCS.BondCompare.CompareAny,
                )
                mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
                match_orig = mol_orig.GetSubstructMatch(mcs_mol)
                match_trans = mol_trans.GetSubstructMatch(mcs_mol)
                if len(match_orig) == len(match_trans) and len(match_trans) == mol_trans.GetNumAtoms():
                    # Build match in same format: match[trans_idx] = orig_idx
                    orig_map = {match_trans[i]: match_orig[i] for i in range(len(match_trans))}
                    match = tuple(orig_map[i] for i in range(mol_trans.GetNumAtoms()))
                else:
                    raise RuntimeError(
                        f"chain '{chain_id}': SubstructMatch and MCS both failed between "
                        f"original ({mol_orig.GetNumAtoms()} atoms) and "
                        f"transformed ({mol_trans.GetNumAtoms()} atoms) SMILES."
                    )
            # Reorder GAFF params to match transformed mol's atom order
            heavy_vdw = [heavy_vdw[match[i]] for i in range(len(match))]
            heavy_charges = [heavy_charges[match[i]] for i in range(len(match))]
            # Remap h_vdw_by_parent and h_charges_by_parent
            orig_to_trans = {match[i]: i for i in range(len(match))}
            h_vdw_by_parent = {
                orig_to_trans[k]: v for k, v in h_vdw_by_parent.items()
                if k in orig_to_trans
            }
            h_charges_by_parent = {
                orig_to_trans[k]: v for k, v in h_charges_by_parent.items()
                if k in orig_to_trans
            }
            # Remap bond indices (drop bonds involving removed atoms)
            local_bonds = [
                (orig_to_trans[i], orig_to_trans[j], bo)
                for i, j, bo in local_bonds
                if i in orig_to_trans and j in orig_to_trans
            ]
            print(
                f"[INFO ] chain '{chain_id}': warhead GAFF remap "
                f"({mol_orig.GetNumAtoms()} → {mol_trans.GetNumAtoms()} heavy atoms)"
            )

        parsed_chain = chains.get(chain_id)
        if parsed_chain is None:
            raise ValueError(f"chain '{chain_id}' not in parsed chains.")
        if len(parsed_chain.residues) != 1:
            raise ValueError(
                f"chain '{chain_id}': {len(parsed_chain.residues)} residues "
                "(단일 residue ligand만 지원)."
            )

        residue = parsed_chain.residues[0]
        heavy_atoms = [a for a in residue.atoms if a.element != 1]

        if len(heavy_atoms) != len(heavy_vdw):
            raise RuntimeError(
                f"chain '{chain_id}': heavy atom 수 불일치 "
                f"(GAFF={len(heavy_vdw)}, Boltz={len(heavy_atoms)}). "
                "SMILES atom ordering 불일치. CCD ligand 미지원."
            )

        # Build local_heavy_idx → global_atom_idx mapping
        local_to_global: list[int] = []
        for local_idx, (atom, (r_vdw, epsilon)) in enumerate(zip(heavy_atoms, heavy_vdw)):
            key = (chain_id, residue.idx, atom.name)
            if key not in atom_idx_map:
                raise KeyError(f"atom key {key} not in atom_idx_map.")
            chain_idx, res_idx_global, global_atom_idx = atom_idx_map[key]
            vdw_params.append((chain_idx, res_idx_global, global_atom_idx, r_vdw, epsilon))
            local_to_global.append(global_atom_idx)
            # Heavy atom charge → AmberAtomCharge format
            if local_idx < len(heavy_charges):
                q = heavy_charges[local_idx]
                if abs(q) >= 1e-6:
                    charge_data.append((chain_idx, res_idx_global, global_atom_idx, q))

        # Convert local bond indices to global indices
        for local_i, local_j, bond_order in local_bonds:
            if local_i < len(local_to_global) and local_j < len(local_to_global):
                global_i = local_to_global[local_i]
                global_j = local_to_global[local_j]
                bond_data.append((min(global_i, global_j), max(global_i, global_j), bond_order))

        # Convert H params: local_heavy_idx → parent_global_idx (with charge)
        for local_heavy_idx, (h_r_vdw, h_epsilon) in h_vdw_by_parent.items():
            if local_heavy_idx < len(local_to_global):
                parent_global_idx = local_to_global[local_heavy_idx]
                h_charge = h_charges_by_parent.get(local_heavy_idx, 0.0)
                h_params_data.append((parent_global_idx, h_r_vdw, h_epsilon, h_charge))

        n_charges = sum(1 for c in heavy_charges if abs(c) >= 1e-6) if heavy_charges else 0
        print(
            f"[INFO ] chain '{chain_id}': GAFF VDW {len(heavy_vdw)}개, "
            f"bonds {len(local_bonds)}개, H parents {len(h_vdw_by_parent)}개, "
            f"charges {n_charges}개 생성"
        )

    return vdw_params, bond_data, h_params_data, charge_data
