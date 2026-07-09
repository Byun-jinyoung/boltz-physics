"""
Template constraint extractor module.

This module extracts template information from YAML schema and generates
template-based constraints using TemplateConstraintGenerator.

Functions:
    collect_template_info: Extract template info from YAML schema
    generate_template_constraints: Generate constraints using template generators
"""

from typing import Any

from boltz.data.parse.template import (
    TemplateConstraintGenerator,
    MultichainTemplateConstraintGenerator,
)


def collect_template_info(schema: dict) -> tuple[dict, dict]:
    """
    Extract template information from YAML schema.

    Args:
        schema: Parsed YAML schema dict containing sequences with template info

    Returns:
        tuple: (template_info_by_chain, template_structures)
            - template_info_by_chain: {chain_id: {structure_path, chain_id, sequence}}
            - template_structures: {structure_path: {chain_id: {template_chain_id, sequence}}}
    """
    template_info_by_chain: dict[str, dict[str, Any]] = {}
    template_structures: dict[str, dict[str, dict[str, Any]]] = {}

    print('[INFO ] Collect template information from schema (yaml config)')

    for item in schema.get("sequences", []):
        entity_type = next(iter(item.keys())).lower()

        if entity_type == "protein" and "template" in item[entity_type]:
            template_info = item[entity_type]["template"]
            chain_ids = item[entity_type]["id"]
            print(f'  INFO: there is template info for {chain_ids} chain')

            if isinstance(chain_ids, str):
                chain_ids = [chain_ids]

            structure_path = template_info["structure"]

            for chain_id in chain_ids:
                template_info_by_chain[chain_id] = {
                    "structure_path": structure_path,
                    "chain_id": template_info["chain_id"],
                    "sequence": item[entity_type]["sequence"]
                }

                # Group by template structure for multichain processing
                if structure_path not in template_structures:
                    template_structures[structure_path] = {}
                template_structures[structure_path][chain_id] = {
                    "template_chain_id": template_info["chain_id"],
                    "sequence": item[entity_type]["sequence"]
                }

    print(f"[INFO ] Template structures collected: {len(template_structures)} files")

    return template_info_by_chain, template_structures


def generate_template_constraints(
    template_info_by_chain: dict,
    template_structures: dict
) -> list[dict]:
    """
    Generate template constraints using TemplateConstraintGenerator.

    Args:
        template_info_by_chain: Template info dict from collect_template_info()
        template_structures: Template structures dict from collect_template_info()

    Returns:
        List of constraint dicts (nmr_distance, bond, etc.)
    """
    template_constraints: list[dict] = []

    if not template_info_by_chain:
        return template_constraints

    try:
        # Check if we have multiple chains from the same template structure
        multichain_structures = {
            k: v for k, v in template_structures.items() if len(v) > 1
        }
        print(f"[INFO ] Multichain structures detected: {len(multichain_structures)}")

        if multichain_structures:
            print(f"[INFO ] Use multichain template constraint generation for {len(multichain_structures)} structures")
            generator = MultichainTemplateConstraintGenerator()

            # Process multichain templates
            for structure_path, chain_info in multichain_structures.items():
                chain_sequences = {
                    chain_id: info["sequence"]
                    for chain_id, info in chain_info.items()
                }
                template_chain_mapping = {
                    chain_id: info["template_chain_id"]
                    for chain_id, info in chain_info.items()
                }

                print(f"[INFO ] Generating multichain constraints for structure: {structure_path}")
                print(f"      Chains: {list(chain_sequences.keys())}")

                multichain_constraints = generator.generate_multichain_constraints(
                    chain_sequences=chain_sequences,
                    template_structure=structure_path,
                    template_chain_mapping=template_chain_mapping,
                    constraint_type="nmr_distance",
                    distance_buffer=0.0,
                    base_weight=1.0,
                    cb_cb_weight=1.5,
                    disulfide_weight=2.0,
                    sequence_identity_weight=True,
                    include_intra_chain=True,
                    include_cross_chain=True
                )
                template_constraints.extend(multichain_constraints)

            # Handle remaining single-chain templates
            processed_chains: set[str] = set()
            for chain_info in multichain_structures.values():
                processed_chains.update(chain_info.keys())

            remaining_chains = {
                k: v for k, v in template_info_by_chain.items()
                if k not in processed_chains
            }
        else:
            remaining_chains = template_info_by_chain

        # Process single-chain templates with original generator
        if remaining_chains:
            print(f"[INFO ] Using single-chain template constraint generation for {len(remaining_chains)} chains")
            single_generator = TemplateConstraintGenerator()

            for chain_id, info in remaining_chains.items():
                print(f"[INFO ] Generating single-chain template constraints for chain {chain_id}")
                constraints = single_generator.generate_template_constraints(
                    query_sequence=info["sequence"],
                    template_structure=info["structure_path"],
                    template_chain_id=info["chain_id"],
                    query_chain_id=chain_id,
                    base_weight=1.0,
                    cb_cb_weight=1.0,
                    disulfide_weight=5.0
                )
                template_constraints.extend(constraints)

    except Exception as e:
        print(f"[WARNING] Failed to generate template constraints: {e}")

    return template_constraints
