"""Multi-model PDB format for trajectory visualization.

This module provides functions for generating multi-model PDB files from
trajectory data, specifically designed for VMD compatibility.

The key insight is that VMD uses the first MODEL's coordinates to infer
bond topology. By placing the final (converged) structure as MODEL 1,
VMD correctly determines bonds and applies them to all subsequent frames,
avoiding the "mesh" visualization problem with noisy intermediate structures.
"""

from typing import Union

from boltz.data.types import Structure, StructureV2
from boltz.data.write.pdb import to_pdb


def to_multimodel_pdb(
    structures: list[Union[Structure, StructureV2]],
    step_indices: list[int],
    reference_step_idx: int = -1,
    boltz2: bool = False,
) -> str:
    """Write multiple structures into a Multi-model PDB file.

    This format is useful for trajectory visualization in VMD, which uses
    the first MODEL's coordinates to infer bond topology. By placing the
    final (well-formed) structure as MODEL 1, VMD correctly determines
    bonds and applies them to all subsequent frames.

    Parameters
    ----------
    structures : list[Structure | StructureV2]
        List of Structure objects, one for each step
    step_indices : list[int]
        Original step indices for each structure (for REMARK annotation)
    reference_step_idx : int
        Index of the structure to use as MODEL 1 (default: -1, i.e., last step).
        This structure's coordinates will be used by VMD for topology inference.
    boltz2 : bool
        Whether to use Boltz2 format

    Returns
    -------
    str
        Multi-model PDB string with MODEL/ENDMDL records

    Notes
    -----
    MODEL ordering strategy:
        MODEL 1: reference step (last step by default, with proper geometry)
        MODEL 2: step 0
        MODEL 3: step 1
        ...
        MODEL N: step N-2 (skipping reference if in middle)

    This ensures VMD infers correct topology from the well-formed structure
    while preserving logical ordering for other steps.

    Example
    -------
    >>> structures = [struct_step_0, struct_step_1, ..., struct_step_99]
    >>> step_indices = list(range(100))
    >>> pdb_content = to_multimodel_pdb(structures, step_indices)
    >>> # MODEL 1 will be step 99 (last), MODEL 2 will be step 0, etc.
    """
    if len(structures) != len(step_indices):
        msg = f"Length mismatch: {len(structures)} structures vs {len(step_indices)} step_indices"
        raise ValueError(msg)

    if len(structures) == 0:
        return "END\n"

    pdb_lines = []

    # Resolve negative index
    if reference_step_idx < 0:
        reference_step_idx = len(structures) + reference_step_idx

    # Validate reference index
    if reference_step_idx < 0 or reference_step_idx >= len(structures):
        msg = f"Invalid reference_step_idx: {reference_step_idx} for {len(structures)} structures"
        raise ValueError(msg)

    # Build ordered indices: reference first, then others in original order
    ordered_indices = [reference_step_idx]
    ordered_indices.extend(i for i in range(len(structures)) if i != reference_step_idx)

    for model_num, struct_idx in enumerate(ordered_indices, start=1):
        structure = structures[struct_idx]
        original_step = step_indices[struct_idx]

        # MODEL record
        pdb_lines.append(f"MODEL     {model_num:4d}")
        pdb_lines.append(f"REMARK   4 STEP {original_step:4d}")

        # Generate PDB content using existing to_pdb()
        single_pdb = to_pdb(structure, plddts=None, boltz2=boltz2)

        # Remove END and trailing empty lines from single PDB
        single_pdb_lines = single_pdb.rstrip().split("\n")
        filtered_lines = [
            line for line in single_pdb_lines
            if not line.strip().startswith("END") and line.strip()
        ]
        pdb_lines.extend(filtered_lines)

        # ENDMDL record
        pdb_lines.append("ENDMDL".ljust(80))

    # Final END record
    pdb_lines.append("END".ljust(80))

    return "\n".join(pdb_lines)
