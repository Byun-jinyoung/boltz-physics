#!/usr/bin/env python3
"""
TM-score metric calculation module.

Calculates TM-score and RMSD for protein structure comparison.

Usage:
    from metrics.tmscore_metric import calculate_TMScore

    result = calculate_TMScore(
        native_path="native.pdb",
        model_path="model.cif",
        chain_ids=["A", "B"]  # optional, uses all chains if None
    )
    # result = {"tm_score": 0.85, "rmsd": 2.3}

Dependencies:
    pip install tmtools biopython
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa


# One-letter amino acid codes
AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
    # Non-standard
    'MSE': 'M', 'SEC': 'C', 'PYL': 'K', 'SEP': 'S', 'TPO': 'T',
    'PTR': 'Y', 'CSO': 'C', 'HYP': 'P',
}


def load_structure(structure_path: Union[str, Path], structure_id: str = "structure"):
    """
    Load a structure from PDB or CIF file.

    Args:
        structure_path: Path to structure file
        structure_id: ID to assign to structure

    Returns:
        BioPython Structure object
    """
    path = Path(structure_path)

    if path.suffix.lower() == ".cif":
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = parser.get_structure(structure_id, str(path))

    return structure


def extract_ca_coords_and_sequence(
    structure,
    chain_ids: Optional[List[str]] = None
) -> Tuple[np.ndarray, str]:
    """
    Extract CA atom coordinates and sequence from structure.

    Args:
        structure: BioPython Structure object
        chain_ids: List of chain IDs to include (None = all chains)

    Returns:
        Tuple of (coords array shape (N, 3), sequence string)
    """
    coords = []
    sequence = []

    for model in structure:
        for chain in model:
            if chain_ids is not None and chain.id not in chain_ids:
                continue

            for residue in chain:
                # Skip non-amino acid residues
                if residue.id[0] != " ":  # HETATM
                    continue

                resname = residue.resname
                if resname not in AA_3TO1:
                    continue

                # Get CA atom
                if "CA" not in residue:
                    continue

                ca_atom = residue["CA"]
                coords.append(ca_atom.coord)
                sequence.append(AA_3TO1.get(resname, "X"))

        break  # Only first model

    if not coords:
        raise ValueError("No CA atoms found in structure")

    return np.array(coords, dtype=np.float64), "".join(sequence)


def calculate_TMScore(
    native_path: Union[str, Path],
    model_path: Union[str, Path],
    chain_ids: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Calculate TM-score and RMSD between native and model structures.

    TM-score is normalized by the length of the native structure.
    Values range from 0 to 1, where:
        - TM-score > 0.5: same fold
        - TM-score > 0.17: random structural similarity

    Args:
        native_path: Path to native/reference structure (PDB or CIF)
        model_path: Path to predicted model structure (PDB or CIF)
        chain_ids: List of chain IDs to include in calculation.
                   If None, uses all protein chains.

    Returns:
        Dictionary containing:
            - tm_score: TM-score normalized by native length (0-1)
            - tm_score_model: TM-score normalized by model length (0-1)
            - rmsd: RMSD after optimal superposition in Angstroms

    Raises:
        FileNotFoundError: If structure files don't exist
        ValueError: If no CA atoms found or structures can't be aligned
        ImportError: If tmtools package is not installed

    Example:
        >>> result = calculate_TMScore("native.pdb", "model.cif")
        >>> print(f"TM-score: {result['tm_score']:.3f}")
        TM-score: 0.892

    TM-score Interpretation:
        < 0.17: Random structural similarity
        0.17 - 0.50: Possibly same fold
        > 0.50: Same fold (with high confidence)
        > 0.80: Very similar structures
    """
    try:
        from tmtools import tm_align
    except ImportError as e:
        raise ImportError(
            "tmtools package not installed. Install with: pip install tmtools"
        ) from e

    native_path = Path(native_path)
    model_path = Path(model_path)

    if not native_path.exists():
        raise FileNotFoundError(f"Native structure not found: {native_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model structure not found: {model_path}")

    # Load structures
    native_struct = load_structure(native_path, "native")
    model_struct = load_structure(model_path, "model")

    # Extract CA coordinates and sequences
    native_coords, native_seq = extract_ca_coords_and_sequence(native_struct, chain_ids)
    model_coords, model_seq = extract_ca_coords_and_sequence(model_struct, chain_ids)

    # Run TM-align
    # tm_align expects (coords1, coords2, seq1, seq2) and returns alignment result
    result = tm_align(native_coords, model_coords, native_seq, model_seq)

    return {
        "tm_score": result.tm_norm_chain1,  # Normalized by native (chain1) length
        "tm_score_model": result.tm_norm_chain2,  # Normalized by model (chain2) length
        "rmsd": result.rmsd,
    }


def calculate_TMScore_per_chain(
    native_path: Union[str, Path],
    model_path: Union[str, Path],
    chain_ids: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Calculate TM-score for each chain individually.

    Args:
        native_path: Path to native structure
        model_path: Path to model structure
        chain_ids: List of chain IDs to evaluate (None = all chains)

    Returns:
        Dictionary mapping chain_id to result dict containing tm_score, rmsd
    """
    native_struct = load_structure(native_path, "native")
    model_struct = load_structure(model_path, "model")

    # Get available chains
    native_chains = set()
    for model in native_struct:
        for chain in model:
            native_chains.add(chain.id)
        break

    model_chains = set()
    for model in model_struct:
        for chain in model:
            model_chains.add(chain.id)
        break

    # Find common chains
    if chain_ids is not None:
        common_chains = set(chain_ids) & native_chains & model_chains
    else:
        common_chains = native_chains & model_chains

    results = {}
    for chain_id in sorted(common_chains):
        try:
            result = calculate_TMScore(
                native_path, model_path,
                chain_ids=[chain_id]
            )
            results[chain_id] = result
        except Exception as e:
            results[chain_id] = {
                "tm_score": float("nan"),
                "tm_score_model": float("nan"),
                "rmsd": float("nan"),
                "error": str(e)
            }

    return results


def calculate_TMScore_batch(
    native_path: Union[str, Path],
    model_paths: List[Union[str, Path]],
    chain_ids: Optional[List[str]] = None
) -> List[Dict[str, float]]:
    """
    Calculate TM-score for multiple model structures against the same native.

    Args:
        native_path: Path to native/reference structure
        model_paths: List of paths to predicted model structures
        chain_ids: List of chain IDs to include in calculation

    Returns:
        List of result dictionaries, one per model
    """
    results = []
    for model_path in model_paths:
        try:
            result = calculate_TMScore(
                native_path, model_path,
                chain_ids=chain_ids
            )
        except Exception as e:
            result = {
                "tm_score": float("nan"),
                "tm_score_model": float("nan"),
                "rmsd": float("nan"),
                "error": str(e)
            }
        results.append(result)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Calculate TM-score metrics")
    parser.add_argument("native", help="Path to native structure (PDB/CIF)")
    parser.add_argument("model", help="Path to model structure (PDB/CIF)")
    parser.add_argument(
        "--chains", type=str, default=None,
        help="Comma-separated chain IDs to include (e.g., 'A,B')"
    )
    parser.add_argument(
        "--per-chain", action="store_true",
        help="Calculate TM-score for each chain separately"
    )

    args = parser.parse_args()

    chain_ids = args.chains.split(",") if args.chains else None

    if args.per_chain:
        results = calculate_TMScore_per_chain(
            args.native, args.model,
            chain_ids=chain_ids
        )
        for chain_id, result in results.items():
            print(f"Chain {chain_id}:")
            print(f"  TM-score: {result['tm_score']:.4f}")
            print(f"  RMSD:     {result['rmsd']:.2f} Å")
    else:
        result = calculate_TMScore(
            args.native, args.model,
            chain_ids=chain_ids
        )
        print(f"TM-score (native norm): {result['tm_score']:.4f}")
        print(f"TM-score (model norm):  {result['tm_score_model']:.4f}")
        print(f"RMSD:                   {result['rmsd']:.2f} Å")
