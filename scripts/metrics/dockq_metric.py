#!/usr/bin/env python3
"""
DockQ metric calculation module.

Calculates DockQ, fnat, iRMSD, lRMSD for protein-protein docking evaluation.

Usage:
    from metrics.dockq_metric import calculate_DockQ

    result = calculate_DockQ(
        native_path="native.pdb",
        model_path="model.cif",
        chain_map={"A": "A", "B": "B"}  # optional, auto-detected if None
    )
    # result = {"DockQ": 0.85, "fnat": 0.9, "iRMSD": 1.2, "lRMSD": 2.5}

Dependencies:
    pip install DockQ biopython
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Structure import Structure

AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
    'MSE': 'M', 'SEC': 'C', 'PYL': 'K', 'SEP': 'S', 'TPO': 'T',
    'PTR': 'Y', 'CSO': 'C', 'HYP': 'P',
}


def _load_structure(structure_path: Union[str, Path]) -> Structure:
    """Load a PDB or CIF structure."""
    path = Path(structure_path)
    if path.suffix.lower() == ".cif":
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parser.get_structure("structure", str(path))


def get_chain_sequences(structure_path: Union[str, Path]) -> Dict[str, str]:
    """
    Extract amino acid sequence for each chain in a structure.

    Returns:
        Dictionary mapping chain_id to one-letter amino acid sequence
    """
    structure = _load_structure(structure_path)
    chain_seqs = {}
    for model in structure:
        for chain in model:
            seq = []
            for res in chain.get_residues():
                if res.id[0] != " ":
                    continue
                aa = AA_3TO1.get(res.resname)
                if aa:
                    seq.append(aa)
            if seq:
                chain_seqs[chain.id] = "".join(seq)
        break  # Only first model
    return chain_seqs


def auto_detect_chain_map(
    native_path: Union[str, Path],
    model_path: Union[str, Path]
) -> Dict[str, str]:
    """
    Auto-detect chain mapping between native and model structures
    using sequence similarity.

    For each native chain, finds the model chain whose sequence is
    the best match (longest common substring ratio). This handles
    cases where chain IDs differ or are swapped between native and model.

    Args:
        native_path: Path to native structure
        model_path: Path to model structure

    Returns:
        Chain mapping dictionary {native_chain: model_chain}
    """
    native_seqs = get_chain_sequences(native_path)
    model_seqs = get_chain_sequences(model_path)

    if len(native_seqs) < 2:
        raise ValueError(
            f"Need at least 2 protein chains in native. Found: {list(native_seqs.keys())}"
        )
    if len(model_seqs) < 2:
        raise ValueError(
            f"Need at least 2 protein chains in model. Found: {list(model_seqs.keys())}"
        )

    # Score all (native_chain, model_chain) pairs by sequence similarity
    chain_map = {}
    used_model_chains = set()

    # Sort native chains by sequence length (longest first) for greedy matching
    native_sorted = sorted(native_seqs.keys(), key=lambda c: len(native_seqs[c]), reverse=True)

    for nat_chain in native_sorted:
        nat_seq = native_seqs[nat_chain]
        best_score = -1
        best_model_chain = None

        for mod_chain, mod_seq in model_seqs.items():
            if mod_chain in used_model_chains:
                continue
            score = _sequence_similarity(nat_seq, mod_seq)
            if score > best_score:
                best_score = score
                best_model_chain = mod_chain

        if best_model_chain is not None:
            chain_map[nat_chain] = best_model_chain
            used_model_chains.add(best_model_chain)

    if len(chain_map) < 2:
        raise ValueError(
            f"Could not map at least 2 chains. "
            f"Native: {list(native_seqs.keys())}, Model: {list(model_seqs.keys())}"
        )

    return chain_map


def _sequence_similarity(seq1: str, seq2: str) -> float:
    """
    Compute sequence similarity as the fraction of matching residues
    using the shorter sequence as reference.

    For sequences of different lengths, checks if one contains the other
    (substring match). For equal lengths, computes identity ratio.
    """
    if not seq1 or not seq2:
        return 0.0

    # Check containment (handles cases where model has extra/fewer residues)
    shorter, longer = (seq1, seq2) if len(seq1) <= len(seq2) else (seq2, seq1)

    if shorter in longer:
        return len(shorter) / len(longer)

    # Sliding window: find best alignment of shorter within longer
    best_matches = 0
    for offset in range(len(longer) - len(shorter) + 1):
        matches = sum(
            1 for i, c in enumerate(shorter)
            if c == longer[offset + i]
        )
        best_matches = max(best_matches, matches)

    return best_matches / len(longer) if longer else 0.0


def calculate_DockQ(
    native_path: Union[str, Path],
    model_path: Union[str, Path],
    chain_map: Optional[Dict[str, str]] = None,
    no_align: bool = False
) -> Dict[str, float]:
    """
    Calculate DockQ metrics for a predicted structure against native.

    DockQ is computed for all interfaces between chains. The chain with
    more residues is automatically treated as the receptor.

    Args:
        native_path: Path to native/reference structure (PDB or CIF)
        model_path: Path to predicted model structure (PDB or CIF)
        chain_map: Mapping from native chains to model chains.
                   Format: {native_chain_id: model_chain_id}
                   If None, auto-detected assuming same chain names.
        no_align: If True, skip sequence alignment and use residue numbering directly

    Returns:
        Dictionary containing:
            - DockQ: Overall docking quality score (0-1, higher is better)
            - fnat: Fraction of native contacts preserved (0-1)
            - iRMSD: Interface RMSD in Angstroms
            - lRMSD: Ligand RMSD after receptor superposition in Angstroms

    Raises:
        FileNotFoundError: If structure files don't exist
        ValueError: If chain mapping is invalid
        ImportError: If DockQ package is not installed

    Example:
        >>> result = calculate_DockQ("native.pdb", "model.cif")
        >>> print(f"DockQ: {result['DockQ']:.3f}")
        DockQ: 0.856

    DockQ Score Interpretation:
        0.00 - 0.23: Incorrect
        0.23 - 0.49: Acceptable
        0.49 - 0.80: Medium quality
        0.80 - 1.00: High quality
    """
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    except ImportError as e:
        raise ImportError(
            "DockQ package not installed. Install with: pip install DockQ"
        ) from e

    native_path = Path(native_path)
    model_path = Path(model_path)

    if not native_path.exists():
        raise FileNotFoundError(f"Native structure not found: {native_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model structure not found: {model_path}")

    # Auto-detect chain mapping if not provided
    if chain_map is None:
        chain_map = auto_detect_chain_map(native_path, model_path)

    # Load structures using DockQ's loader
    native = load_PDB(str(native_path))
    model = load_PDB(str(model_path))

    # Run DockQ calculation
    results, total_dockq = run_on_all_native_interfaces(
        model, native,
        chain_map=chain_map,
        no_align=no_align
    )

    # Aggregate results across all interfaces
    # If multiple interfaces, use the average or the main interface
    if not results:
        return {
            "DockQ": float("nan"),
            "fnat": float("nan"),
            "iRMSD": float("nan"),
            "lRMSD": float("nan"),
            "error": "No interfaces found"
        }

    # For single interface, return directly
    # For multiple interfaces, return the total/average DockQ and best interface metrics
    dockq_scores = []
    fnat_scores = []
    irmsd_scores = []
    lrmsd_scores = []

    for interface_key, metrics in results.items():
        dockq_scores.append(metrics.get("DockQ", 0.0))
        fnat_scores.append(metrics.get("fnat", 0.0))
        irmsd_scores.append(metrics.get("iRMSD", float("inf")))
        lrmsd_scores.append(metrics.get("LRMSD", float("inf")))

    # Return average across interfaces
    # Note: total_dockq from DockQ library is the SUM, not average.
    # For proper [0,1] range, we compute the average ourselves.
    return {
        "DockQ": sum(dockq_scores) / len(dockq_scores),
        "fnat": sum(fnat_scores) / len(fnat_scores),
        "iRMSD": sum(irmsd_scores) / len(irmsd_scores),
        "lRMSD": sum(lrmsd_scores) / len(lrmsd_scores),
    }


def calculate_DockQ_batch(
    native_path: Union[str, Path],
    model_paths: List[Union[str, Path]],
    chain_map: Optional[Dict[str, str]] = None,
    no_align: bool = False
) -> List[Dict[str, float]]:
    """
    Calculate DockQ metrics for multiple model structures against the same native.

    Args:
        native_path: Path to native/reference structure
        model_paths: List of paths to predicted model structures
        chain_map: Mapping from native chains to model chains
        no_align: If True, skip sequence alignment

    Returns:
        List of result dictionaries, one per model
    """
    results = []
    for model_path in model_paths:
        try:
            result = calculate_DockQ(
                native_path, model_path,
                chain_map=chain_map,
                no_align=no_align
            )
        except Exception as e:
            result = {
                "DockQ": float("nan"),
                "fnat": float("nan"),
                "iRMSD": float("nan"),
                "lRMSD": float("nan"),
                "error": str(e)
            }
        results.append(result)

    return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Calculate DockQ metrics")
    parser.add_argument("native", help="Path to native structure (PDB/CIF)")
    parser.add_argument("model", help="Path to model structure (PDB/CIF)")
    parser.add_argument(
        "--chain-map", type=str, default=None,
        help='Chain mapping as JSON, e.g., \'{"A": "A", "B": "B"}\''
    )
    parser.add_argument(
        "--no-align", action="store_true",
        help="Skip sequence alignment, use residue numbering directly"
    )

    args = parser.parse_args()

    chain_map = json.loads(args.chain_map) if args.chain_map else None

    result = calculate_DockQ(
        args.native, args.model,
        chain_map=chain_map,
        no_align=args.no_align
    )

    print(f"DockQ:  {result['DockQ']:.4f}")
    print(f"fnat:   {result['fnat']:.4f}")
    print(f"iRMSD:  {result['iRMSD']:.2f} Å")
    print(f"lRMSD:  {result['lRMSD']:.2f} Å")
