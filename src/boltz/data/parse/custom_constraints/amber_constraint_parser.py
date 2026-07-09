"""
Custom constraint parser module.

This module parses custom constraint dictionaries into typed tuples
that can be converted to numpy arrays for model processing.

Handles both Amber force field constraints and distance constraints.

Functions:
    parse_amber_bond: Parse amber_bond constraint dict
    parse_amber_angle: Parse amber_angle constraint dict
    parse_amber_dihedral: Parse amber_dihedral constraint dict
    parse_amber_atom_charge: Parse amber_atom_charge constraint dict
    parse_amber_vdw_param: Parse amber_vdw_param constraint dict
    parse_nmr_distance: Parse nmr_distance constraint dict
    parse_min_distance: Parse min_distance constraint dict
    parse_group_distance: Parse group_distance constraint dict
    parse_custom_constraints: Main dispatcher for parsing all custom constraints
"""

from typing import Any


def parse_amber_bond(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, int, int, int, float, float]:
    """
    Parse amber_bond constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_bond" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (c1, c2, r1, r2, a1, a2, equilibrium_distance, weight)

    Raises:
        ValueError: If required fields are missing or invalid
    """
    bond = constraint["amber_bond"]

    if (
        "atom1" not in bond
        or "atom2" not in bond
        or "equilibrium_distance" not in bond
    ):
        msg = "Amber bond constraint was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name
    c1, r1, a1 = tuple(bond["atom1"])
    c2, r2, a2 = tuple(bond["atom2"])

    equilibrium_distance = float(bond["equilibrium_distance"])
    weight = float(bond.get("weight", 1.0))

    # Validate equilibrium distance
    if equilibrium_distance <= 0:
        msg = f"Equilibrium distance must be positive, got {equilibrium_distance}"
        raise ValueError(msg)

    # Convert to internal indices (1-indexed to 0-indexed)
    c1, r1, a1 = atom_idx_map[(c1, r1 - 1, a1)]
    c2, r2, a2 = atom_idx_map[(c2, r2 - 1, a2)]

    return (c1, c2, r1, r2, a1, a2, equilibrium_distance, weight)


def parse_amber_angle(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, int, int, int, int, int, int, float, float, float, float]:
    """
    Parse amber_angle constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_angle" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (c1, c2, c3, r1, r2, r3, a1, a2, a3,
                equilibrium_angle, equilibrium_distance, force_constant, weight)

    Raises:
        ValueError: If required fields are missing or invalid
    """
    angle = constraint["amber_angle"]

    if (
        "atom1" not in angle
        or "atom2" not in angle
        or "atom3" not in angle
        or "equilibrium_angle" not in angle
        or "equilibrium_distance" not in angle
        or "force_constant" not in angle
    ):
        msg = "Amber angle constraint was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name (atom2 is center atom)
    c1, r1, a1 = tuple(angle["atom1"])
    c2, r2, a2 = tuple(angle["atom2"])  # center atom
    c3, r3, a3 = tuple(angle["atom3"])

    equilibrium_angle = float(angle["equilibrium_angle"])  # radians
    equilibrium_distance = float(angle["equilibrium_distance"])  # Angstroms (1-3 distance)
    force_constant = float(angle["force_constant"])  # kcal/mol/rad^2
    weight = float(angle.get("weight", force_constant))  # Use force_constant as default weight

    # Validate parameters
    if equilibrium_angle <= 0 or equilibrium_angle >= 3.14159:
        msg = f"Equilibrium angle must be between 0 and π, got {equilibrium_angle}"
        raise ValueError(msg)
    if equilibrium_distance <= 0:
        msg = f"Equilibrium distance must be positive, got {equilibrium_distance}"
        raise ValueError(msg)
    if force_constant < 0:
        msg = f"Force constant must be non-negative, got {force_constant}"
        raise ValueError(msg)

    # Convert to internal indices (1-indexed to 0-indexed)
    c1, r1, a1 = atom_idx_map[(c1, r1 - 1, a1)]
    c2, r2, a2 = atom_idx_map[(c2, r2 - 1, a2)]
    c3, r3, a3 = atom_idx_map[(c3, r3 - 1, a3)]

    return (
        c1, c2, c3, r1, r2, r3, a1, a2, a3,
        equilibrium_angle, equilibrium_distance, force_constant, weight
    )


def parse_amber_dihedral(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int, float, int, float, float]:
    """
    Parse amber_dihedral constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_dihedral" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (c1, c2, c3, c4, r1, r2, r3, r4, a1, a2, a3, a4,
                phase, periodicity, force_constant, weight)

    Raises:
        ValueError: If required fields are missing or invalid
    """
    dihedral = constraint["amber_dihedral"]

    if (
        "atom1" not in dihedral
        or "atom2" not in dihedral
        or "atom3" not in dihedral
        or "atom4" not in dihedral
        or "phase" not in dihedral
        or "periodicity" not in dihedral
        or "force_constant" not in dihedral
    ):
        msg = "Amber dihedral constraint was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name
    c1, r1, a1 = tuple(dihedral["atom1"])
    c2, r2, a2 = tuple(dihedral["atom2"])
    c3, r3, a3 = tuple(dihedral["atom3"])
    c4, r4, a4 = tuple(dihedral["atom4"])

    phase = float(dihedral["phase"])  # radians
    periodicity = int(dihedral["periodicity"])  # n-fold
    force_constant = float(dihedral["force_constant"])  # kcal/mol
    weight = float(dihedral.get("weight", force_constant))  # Use force_constant as default weight

    # Validate parameters (allow inclusive bounds for π)
    if phase < -3.141593 or phase > 3.141593:
        msg = f"Phase must be between -π and π, got {phase}"
        raise ValueError(msg)
    if periodicity <= 0:
        msg = f"Periodicity must be positive, got {periodicity}"
        raise ValueError(msg)
    if force_constant < 0:
        msg = f"Force constant must be non-negative, got {force_constant}"
        raise ValueError(msg)

    # Convert to internal indices (1-indexed to 0-indexed)
    c1, r1, a1 = atom_idx_map[(c1, r1 - 1, a1)]
    c2, r2, a2 = atom_idx_map[(c2, r2 - 1, a2)]
    c3, r3, a3 = atom_idx_map[(c3, r3 - 1, a3)]
    c4, r4, a4 = atom_idx_map[(c4, r4 - 1, a4)]

    return (
        c1, c2, c3, c4, r1, r2, r3, r4, a1, a2, a3, a4,
        phase, periodicity, force_constant, weight
    )


def parse_amber_atom_charge(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, float]:
    """
    Parse amber_atom_charge constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_atom_charge" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (chain_idx, res_idx, atom_idx, charge)

    Raises:
        ValueError: If required fields are missing
    """
    charge_info = constraint["amber_atom_charge"]

    if "atom" not in charge_info or "charge" not in charge_info:
        msg = "Amber atom charge was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name
    c, r, a = tuple(charge_info["atom"])
    charge = float(charge_info["charge"])

    # Convert to internal indices (1-indexed to 0-indexed)
    c, r, a = atom_idx_map[(c, r - 1, a)]

    return (c, r, a, charge)


def parse_amber_vdw_param(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, float, float]:
    """
    Parse amber_vdw_param constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_vdw_param" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (chain_idx, res_idx, atom_idx, r_vdw, epsilon)

    Raises:
        ValueError: If required fields are missing
    """
    entry = constraint["amber_vdw_param"]

    if "atom" not in entry or "r_vdw" not in entry or "epsilon" not in entry:
        msg = "Amber VDW param was not properly specified"
        raise ValueError(msg)

    c, r, a = tuple(entry["atom"])
    r_vdw = float(entry["r_vdw"])
    epsilon = float(entry["epsilon"])

    # Convert to internal indices (1-indexed to 0-indexed)
    c, r, a = atom_idx_map[(c, r - 1, a)]

    return (c, r, a, r_vdw, epsilon)


def parse_amber_gb_param(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, float, float]:
    """
    Parse amber_gb_param constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "amber_gb_param" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (chain_idx, res_idx, atom_idx, gb_radius, charge)

    Raises:
        ValueError: If required fields are missing
    """
    entry = constraint["amber_gb_param"]

    if "atom" not in entry or "gb_radius" not in entry:
        msg = "Amber GB param was not properly specified"
        raise ValueError(msg)

    c, r, a = tuple(entry["atom"])
    gb_radius = float(entry["gb_radius"])
    charge = float(entry.get("charge", 0.0))

    # Convert to internal indices (1-indexed to 0-indexed)
    c, r, a = atom_idx_map[(c, r - 1, a)]

    return (c, r, a, gb_radius, charge)


def parse_nmr_distance(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, int, int, int, float, float, float]:
    """
    Parse nmr_distance constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "nmr_distance" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (c1, c2, r1, r2, a1, a2, lower_bound, upper_bound, weight)

    Raises:
        ValueError: If required fields are missing or invalid
    """
    nmr = constraint["nmr_distance"]

    if "atom1" not in nmr or "atom2" not in nmr:
        msg = "NMR distance constraint was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name
    c1, r1, a1 = tuple(nmr["atom1"])
    c2, r2, a2 = tuple(nmr["atom2"])
    lower_bound = float(nmr.get("lower_bound", 0.0))
    upper_bound = float(nmr.get("upper_bound", float('inf')))
    weight = float(nmr.get("weight", 1.0))

    # Validate bounds
    if lower_bound < 0:
        msg = f"Lower bound must be non-negative, got {lower_bound}"
        raise ValueError(msg)
    if upper_bound <= lower_bound and upper_bound != float('inf'):
        msg = f"Upper bound ({upper_bound}) must be greater than lower bound ({lower_bound})"
        raise ValueError(msg)

    # Convert to internal indices (1-indexed to 0-indexed)
    c1, r1, a1 = atom_idx_map[(c1, r1 - 1, a1)]
    c2, r2, a2 = atom_idx_map[(c2, r2 - 1, a2)]

    return (c1, c2, r1, r2, a1, a2, lower_bound, upper_bound, weight)


def parse_min_distance(
    constraint: dict,
    atom_idx_map: dict,
    chain_to_idx: dict | None = None
) -> tuple[int, int, int, int, int, int, float]:
    """
    Parse min_distance constraint dict into typed tuple.

    Args:
        constraint: Constraint dict with "min_distance" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping (unused, for API compatibility)

    Returns:
        Tuple: (c1, c2, r1, r2, a1, a2, distance)

    Raises:
        ValueError: If required fields are missing
    """
    min_dist = constraint["min_distance"]

    if (
        "atom1" not in min_dist
        or "atom2" not in min_dist
        or "distance" not in min_dist
    ):
        msg = "Min distance constraint was not properly specified"
        raise ValueError(msg)

    # chain_name, residue_idx, atom_name
    c1, r1, a1 = tuple(min_dist["atom1"])
    c2, r2, a2 = tuple(min_dist["atom2"])
    distance = float(min_dist["distance"])

    # Convert to internal indices (1-indexed to 0-indexed)
    c1, r1, a1 = atom_idx_map[(c1, r1 - 1, a1)]
    c2, r2, a2 = atom_idx_map[(c2, r2 - 1, a2)]

    return (c1, c2, r1, r2, a1, a2, distance)


def parse_group_distance(
    constraint: dict,
    atom_idx_map: dict,
    chains: dict,
) -> dict:
    """
    Parse group_distance constraint dict into a dict with variable-length atom indices.

    Unlike other parsers that return fixed-size tuples, this returns a dict because
    each group can contain a variable number of atoms.

    Args:
        constraint: Constraint dict with "group_distance" key
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chains: Mapping of chain_name -> ParsedChain, needed for residue expansion

    Returns:
        Dict with keys:
            group1_atom_indices: list[int] - global atom indices for group 1
            group2_atom_indices: list[int] - global atom indices for group 2
            lower_bound: float
            upper_bound: float
            weight: float

    Raises:
        ValueError: If required fields are missing or invalid
    """
    gd = constraint["group_distance"]

    if "group1" not in gd or "group2" not in gd:
        msg = "group_distance constraint requires both 'group1' and 'group2'"
        raise ValueError(msg)

    lower_bound = float(gd.get("lower_bound", 0.0))
    upper_bound = float(gd.get("upper_bound", float('inf')))
    weight = float(gd.get("weight", 1.0))

    # Validate bounds
    if lower_bound < 0:
        msg = f"Lower bound must be non-negative, got {lower_bound}"
        raise ValueError(msg)
    if upper_bound <= lower_bound and upper_bound != float('inf'):
        msg = f"Upper bound ({upper_bound}) must be greater than lower bound ({lower_bound})"
        raise ValueError(msg)

    def _resolve_group_atoms(group: dict, group_name: str) -> list[int]:
        """Resolve a group specification to a list of global atom indices."""
        atom_indices = []

        if "atoms" in group:
            # Explicit atom list: [[chain, res_idx_1based, atom_name], ...]
            for atom_spec in group["atoms"]:
                chain_name, res_idx, atom_name = tuple(atom_spec)
                key = (chain_name, res_idx - 1, atom_name)
                if key not in atom_idx_map:
                    msg = (
                        f"{group_name}: atom ({chain_name}, {res_idx}, {atom_name}) "
                        f"not found in atom_idx_map"
                    )
                    raise ValueError(msg)
                _, _, global_atom_idx = atom_idx_map[key]
                atom_indices.append(global_atom_idx)

        elif "residues" in group:
            # Residue list: [[chain, res_idx_1based], ...]
            for res_spec in group["residues"]:
                chain_name, res_idx = tuple(res_spec)
                if chain_name not in chains:
                    msg = f"{group_name}: chain '{chain_name}' not found"
                    raise ValueError(msg)
                chain = chains[chain_name]
                res_idx_0based = res_idx - 1
                if res_idx_0based < 0 or res_idx_0based >= len(chain.residues):
                    msg = (
                        f"{group_name}: residue index {res_idx} out of range "
                        f"for chain '{chain_name}' (has {len(chain.residues)} residues)"
                    )
                    raise ValueError(msg)
                residue = chain.residues[res_idx_0based]
                for atom in residue.atoms:
                    key = (chain_name, residue.idx, atom.name)
                    if key in atom_idx_map:
                        _, _, global_atom_idx = atom_idx_map[key]
                        atom_indices.append(global_atom_idx)
        else:
            msg = (
                f"{group_name}: must specify either 'atoms' or 'residues'"
            )
            raise ValueError(msg)

        if len(atom_indices) == 0:
            msg = f"{group_name}: resolved to zero atoms"
            raise ValueError(msg)

        return atom_indices

    group1_indices = _resolve_group_atoms(gd["group1"], "group1")
    group2_indices = _resolve_group_atoms(gd["group2"], "group2")

    # Validate no overlap between groups (self-distance is always 0)
    overlap = set(group1_indices) & set(group2_indices)
    if overlap:
        msg = (
            f"group1 and group2 share {len(overlap)} atom(s) "
            f"(indices: {sorted(overlap)[:5]}{'...' if len(overlap) > 5 else ''}). "
            f"Overlapping groups produce a physically meaningless constraint."
        )
        raise ValueError(msg)

    return {
        "group1_atom_indices": group1_indices,
        "group2_atom_indices": group2_indices,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "weight": weight,
    }


def parse_custom_constraints(
    all_constraints: list[dict],
    atom_idx_map: dict,
    chain_to_idx: dict | None = None,
    chains: dict | None = None,
) -> dict[str, list[Any]]:
    """
    Parse all custom constraints into typed tuples.

    This function dispatches each constraint to the appropriate parser
    based on its type.

    Args:
        all_constraints: List of all constraint dicts
        atom_idx_map: Mapping of (chain_id, res_idx, atom_name) -> (chain_idx, res_idx, atom_idx)
        chain_to_idx: Optional chain ID to index mapping
        chains: Optional mapping of chain_name -> ParsedChain (needed for group_distance)

    Returns:
        Dict with parsed constraint lists:
            {
                "amber_bonds": List[tuple],
                "amber_angles": List[tuple],
                "amber_dihedrals": List[tuple],
                "amber_atom_charges": List[tuple],
                "amber_vdw_params": List[tuple],
                "nmr_distances": List[tuple],
                "min_distances": List[tuple],
                "group_distances": List[dict]
            }

    Note:
        Original Boltz constraints (bond, pocket, contact) remain in schema.py
        to minimize upstream merge conflicts.
    """
    amber_bonds: list[tuple] = []
    amber_angles: list[tuple] = []
    amber_dihedrals: list[tuple] = []
    amber_atom_charges: list[tuple] = []
    amber_vdw_params: list[tuple] = []
    amber_gb_params: list[tuple] = []
    nmr_distances: list[tuple] = []
    min_distances: list[tuple] = []
    group_distances: list[dict] = []

    for constraint in all_constraints:
        if "amber_bond" in constraint:
            parsed = parse_amber_bond(constraint, atom_idx_map, chain_to_idx)
            amber_bonds.append(parsed)

        elif "amber_angle" in constraint:
            parsed = parse_amber_angle(constraint, atom_idx_map, chain_to_idx)
            amber_angles.append(parsed)

        elif "amber_dihedral" in constraint:
            parsed = parse_amber_dihedral(constraint, atom_idx_map, chain_to_idx)
            amber_dihedrals.append(parsed)

        elif "amber_atom_charge" in constraint:
            parsed = parse_amber_atom_charge(constraint, atom_idx_map, chain_to_idx)
            amber_atom_charges.append(parsed)

        elif "amber_vdw_param" in constraint:
            parsed = parse_amber_vdw_param(constraint, atom_idx_map, chain_to_idx)
            amber_vdw_params.append(parsed)

        elif "amber_gb_param" in constraint:
            parsed = parse_amber_gb_param(constraint, atom_idx_map, chain_to_idx)
            amber_gb_params.append(parsed)

        elif "nmr_distance" in constraint:
            parsed = parse_nmr_distance(constraint, atom_idx_map, chain_to_idx)
            nmr_distances.append(parsed)

        elif "min_distance" in constraint:
            parsed = parse_min_distance(constraint, atom_idx_map, chain_to_idx)
            min_distances.append(parsed)

        elif "group_distance" in constraint:
            if chains is not None:
                parsed = parse_group_distance(constraint, atom_idx_map, chains)
                group_distances.append(parsed)
            else:
                print("[WARN] group_distance constraint requires chains parameter, skipping")

        # Note: Original Boltz constraints (bond, pocket, contact) are skipped here
        # They are still parsed in schema.py

    return {
        "amber_bonds": amber_bonds,
        "amber_angles": amber_angles,
        "amber_dihedrals": amber_dihedrals,
        "amber_atom_charges": amber_atom_charges,
        "amber_vdw_params": amber_vdw_params,
        "amber_gb_params": amber_gb_params,
        "nmr_distances": nmr_distances,
        "min_distances": min_distances,
        "group_distances": group_distances,
    }
