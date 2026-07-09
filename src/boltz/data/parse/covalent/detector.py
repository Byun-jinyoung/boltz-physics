"""Warhead detection in ligand SMILES via RDKit SMARTS matching.

Given a ligand SMILES and an optional warhead hint (class name or "auto"),
identifies the reactive warhead group and returns a WarheadMatch containing
the matched rule, atom indices in the molecule, and the attachment atom index.

For 3-membered ring warheads (epoxide, aziridine) with attach_idx=None,
the less substituted ring carbon is selected as the attachment point at
runtime.
"""

from dataclasses import dataclass

from rdkit import Chem

from boltz.data.parse.covalent.warhead_rules import (
    WARHEAD_CATALOG,
    WarheadRule,
)


@dataclass(frozen=True)
class WarheadMatch:
    """Result of warhead detection in a ligand molecule.

    Attributes
    ----------
    rule : WarheadRule
        The matched warhead rule from the catalog.
    match_atoms : tuple[int, ...]
        Molecule atom indices corresponding to each SMARTS atom (0-based).
        match_atoms[i] is the molecule atom index for SMARTS atom i.
    attach_mol_idx : int
        Molecule atom index of the attachment point (the atom that will
        form the covalent bond with the protein nucleophile).
    """

    rule: WarheadRule
    match_atoms: tuple[int, ...]
    attach_mol_idx: int


def _resolve_3ring_attach(
    mol: Chem.Mol,
    match_atoms: tuple[int, ...],
    rule_name: str,
) -> int:
    """Select the less substituted carbon in a 3-membered ring warhead.

    Used for epoxide ([OX2r3]-[CX4r3]-[CX4r3]) and aziridine
    ([NX3r3]-[CX4r3]-[CX4r3]).  Both have SMARTS layout:
      match_atoms: (heteroatom_idx, C1_idx, C2_idx)

    Parameters
    ----------
    mol : Chem.Mol
        The ligand RDKit molecule.
    match_atoms : tuple[int, ...]
        Matched atom indices from GetSubstructMatches.
    rule_name : str
        Warhead rule name (for error messages).

    Returns
    -------
    int
        Molecule atom index of the less substituted carbon.

    Raises
    ------
    ValueError
        If both carbons have equal substitution (ambiguous).
    """
    c1_idx, c2_idx = match_atoms[1], match_atoms[2]
    c1_atom = mol.GetAtomWithIdx(c1_idx)
    c2_atom = mol.GetAtomWithIdx(c2_idx)

    # GetDegree() = heavy atom neighbors only (excludes implicit H)
    # Higher degree = more substituted
    c1_degree = c1_atom.GetDegree()
    c2_degree = c2_atom.GetDegree()

    if c1_degree < c2_degree:
        return c1_idx
    elif c2_degree < c1_degree:
        return c2_idx
    else:
        msg = (
            f"{rule_name.capitalize()} ring carbons (mol atoms {c1_idx}, "
            f"{c2_idx}) have equal substitution (degree={c1_degree}). "
            f"Cannot determine attachment point automatically. Please "
            f"specify atom2 explicitly in the YAML bond constraint."
        )
        raise ValueError(msg)


def detect_warhead(
    smiles: str,
    warhead_hint: str = "auto",
) -> WarheadMatch:
    """Detect a covalent warhead in a ligand SMILES.

    Parameters
    ----------
    smiles : str
        Ligand SMILES string.
    warhead_hint : str
        Either "auto" (try all patterns) or a specific warhead class name
        from WARHEAD_CATALOG (e.g. "acrylamide", "nitrile").

    Returns
    -------
    WarheadMatch
        The detected warhead with matched atom indices and attachment point.

    Raises
    ------
    ValueError
        If the SMILES is invalid, no warhead is found, multiple warheads
        are found in auto mode, or the specified warhead class is unknown.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES: {smiles}"
        raise ValueError(msg)

    warhead_hint = warhead_hint.strip().lower()

    if warhead_hint == "auto":
        return _detect_auto(mol, smiles)
    else:
        return _detect_specific(mol, smiles, warhead_hint)


def _deduplicate_matches(
    matches: tuple[tuple[int, ...], ...],
) -> list[tuple[int, ...]]:
    """Remove symmetric duplicate matches (same atom set, different order).

    For symmetric SMARTS like [#6]-[S]-[S]-[#6], RDKit returns both
    directions: (c1, s1, s2, c2) and (c2, s2, s1, c1). These are the
    same match and should be deduplicated.
    """
    seen: set[frozenset[int]] = set()
    unique: list[tuple[int, ...]] = []
    for m in matches:
        key = frozenset(m)
        if key not in seen:
            seen.add(key)
            unique.append(m)
    return unique


def _detect_auto(mol: Chem.Mol, smiles: str) -> WarheadMatch:
    """Try all warhead patterns and return the unique match.

    Rules with auto_detect=False are skipped (e.g. aryl_halide).
    Raises ValueError if 0 or 2+ different warhead classes match.
    """
    found: list[WarheadMatch] = []

    for rule in WARHEAD_CATALOG.values():
        if not rule.auto_detect:
            continue

        pat = Chem.MolFromSmarts(rule.smarts)
        matches = _deduplicate_matches(mol.GetSubstructMatches(pat))

        if not matches:
            continue

        if len(matches) > 1:
            msg = (
                f"Warhead '{rule.name}' has {len(matches)} matches in "
                f"ligand SMILES '{smiles}'. Please specify atom2 explicitly "
                f"in the YAML bond constraint to resolve ambiguity."
            )
            raise ValueError(msg)

        match_atoms = matches[0]
        attach_mol_idx = _resolve_attach_idx(mol, rule, match_atoms)
        found.append(WarheadMatch(rule, match_atoms, attach_mol_idx))

    if len(found) == 0:
        msg = (
            f"No warhead detected in ligand SMILES '{smiles}'. "
            f"Supported warhead classes: {list(WARHEAD_CATALOG.keys())}. "
            f"If this ligand has no warhead, remove the 'warhead' field "
            f"from the bond constraint."
        )
        raise ValueError(msg)

    if len(found) > 1:
        names = [m.rule.name for m in found]
        msg = (
            f"Multiple warhead classes detected in ligand SMILES '{smiles}': "
            f"{names}. Please specify the warhead class explicitly "
            f"(e.g. warhead: {names[0]}) or specify atom2 in the YAML."
        )
        raise ValueError(msg)

    return found[0]


def _detect_specific(
    mol: Chem.Mol,
    smiles: str,
    warhead_name: str,
) -> WarheadMatch:
    """Match a specific warhead class by name."""
    if warhead_name not in WARHEAD_CATALOG:
        msg = (
            f"Unknown warhead class '{warhead_name}'. "
            f"Supported: {list(WARHEAD_CATALOG.keys())}"
        )
        raise ValueError(msg)

    rule = WARHEAD_CATALOG[warhead_name]
    pat = Chem.MolFromSmarts(rule.smarts)
    matches = _deduplicate_matches(mol.GetSubstructMatches(pat))

    if not matches:
        msg = (
            f"Warhead class '{warhead_name}' (SMARTS: {rule.smarts}) "
            f"not found in ligand SMILES '{smiles}'."
        )
        raise ValueError(msg)

    if len(matches) > 1:
        msg = (
            f"Warhead '{warhead_name}' has {len(matches)} matches in "
            f"ligand SMILES '{smiles}'. Please specify atom2 explicitly "
            f"in the YAML bond constraint to resolve ambiguity."
        )
        raise ValueError(msg)

    match_atoms = matches[0]
    attach_mol_idx = _resolve_attach_idx(mol, rule, match_atoms)
    return WarheadMatch(rule, match_atoms, attach_mol_idx)


def _resolve_attach_idx(
    mol: Chem.Mol,
    rule: WarheadRule,
    match_atoms: tuple[int, ...],
) -> int:
    """Map the rule's attach_idx to a molecule atom index.

    For most warheads, this is a direct lookup via match_atoms.
    For epoxide (attach_idx=None), runtime selection is performed.
    """
    if rule.attach_idx is not None:
        return match_atoms[rule.attach_idx]
    else:
        # 3-membered ring (epoxide/aziridine): runtime selection
        return _resolve_3ring_attach(mol, match_atoms, rule.name)
