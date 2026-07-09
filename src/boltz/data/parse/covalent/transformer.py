"""Warhead transformation: modify ligand SMILES to reflect covalent bond formation.

Given a WarheadMatch from the detector, performs RDKit molecule editing to
simulate the covalent reaction:
  - Remove leaving group atoms (e.g. Cl in chloroacetamide)
  - Change bond orders (e.g. C=C → C-C in acrylamide Michael addition)
  - Break ring bonds (e.g. O-C in epoxide ring opening)
  - Remove departing fragments after bond break (e.g. disulfide exchange)

RDKit handles implicit hydrogen rebalancing automatically after
UpdatePropertyCache + SanitizeMol, so explicit H addition is not needed.

Atom tracking strategy:
  The attachment atom is marked with an RDKit atom map number (999) in the
  output SMILES. This allows downstream code (schema.py) to reliably identify
  the attachment atom after MolFromSmiles → AddHs → CanonicalRankAtoms,
  regardless of atom reordering. The map number must be cleared before
  CanonicalRankAtoms, and includeAtomMaps=False should be used for ranking.
"""

from dataclasses import dataclass

from rdkit import Chem

from boltz.data.parse.covalent.warhead_rules import BondOrder
from boltz.data.parse.covalent.detector import WarheadMatch

# Sentinel atom map number used to mark the attachment atom in SMILES output.
# Must not collide with user-provided atom maps (which are typically 1-based).
ATTACH_ATOM_MAP_NUM = 999

# Map BondOrder enum to RDKit BondType
_BOND_ORDER_TO_RDKIT = {
    BondOrder.SINGLE: Chem.BondType.SINGLE,
    BondOrder.DOUBLE: Chem.BondType.DOUBLE,
    BondOrder.TRIPLE: Chem.BondType.TRIPLE,
}


@dataclass(frozen=True)
class TransformResult:
    """Result of warhead transformation.

    Attributes
    ----------
    transformed_smiles : str
        The new SMILES after warhead reaction. Contains an atom map number
        (:999) on the attachment atom so downstream code can identify it
        after re-parsing. Example: "O=C(C[CH3:999])Nc1ccccc1"
    """

    transformed_smiles: str


def transform_warhead(
    smiles: str,
    match: WarheadMatch,
) -> TransformResult:
    """Apply warhead transformation to a ligand SMILES.

    Performs the chemical transformation defined by the warhead rule:
    1. Change bond orders (e.g. C=C → C-C in Michael addition)
    2. Break ring bonds (e.g. epoxide O-C)
    3. Remove leaving group atoms (e.g. Cl, F)
    4. Mark the attachment atom with atom map number 999

    Parameters
    ----------
    smiles : str
        Original ligand SMILES string.
    match : WarheadMatch
        Warhead detection result from detect_warhead().

    Returns
    -------
    TransformResult
        Transformed SMILES with attachment atom marked by :999 map number.

    Raises
    ------
    ValueError
        If the SMILES is invalid or transformation fails.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"Invalid SMILES: {smiles}"
        raise ValueError(msg)

    rule = match.rule
    match_atoms = match.match_atoms
    attach_mol_idx = match.attach_mol_idx

    rw = Chem.RWMol(mol)

    # Step 0: Kekulize to convert aromatic bonds to explicit single/double.
    # This prevents "non-ring atom marked aromatic" errors when break_bond
    # opens an aromatic ring (e.g. isothiazolinone). SanitizeMol at Step 4
    # will re-aromatize if appropriate.
    Chem.Kekulize(rw, clearAromaticFlags=True)

    # Step 1: Change bond orders
    for bc in rule.bond_changes:
        atom1 = match_atoms[bc.atom_idx_1]
        atom2 = match_atoms[bc.atom_idx_2]
        bond = rw.GetBondBetweenAtoms(atom1, atom2)
        if bond is None:
            msg = (
                f"No bond between atoms {atom1} and {atom2} in molecule "
                f"for warhead '{rule.name}'"
            )
            raise ValueError(msg)
        bond.SetBondType(_BOND_ORDER_TO_RDKIT[bc.new_order])

    # Step 2: Break bond (ring opening or disulfide S-S cleavage)
    if rule.break_bond is not None:
        a_smarts_idx = rule.break_bond[0]
        a_mol_idx = match_atoms[a_smarts_idx]
        b_mol_idx = (
            attach_mol_idx
            if rule.break_bond[1] is None
            else match_atoms[rule.break_bond[1]]
        )
        rw.RemoveBond(a_mol_idx, b_mol_idx)

    # Step 2.5: Fragment cleanup — if bond break created disconnected
    # fragments (e.g. disulfide exchange), keep only the fragment
    # containing the attachment atom and discard the departing side.
    fragment_removed: set[int] = set()
    if rule.break_bond is not None:
        frags = Chem.GetMolFrags(rw.GetMol(), asMols=False)
        if len(frags) > 1:
            # Find the fragment containing the attachment atom
            for frag in frags:
                if attach_mol_idx in frag:
                    keep_atoms = set(frag)
                    break
            # All atoms NOT in the kept fragment are removed
            for idx in range(rw.GetMol().GetNumAtoms()):
                if idx not in keep_atoms:
                    fragment_removed.add(idx)

    # Step 3: Remove leaving group atoms + fragment atoms
    leaving_mol_idxs = sorted(
        [match_atoms[i] for i in rule.leaving_idxs],
        reverse=True,
    )

    # Build old→new index mapping before removal
    removed_set = set(leaving_mol_idxs) | fragment_removed

    if attach_mol_idx in removed_set:
        msg = (
            f"Attachment atom (idx={attach_mol_idx}) was removed as part of "
            f"the leaving group for warhead '{rule.name}'. This should not "
            f"happen — check the WarheadRule definition."
        )
        raise ValueError(msg)

    old_to_new = {}
    new_idx = 0
    for old_idx in range(mol.GetNumAtoms()):
        if old_idx in removed_set:
            continue
        old_to_new[old_idx] = new_idx
        new_idx += 1

    # Remove atoms (descending order preserves higher indices)
    all_remove_idxs = sorted(removed_set, reverse=True)
    for idx in all_remove_idxs:
        rw.RemoveAtom(idx)

    # Step 4: Sanitize
    new_mol = rw.GetMol()
    new_mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(new_mol)

    # Step 5: Mark attachment atom with map number
    new_attach_idx = old_to_new[attach_mol_idx]
    rw2 = Chem.RWMol(new_mol)
    rw2.GetAtomWithIdx(new_attach_idx).SetAtomMapNum(ATTACH_ATOM_MAP_NUM)

    transformed_smiles = Chem.MolToSmiles(rw2.GetMol())

    return TransformResult(transformed_smiles=transformed_smiles)


def resolve_attach_atom_name(mol_with_h: Chem.Mol) -> tuple[str, int]:
    """Find attachment atom in a parsed molecule and return its Boltz atom name.

    This function is intended to be called by schema.py after:
      mol = MolFromSmiles(transformed_smiles)  # SMILES contains :999 map
      mol = AddHs(mol)
      attach_name, attach_idx = resolve_attach_atom_name(mol)
      # Then clear map and continue with normal processing

    The function:
    1. Finds the atom with map number ATTACH_ATOM_MAP_NUM (999)
    2. Clears the map number
    3. Computes CanonicalRankAtoms with includeAtomMaps=False
    4. Returns the Boltz-convention atom name (Symbol + rank+1)

    Parameters
    ----------
    mol_with_h : Chem.Mol
        RDKit molecule (after AddHs) parsed from transformed SMILES
        containing the :999 atom map marker.

    Returns
    -------
    tuple[str, int]
        (atom_name, heavy_atom_idx) — the Boltz atom name of the attachment
        atom and its index in the mol_with_h molecule.

    Raises
    ------
    ValueError
        If no atom or multiple atoms have map number 999.
    """
    from rdkit.Chem import AllChem

    # Find the marked atom
    attach_idxs = [
        a.GetIdx()
        for a in mol_with_h.GetAtoms()
        if a.GetAtomMapNum() == ATTACH_ATOM_MAP_NUM
    ]

    if len(attach_idxs) == 0:
        msg = (
            "No attachment atom found (expected atom map number "
            f"{ATTACH_ATOM_MAP_NUM}). Is this a warhead-transformed SMILES?"
        )
        raise ValueError(msg)
    if len(attach_idxs) > 1:
        msg = (
            f"Multiple atoms with map number {ATTACH_ATOM_MAP_NUM} found "
            f"(indices: {attach_idxs}). This should not happen."
        )
        raise ValueError(msg)

    attach_idx = attach_idxs[0]

    # Clear map number on the ORIGINAL mol (not a copy) so downstream
    # code is not affected by the sentinel map number
    mol_with_h.GetAtomWithIdx(attach_idx).SetAtomMapNum(0)

    # Use per-element sequential numbering (must match schema.py naming)
    # This replaces canonical_rank+1 naming which can produce different names
    # when schema.py uses per-element sequential (fix for atom name overflow).
    canonical_order = AllChem.CanonicalRankAtoms(mol_with_h, includeAtomMaps=False)
    sorted_indices = sorted(
        range(mol_with_h.GetNumAtoms()), key=lambda i: canonical_order[i]
    )
    element_counter: dict[str, int] = {}
    idx_to_name: dict[int, str] = {}
    for idx in sorted_indices:
        atom = mol_with_h.GetAtomWithIdx(idx)
        symbol = atom.GetSymbol().upper()
        element_counter[symbol] = element_counter.get(symbol, 0) + 1
        idx_to_name[idx] = symbol + str(element_counter[symbol])

    attach_name = idx_to_name[attach_idx]

    return attach_name, attach_idx
