"""Covalent warhead rule catalog for protein-ligand bond formation.

Defines WarheadRule dataclass and a catalog of 31 warhead classes
used to detect reactive groups in ligand SMILES and define the chemical
transformation (leaving group removal, bond order changes, H addition)
that occurs upon covalent bond formation with a protein nucleophile.

Warhead classes are organized by reaction mechanism:
  - Michael Addition (4): acrylamide, propiolamide, vinyl_ester, vinyl_nitro
  - Nucleophilic Addition (4): nitrile, aldehyde, alpha_ketoamide,
    boronic_acid
  - Nucleophilic Substitution (7): chloro/bromo/iodo/fluoroacetamide,
    sulfonyl_fluoride, phosphonyl_halide, aryl_halide
  - Ring Opening (9): epoxide, aziridine, beta/gamma-lactone/lactam,
    beta/gamma-sultone/sultam
  - Disulfide / Thiol (4): free_thiol, disulfide, isothiazolinone
  - Imine Condensation (2): imine_aldehyde, imine_ketone
  - Others (1): iminium

SMARTS atom indices are 0-based and refer to the atom order in each pattern.
All patterns validated with RDKit Chem.MolFromSmarts() + GetSubstructMatches().

References:
  - CarsiDock-Cov (https://github.com/sc8668/CarsiDock-Cov): 11 reaction
    categories with ~48 SMARTS patterns for covalent docking.
"""

from dataclasses import dataclass, field
from enum import IntEnum


class BondOrder(IntEnum):
    """RDKit bond order mapping for bond_changes tuples."""

    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3


@dataclass(frozen=True)
class BondChange:
    """A bond order change that occurs during the covalent reaction.

    Attributes
    ----------
    atom_idx_1 : int
        First atom index in the SMARTS pattern (0-based).
    atom_idx_2 : int
        Second atom index in the SMARTS pattern (0-based).
    old_order : BondOrder
        Bond order before the reaction.
    new_order : BondOrder
        Bond order after the reaction.
    """

    atom_idx_1: int
    atom_idx_2: int
    old_order: BondOrder
    new_order: BondOrder


@dataclass(frozen=True)
class WarheadRule:
    """Definition of a covalent warhead class.

    Attributes
    ----------
    name : str
        Human-readable warhead class name (e.g. "acrylamide").
    smarts : str
        SMARTS pattern for RDKit substructure matching.
        Must be valid for Chem.MolFromSmarts().
    attach_idx : int | None
        0-based atom index in SMARTS that forms the new bond with the
        protein nucleophile. None for warheads requiring runtime selection
        (e.g. epoxide: less substituted carbon).
    leaving_idxs : tuple[int, ...]
        0-based atom indices in SMARTS of atoms removed during the reaction
        (e.g. Cl in chloroacetamide). Empty tuple if no leaving group.
    bond_changes : tuple[BondChange, ...]
        Bond order changes that occur during the reaction.
    add_h_idxs : tuple[int, ...]
        0-based atom indices in SMARTS where explicit H must be added
        after the reaction (e.g. alpha carbon in Michael addition).
    break_bond : tuple[int, int] | None
        If set, the bond between these two SMARTS atom indices is broken
        during the reaction (e.g. epoxide ring opening: O-C bond).
        None for most warheads where no internal bond is broken.
    auto_detect : bool
        If False, this rule is skipped during auto-detection (warhead_hint
        = "auto"). Used for broad patterns (e.g. aryl_halide, free_thiol)
        that may produce false positives. Default True.
    """

    name: str
    smarts: str
    attach_idx: int | None
    leaving_idxs: tuple[int, ...] = field(default_factory=tuple)
    bond_changes: tuple[BondChange, ...] = field(default_factory=tuple)
    add_h_idxs: tuple[int, ...] = field(default_factory=tuple)
    break_bond: tuple[int, int] | None = None
    auto_detect: bool = True


# ──────────────────────────────────────────────────────────────────────
# Warhead catalog (18 classes)
#
# For each entry, the SMARTS atom order determines all indices:
#   - attach_idx: the atom that bonds to the protein nucleophile
#   - leaving_idxs: atoms removed from the ligand
#   - bond_changes: bond order modifications
#   - add_h_idxs: atoms that gain an explicit H (documentation only;
#     RDKit handles H rebalancing via UpdatePropertyCache + SanitizeMol)
#   - break_bond: internal bond to break (ring-opening warheads)
# ──────────────────────────────────────────────────────────────────────

# ── Michael Addition ─────────────────────────────────────────────────

ACRYLAMIDE = WarheadRule(
    # [NX3]-[CX3](=[OX1])-[CH1]=[CH2]
    #   0:N   1:C(=O)    2:O   3:Cα   4:Cβ
    # Michael addition: nucleophile attacks Cβ (idx=4), Cα=Cβ double→single
    name="acrylamide",
    smarts="[NX3]-[CX3](=[OX1])-[CH1]=[CH2]",
    attach_idx=4,
    bond_changes=(BondChange(3, 4, BondOrder.DOUBLE, BondOrder.SINGLE),),
    add_h_idxs=(3,),
)

PROPIOLAMIDE = WarheadRule(
    # [NX3]-[CX3](=[OX1])-[CX2]#[CH1]
    #   0:N   1:C(=O)    2:O   3:Cα(sp)  4:Cβ(terminal)
    # Michael addition: nucleophile attacks Cβ (idx=4), Cα≡Cβ triple→double
    name="propiolamide",
    smarts="[NX3]-[CX3](=[OX1])-[CX2]#[CH1]",
    attach_idx=4,
    bond_changes=(BondChange(3, 4, BondOrder.TRIPLE, BondOrder.DOUBLE),),
    add_h_idxs=(3,),
)

VINYL_ESTER = WarheadRule(
    # [CH1]=[CH1]-[CX3](=[OX1])-[OX2]
    #  0:Cβ   1:Cα    2:C(=O)    3:O     4:O(ester)
    # Michael addition: nucleophile attacks Cβ (idx=0), Cα=Cβ double→single
    # Example: N3 inhibitor (PDB 6LU7) — /C=C\C(=O)OCc1ccccc1
    name="vinyl_ester",
    smarts="[CH1]=[CH1]-[CX3](=[OX1])-[OX2]",
    attach_idx=0,
    bond_changes=(BondChange(0, 1, BondOrder.DOUBLE, BondOrder.SINGLE),),
    add_h_idxs=(1,),
)

# ── Nucleophilic Addition ────────────────────────────────────────────

NITRILE = WarheadRule(
    # [#6]-[CX2]#[NX1]
    #  0:R    1:C≡N(C)   2:N
    # Nucleophilic addition: attacks nitrile C (idx=1), C≡N triple→double
    # N gains H to become =NH
    name="nitrile",
    smarts="[#6]-[CX2]#[NX1]",
    attach_idx=1,
    bond_changes=(BondChange(1, 2, BondOrder.TRIPLE, BondOrder.DOUBLE),),
    add_h_idxs=(2,),
)

ALDEHYDE = WarheadRule(
    # [#6]-[CX3H1](=[OX1])
    #  0:R    1:CHO(C)     2:O
    # Nucleophilic addition: attacks carbonyl C (idx=1), C=O double→single
    # O gains H to become OH
    name="aldehyde",
    smarts="[#6]-[CX3H1](=[OX1])",
    attach_idx=1,
    bond_changes=(BondChange(1, 2, BondOrder.DOUBLE, BondOrder.SINGLE),),
    add_h_idxs=(2,),
)

ALPHA_KETOAMIDE = WarheadRule(
    # [#6]-[CX3](=[OX1])-[CX3](=[OX1])-[NX3]
    #  0:R   1:C(=O)α    2:Oα   3:C(=O)amide  4:Oamide  5:N
    # Nucleophilic addition: attacks alpha-keto C (idx=1), Cα=Oα double→single
    # Oα gains H to become OH
    name="alpha_ketoamide",
    smarts="[#6]-[CX3](=[OX1])-[CX3](=[OX1])-[NX3]",
    attach_idx=1,
    bond_changes=(BondChange(1, 2, BondOrder.DOUBLE, BondOrder.SINGLE),),
    add_h_idxs=(2,),
)

# ── Nucleophilic Substitution ────────────────────────────────────────

CHLOROACETAMIDE = WarheadRule(
    # [Cl]-[CH2]-[CX3](=[OX1])-[NX3]
    #  0:Cl  1:CH2   2:C(=O)    3:O    4:N
    # SN2: nucleophile displaces Cl (idx=0), attacks CH2 (idx=1)
    name="chloroacetamide",
    smarts="[Cl]-[CH2]-[CX3](=[OX1])-[NX3]",
    attach_idx=1,
    leaving_idxs=(0,),
)

BROMOACETAMIDE = WarheadRule(
    # [Br]-[CH2]-[CX3](=[OX1])-[NX3]
    #  0:Br  1:CH2   2:C(=O)    3:O    4:N
    # SN2: nucleophile displaces Br (idx=0), attacks CH2 (idx=1)
    # Ref: CarsiDock-Cov category 4 (Nucleophilic Substitution)
    name="bromoacetamide",
    smarts="[Br]-[CH2]-[CX3](=[OX1])-[NX3]",
    attach_idx=1,
    leaving_idxs=(0,),
)

IODOACETAMIDE = WarheadRule(
    # [I]-[CH2]-[CX3](=[OX1])-[NX3]
    #  0:I   1:CH2   2:C(=O)    3:O    4:N
    # SN2: nucleophile displaces I (idx=0), attacks CH2 (idx=1)
    # Ref: CarsiDock-Cov category 4 (Nucleophilic Substitution)
    name="iodoacetamide",
    smarts="[I]-[CH2]-[CX3](=[OX1])-[NX3]",
    attach_idx=1,
    leaving_idxs=(0,),
)

FLUOROACETAMIDE = WarheadRule(
    # [F]-[CH2]-[CX3](=[OX1])-[NX3]
    #  0:F   1:CH2   2:C(=O)    3:O    4:N
    # SN2: nucleophile displaces F (idx=0), attacks CH2 (idx=1)
    # Ref: CarsiDock-Cov category 4 (Nucleophilic Substitution)
    name="fluoroacetamide",
    smarts="[F]-[CH2]-[CX3](=[OX1])-[NX3]",
    attach_idx=1,
    leaving_idxs=(0,),
)

SULFONYL_FLUORIDE = WarheadRule(
    # [#6]-[SX4](=[OX1])(=[OX1])-[F]
    #  0:R    1:S          2:O      3:O     4:F
    # SN2: nucleophile displaces F (idx=4), attacks S (idx=1)
    name="sulfonyl_fluoride",
    smarts="[#6]-[SX4](=[OX1])(=[OX1])-[F]",
    attach_idx=1,
    leaving_idxs=(4,),
)

ARYL_HALIDE = WarheadRule(
    # [F,Cl,Br,I]-[c]
    #  0:X(halide)  1:c(aromatic C)
    # SNAr: nucleophile displaces halide (idx=0) on aromatic C (idx=1)
    # Note: very broad pattern — should be specified explicitly in YAML
    # (warhead: aryl_halide), not relied upon for auto-detection.
    # Ref: CarsiDock-Cov category 4 (Nucleophilic Substitution)
    name="aryl_halide",
    smarts="[F,Cl,Br,I]-[c]",
    attach_idx=1,
    leaving_idxs=(0,),
    auto_detect=False,
)

# ── Ring Opening ─────────────────────────────────────────────────────

EPOXIDE = WarheadRule(
    # [OX2r3]-[CX4r3]-[CX4r3]
    #   0:O     1:C       2:C
    # Ring opening: nucleophile attacks less substituted C (runtime choice)
    # O-C(attacked) bond broken, O gains H to become OH
    # attach_idx=None → resolved at runtime by WarheadDetector
    name="epoxide",
    smarts="[OX2r3]-[CX4r3]-[CX4r3]",
    attach_idx=None,
    add_h_idxs=(0,),
    break_bond=(0, None),  # (O_idx, attacked_C_idx) — C_idx resolved at runtime
)

AZIRIDINE = WarheadRule(
    # [NX3r3]-[CX4r3]-[CX4r3]
    #   0:N     1:C       2:C
    # Ring opening: nucleophile attacks less substituted C (runtime choice)
    # N-C(attacked) bond broken, N gains H
    # attach_idx=None → resolved at runtime by WarheadDetector
    # Ref: CarsiDock-Cov category 6 (Epoxide/Aziridine Opening)
    name="aziridine",
    smarts="[NX3r3]-[CX4r3]-[CX4r3]",
    attach_idx=None,
    add_h_idxs=(0,),
    break_bond=(0, None),  # (N_idx, attacked_C_idx) — C_idx resolved at runtime
)

BETA_LACTONE = WarheadRule(
    # [OX1]=[CX3]1[#6][#6][OX2]1
    #  0:O(exo)  1:C(=O,ring)  2:C(ring)  3:C(ring)  4:O(ring)
    # Ring opening: nucleophile attacks carbonyl C (idx=1)
    # C(=O)-O(ring) endocyclic bond broken, ring O gains H → OH
    # 4-membered ring (oxetanone / beta-propiolactone)
    # Ref: CarsiDock-Cov category 8 (Beta Lactone/Lactam)
    name="beta_lactone",
    smarts="[OX1]=[CX3]1[#6][#6][OX2]1",
    attach_idx=1,
    add_h_idxs=(4,),
    break_bond=(4, None),  # (ring_O_idx, carbonyl_C_idx via attach)
)

BETA_LACTAM = WarheadRule(
    # [OX1]=[CX3]1[#6][#6][NX3]1
    #  0:O(exo)  1:C(=O,ring)  2:C(ring)  3:C(ring)  4:N(ring)
    # Ring opening: nucleophile attacks carbonyl C (idx=1)
    # C(=O)-N(ring) endocyclic bond broken, ring N gains H → NH
    # 4-membered ring (beta-lactam, e.g. penicillin core)
    # Ref: CarsiDock-Cov category 8 (Beta Lactone/Lactam)
    name="beta_lactam",
    smarts="[OX1]=[CX3]1[#6][#6][NX3]1",
    attach_idx=1,
    add_h_idxs=(4,),
    break_bond=(4, None),  # (ring_N_idx, carbonyl_C_idx via attach)
)

GAMMA_LACTONE = WarheadRule(
    # [OX1]=[CX3]1[#6][#6][#6][OX2]1
    #  0:O(exo)  1:C(=O,ring)  2:C  3:C  4:C  5:O(ring)
    # Ring opening: nucleophile attacks carbonyl C (idx=1)
    # C(=O)-O(ring) endocyclic bond broken, ring O gains H → OH
    # 5-membered ring (gamma-butyrolactone)
    # Ref: CarsiDock-Cov category 9 (Gamma Lactone/Lactam)
    name="gamma_lactone",
    smarts="[OX1]=[CX3]1[#6][#6][#6][OX2]1",
    attach_idx=1,
    add_h_idxs=(5,),
    break_bond=(5, None),  # (ring_O_idx, carbonyl_C_idx via attach)
)

GAMMA_LACTAM = WarheadRule(
    # [OX1]=[CX3]1[#6][#6][#6][NX3]1
    #  0:O(exo)  1:C(=O,ring)  2:C  3:C  4:C  5:N(ring)
    # Ring opening: nucleophile attacks carbonyl C (idx=1)
    # C(=O)-N(ring) endocyclic bond broken, ring N gains H → NH
    # 5-membered ring (gamma-butyrolactam / pyrrolidinone)
    # Ref: CarsiDock-Cov category 9 (Gamma Lactone/Lactam)
    name="gamma_lactam",
    smarts="[OX1]=[CX3]1[#6][#6][#6][NX3]1",
    attach_idx=1,
    add_h_idxs=(5,),
    break_bond=(5, None),  # (ring_N_idx, carbonyl_C_idx via attach)
)

# ── Michael Addition (extended) ────────────────────────────────────────

VINYL_NITRO = WarheadRule(
    # [CX3]=[CX3]-[NX3+](=[OX1])[O-]
    #  0:Cβ   1:Cα    2:N(+)    3:O(=)    4:O(-)
    # Michael addition: nucleophile attacks Cβ (idx=0), Cα=Cβ double→single
    # Nitro group acts as EWG activating the vinyl towards nucleophilic attack
    # Ref: CarsiDock-Cov category 1 (Michael Addition, nitrovinyl)
    name="vinyl_nitro",
    smarts="[CX3]=[CX3]-[NX3+](=[OX1])[O-]",
    attach_idx=0,
    bond_changes=(BondChange(0, 1, BondOrder.DOUBLE, BondOrder.SINGLE),),
    add_h_idxs=(1,),
)

# ── Nucleophilic Substitution (extended) ──────────────────────────────

PHOSPHONYL_HALIDE = WarheadRule(
    # [F,Cl,Br,I][PX4](=[OX1])
    #  0:X(halide)  1:P     2:O(=)
    # SN2: nucleophile displaces halide (idx=0), attacks P (idx=1)
    # Analogous to sulfonyl_fluoride but with P center
    # OX2 removed from pattern: PX4 ensures 4 connections, =[OX1] confirms
    # phosphonyl. Including OX2 caused 2-match ambiguity on symmetric
    # phosphonates (e.g. CCOP(=O)(F)OCC has two equivalent OEt groups).
    # Example: DFP (diisopropyl fluorophosphate), PDB 1CFJ (AChE + phosphonate)
    # Ref: CarsiDock-Cov category 4 (Nucleophilic Substitution)
    name="phosphonyl_halide",
    smarts="[F,Cl,Br,I][PX4](=[OX1])",
    attach_idx=1,
    leaving_idxs=(0,),
)

# ── Ring Opening (sultone/sultam) ─────────────────────────────────────

BETA_SULTONE = WarheadRule(
    # [OX1]=[SX4]1(=[OX1])[#6][#6][OX2]1
    #  0:O(exo=)  1:S(ring)  2:O(exo=)  3:C(ring)  4:C(ring)  5:O(ring)
    # Ring opening: nucleophile attacks sulfonyl S (idx=1)
    # S-O(ring) endocyclic bond broken, ring O gains H → OH
    # 4-membered ring (1,2-oxathietane 2,2-dioxide)
    # Ref: CarsiDock-Cov category 8 (Beta Sultone)
    name="beta_sultone",
    smarts="[OX1]=[SX4]1(=[OX1])[#6][#6][OX2]1",
    attach_idx=1,
    add_h_idxs=(5,),
    break_bond=(5, None),
)

BETA_SULTAM = WarheadRule(
    # [OX1]=[SX4]1(=[OX1])[#6][#6][NX3]1
    #  0:O(exo=)  1:S(ring)  2:O(exo=)  3:C(ring)  4:C(ring)  5:N(ring)
    # Ring opening: nucleophile attacks sulfonyl S (idx=1)
    # S-N(ring) endocyclic bond broken, ring N gains H → NH
    # 4-membered ring (beta-sultam)
    # Ref: CarsiDock-Cov category 8 (Beta Sultam)
    name="beta_sultam",
    smarts="[OX1]=[SX4]1(=[OX1])[#6][#6][NX3]1",
    attach_idx=1,
    add_h_idxs=(5,),
    break_bond=(5, None),
)

GAMMA_SULTONE = WarheadRule(
    # [OX1]=[SX4]1(=[OX1])[#6][#6][#6][OX2]1
    #  0:O(exo=)  1:S(ring)  2:O(exo=)  3:C  4:C  5:C  6:O(ring)
    # Ring opening: nucleophile attacks sulfonyl S (idx=1)
    # S-O(ring) endocyclic bond broken, ring O gains H → OH
    # 5-membered ring (1,3-propanesultone)
    # Ref: CarsiDock-Cov category 9 (Gamma Sultone)
    name="gamma_sultone",
    smarts="[OX1]=[SX4]1(=[OX1])[#6][#6][#6][OX2]1",
    attach_idx=1,
    add_h_idxs=(6,),
    break_bond=(6, None),
)

GAMMA_SULTAM = WarheadRule(
    # [OX1]=[SX4]1(=[OX1])[#6][#6][#6][NX3]1
    #  0:O(exo=)  1:S(ring)  2:O(exo=)  3:C  4:C  5:C  6:N(ring)
    # Ring opening: nucleophile attacks sulfonyl S (idx=1)
    # S-N(ring) endocyclic bond broken, ring N gains H → NH
    # 5-membered ring (gamma-sultam)
    # Ref: CarsiDock-Cov category 9 (Gamma Sultam)
    name="gamma_sultam",
    smarts="[OX1]=[SX4]1(=[OX1])[#6][#6][#6][NX3]1",
    attach_idx=1,
    add_h_idxs=(6,),
    break_bond=(6, None),
)

# ── Nucleophilic Addition (Boron) ─────────────────────────────────────

BORONIC_ACID = WarheadRule(
    # [BX3]([OX2])[OX2]
    #  0:B(sp2)  1:O(hydroxyl)  2:O(hydroxyl)
    # Nucleophilic addition: Ser/Thr-OH attacks B (idx=0)
    # B goes sp2→sp3 (tetrahedral boronate), reversible covalent bond
    # No leaving group, no bond order change in ligand
    # Example: bortezomib, QPX7728 (PDB 6V1J)
    # Ref: CarsiDock-Cov category 5 (Boronic Acid)
    name="boronic_acid",
    smarts="[BX3]([OX2])[OX2]",
    attach_idx=0,
)

# ── Disulfide / Thiol ────────────────────────────────────────────────

FREE_THIOL = WarheadRule(
    # [#6]-[SX2H1]
    #  0:C(any)  1:S(thiol, -SH)
    # Oxidative disulfide formation: Cys-SH + R-SH → R-S-S-Cys
    # No leaving group (H is implicit), no bond order change
    # Note: broad pattern — should be specified explicitly in YAML.
    # Ref: CarsiDock-Cov category 10 (Disulfide)
    name="free_thiol",
    smarts="[#6]-[SX2H1]",
    attach_idx=1,
    auto_detect=False,
)

DISULFIDE = WarheadRule(
    # [#6]-[SX2]-[SX2]-[#6]
    #  0:C(R)  1:S(keeps)  2:S(leaves)  3:C(R')
    # Thiol-disulfide exchange: Cys-SH attacks S(1), S-S bond (1-2) breaks
    # The R'-S fragment departs; R-S stays bonded to Cys
    # Fragment cleanup in transformer handles departing side removal
    # Ref: CarsiDock-Cov category 10 (Disulfide)
    name="disulfide",
    smarts="[#6]-[SX2]-[SX2]-[#6]",
    attach_idx=1,
    break_bond=(1, 2),  # S-S bond broken; departing fragment removed
)

ISOTHIAZOLINONE = WarheadRule(
    # [#16]1[#7][#6](=[#8])[#6][#6]1
    #  0:S(ring)  1:N(ring)  2:C(=O,ring)  3:O(exo)  4:C(ring)  5:C(ring)
    # Ring opening: Cys-SH attacks ring S (idx=0), S-N bond (0-1) breaks
    # N gains H after ring opening; new S-S bond to Cys formed
    # 5-membered ring (1,2-thiazol-3-one)
    # Note: uses element-number SMARTS (#16=S, #7=N, etc.) because RDKit
    # aromatizes this ring; uppercase SMARTS atoms would not match.
    # Ref: CarsiDock-Cov category 10 (Disulfide)
    name="isothiazolinone",
    smarts="[#16]1[#7][#6](=[#8])[#6][#6]1",
    attach_idx=0,
    add_h_idxs=(1,),
    break_bond=(0, 1),  # S-N ring bond broken
)

# ── Imine Condensation (Schiff Base) ──────────────────────────────────

IMINE_ALDEHYDE = WarheadRule(
    # [#6]-[CX3H1](=[OX1])
    #  0:R   1:C(H,=O)   2:O
    # Schiff base: Lys-NH2 + R-CHO → R-CH=N-Lys + H2O
    # O is removed (leaves as water with Lys-NH2), C becomes attachment point
    # Differs from aldehyde rule: aldehyde = nucleophilic addition (C=O→C-OH),
    # imine = condensation (C=O→C=N, O removed)
    # Example: pyridoxal phosphate (vitamin B6), voxelotor (FDA, sickle cell)
    # Ref: CarsiDock-Cov category 7 (Imine Condensation)
    name="imine_aldehyde",
    smarts="[#6]-[CX3H1](=[OX1])",
    attach_idx=1,
    leaving_idxs=(2,),
    auto_detect=False,  # overlaps with aldehyde SMARTS
)

IMINE_KETONE = WarheadRule(
    # [#6]-[CX3](=[OX1])-[#6]
    #  0:R   1:C(=O)   2:O   3:R'
    # Schiff base: Lys-NH2 + R-CO-R' → R-C(=N-Lys)-R' + H2O
    # O is removed (leaves as water with Lys-NH2), C becomes attachment point
    # Example: retinal + opsin Schiff base
    # Ref: CarsiDock-Cov category 7 (Imine Condensation)
    name="imine_ketone",
    smarts="[#6]-[CX3](=[OX1])-[#6]",
    attach_idx=1,
    leaving_idxs=(2,),
    auto_detect=False,  # extremely broad — matches nearly all ketones
)

# ── Others ────────────────────────────────────────────────────────────

IMINIUM = WarheadRule(
    # [NX3;+1]=[CX3]
    #  0:N(+, imine)  1:C(=N)
    # Nucleophilic addition to iminium: nucleophile attacks C (idx=1)
    # C=N double→single, N(+) charge neutralized (implicit by RDKit sanitize)
    # Ref: CarsiDock-Cov category 11 (Others)
    name="iminium",
    smarts="[NX3;+1]=[CX3]",
    attach_idx=1,
    bond_changes=(BondChange(0, 1, BondOrder.DOUBLE, BondOrder.SINGLE),),
    auto_detect=False,  # broad pattern
)

# Master catalog: name → rule mapping
WARHEAD_CATALOG: dict[str, WarheadRule] = {
    rule.name: rule
    for rule in [
        # Michael Addition
        ACRYLAMIDE,
        PROPIOLAMIDE,
        VINYL_ESTER,
        VINYL_NITRO,
        # Nucleophilic Addition
        NITRILE,
        ALDEHYDE,
        ALPHA_KETOAMIDE,
        BORONIC_ACID,
        # Nucleophilic Substitution
        CHLOROACETAMIDE,
        BROMOACETAMIDE,
        IODOACETAMIDE,
        FLUOROACETAMIDE,
        SULFONYL_FLUORIDE,
        PHOSPHONYL_HALIDE,
        ARYL_HALIDE,
        # Ring Opening (lactone/lactam)
        EPOXIDE,
        AZIRIDINE,
        BETA_LACTONE,
        BETA_LACTAM,
        GAMMA_LACTONE,
        GAMMA_LACTAM,
        # Ring Opening (sultone/sultam)
        BETA_SULTONE,
        BETA_SULTAM,
        GAMMA_SULTONE,
        GAMMA_SULTAM,
        # Disulfide / Thiol
        FREE_THIOL,
        DISULFIDE,
        ISOTHIAZOLINONE,
        # Imine Condensation
        IMINE_ALDEHYDE,
        IMINE_KETONE,
        # Others
        IMINIUM,
    ]
}
