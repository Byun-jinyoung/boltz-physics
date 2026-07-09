"""Bond-local radial prior (DG_implementation_spec.md v4 §10).

Covers the shipped LP cross-bond mechanism:
- Enumeration of matched↔unmatched cross-bonds from the query molecule graph.
- Anchor/partner assignment (anchor = matched endpoint, partner = unmatched).
- Ideal bond length from the CCD conformer.
- Eligibility gating (only `identity` / `user_override` / matching-CCD `mixed`
  sources qualify; `auto_mcs` is short-circuited).
- Robustness: rotatable cross-bonds covered, shared-partner over-determined
  pairs dropped, many cross-bonds (> soft-hint cap) all retained, tracked
  graph rejects unknown atom names.

Shared ring factories (`_make_ring_mol`, `_ring_pair`, `_ring_bond_length`)
live in `_factories.py`. Chain / comb factories are local because no other
file uses them.
"""

from __future__ import annotations

import pytest

Chem = pytest.importorskip("rdkit.Chem")

from boltz.data.parse.inpainting import (
    LigandPair,
    _build_tracked_graph,
    _radial_prior_stage,
    build_ligand_matching,
)

from ._factories import _ring_bond_length, _ring_pair


# ---------------------------------------------------------------------------
# Cross-bond enumeration via build_ligand_matching (ring fixture)
# ---------------------------------------------------------------------------


def test_radial_prior_enumerates_all_cross_bonds():
    # Match C1–C4 → cross-bonds C4–C5 and C8–C1 (anchor = matched endpoint).
    pair = _ring_pair({"C1", "C2", "C3", "C4"})
    info = build_ligand_matching(pair)
    pairs = info.radial_prior_pairs
    assert len(pairs) == 2
    assert {(p.anchor_name, p.partner_name) for p in pairs} == {
        ("C4", "C5"),
        ("C1", "C8"),
    }
    # anchor is always matched, partner always unmatched.
    matched = {"C1", "C2", "C3", "C4"}
    for p in pairs:
        assert p.anchor_name in matched
        assert p.partner_name not in matched


def test_radial_prior_ideal_length_matches_conformer():
    pair = _ring_pair({"C1", "C2", "C3", "C4"})
    info = build_ligand_matching(pair)
    expect = _ring_bond_length()
    for p in info.radial_prior_pairs:
        assert p.ideal_length == pytest.approx(expect, abs=1e-5)


def test_radial_prior_atom_indices():
    pair = _ring_pair({"C1", "C2", "C3", "C4"})
    info = build_ligand_matching(pair)
    name_idx = {f"C{i + 1}": i for i in range(8)}
    for p in info.radial_prior_pairs:
        assert p.anchor_atom_index == name_idx[p.anchor_name]
        assert p.partner_atom_index == name_idx[p.partner_name]


def test_radial_prior_full_match_empty():
    pair = _ring_pair({f"C{i + 1}" for i in range(8)})
    info = build_ligand_matching(pair)
    assert info.radial_prior_pairs == []


def test_radial_prior_ineligible_source_empty():
    # auto-mcs source → not eligible → no radial prior (mirrors soft-hint gate).
    pair = _ring_pair({"C1", "C2", "C3", "C4"})
    object.__setattr__(pair, "mode", "auto_mcs")
    info = build_ligand_matching(pair)
    assert info.source == "auto-mcs"
    assert info.radial_prior_pairs == []


def test_radial_prior_ineligible_short_circuits():
    pair = _ring_pair({"C1", "C2", "C3", "C4"})
    rp = _radial_prior_stage(pair, ["C1", "C2", "C3", "C4"], eligible=False)
    assert rp["radial_prior_pairs"] == []


# ---------------------------------------------------------------------------
# Chain fixture — rotatable cross-bond + shared partner
# ---------------------------------------------------------------------------


def _make_chain_mol(n: int = 5) -> "Chem.Mol":
    """Linear carbon chain C1-...-Cn with a straight-line conformer.

    Acyclic — interior C-C bonds are rotatable single bonds, so a matched/
    unmatched boundary at an interior bond is a genuine rotatable cross-bond.
    """
    rw = Chem.RWMol()
    for i in range(n):
        a = Chem.Atom(6)
        a.SetProp("name", f"C{i + 1}")
        rw.AddAtom(a)
    for i in range(n - 1):
        rw.AddBond(i, i + 1, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(n)
    for i in range(n):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(1.5 * i, 0.0, 0.0))
    mol.AddConformer(conf, assignId=True)
    return mol


def _chain_pair(n: int, matched_names) -> LigandPair:
    mol = _make_chain_mol(n)
    conf = mol.GetConformer()
    names = [f"C{i + 1}" for i in range(n)]
    name_to_coord = {}
    for i, nm in enumerate(names):
        if nm in matched_names:
            p = conf.GetAtomPosition(i)
            name_to_coord[nm] = [p.x, p.y, p.z]
    return LigandPair(
        template_name="T", query_chain="L", template_chain="L",
        query_ccd="LIG", template_ccd="LIG", query_mol=mol, template_mol=mol,
        query_atom_names=names, template_atom_name_to_coord=name_to_coord,
        mode="identity",
    )


def test_radial_prior_covers_rotatable_cross_bond():
    # Chain C1..C5, matched C1-C3 → the C3-C4 cross-bond is an INTERIOR
    # single bond = genuinely rotatable. The distance-only radial prior has
    # no rigid-fragment scope, so it must still enumerate it (regression test
    # — the prior soft-hint mechanism would have skipped exactly this case).
    pair = _chain_pair(5, {"C1", "C2", "C3"})
    rp = _radial_prior_stage(pair, ["C1", "C2", "C3"], eligible=True)
    pairs = rp["radial_prior_pairs"]
    assert len(pairs) == 1
    assert (pairs[0].anchor_name, pairs[0].partner_name) == ("C3", "C4")
    assert pairs[0].ideal_length == pytest.approx(1.5, abs=1e-5)


def test_radial_prior_drops_shared_partner():
    # Chain C1..C5, matched {C1, C3}: C2 is bonded to two matched anchors
    # (C1 and C3) → over-determined → its cross-bonds dropped. C3-C4 keeps.
    pair = _chain_pair(5, {"C1", "C3"})
    rp = _radial_prior_stage(pair, ["C1", "C3"], eligible=True)
    pairs = rp["radial_prior_pairs"]
    assert {(p.anchor_name, p.partner_name) for p in pairs} == {("C3", "C4")}
    assert any("over-determined" in w for w in rp["warnings"])


# ---------------------------------------------------------------------------
# Comb fixture — many cross-bonds (> soft-hint cap)
# ---------------------------------------------------------------------------


def _make_comb_mol(k: int = 6) -> "Chem.Mol":
    """Backbone C1..Ck, each Ci carrying one pendant O — k distinct cross-bonds
    when the backbone is matched and the oxygens are not (no shared partner)."""
    rw = Chem.RWMol()
    for i in range(k):
        a = Chem.Atom(6)
        a.SetProp("name", f"C{i + 1}")
        rw.AddAtom(a)
    for i in range(k):
        a = Chem.Atom(8)
        a.SetProp("name", f"O{i + 1}")
        rw.AddAtom(a)
    for i in range(k - 1):
        rw.AddBond(i, i + 1, Chem.BondType.SINGLE)
    for i in range(k):
        rw.AddBond(i, k + i, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(2 * k)
    for i in range(k):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(1.5 * i, 0.0, 0.0))
    for i in range(k):
        conf.SetAtomPosition(k + i, Chem.rdGeometry.Point3D(1.5 * i, 1.4, 0.0))
    mol.AddConformer(conf, assignId=True)
    return mol


def test_radial_prior_handles_many_cross_bonds():
    # 6 cross-bonds (> the soft-hint CROSS_BOND_MAX=3). The radial prior has
    # its own generous cap and MUST NOT drop the feature on the inositol-class
    # target (codex R7 #1 — the original P7 bug).
    k = 6
    mol = _make_comb_mol(k)
    conf = mol.GetConformer()
    names = [f"C{i + 1}" for i in range(k)] + [f"O{i + 1}" for i in range(k)]
    matched = {f"C{i + 1}" for i in range(k)}
    name_to_coord = {
        nm: list(conf.GetAtomPosition(i))
        for i, nm in enumerate(names) if nm in matched
    }
    pair = LigandPair(
        template_name="T", query_chain="L", template_chain="L",
        query_ccd="LIG", template_ccd="LIG", query_mol=mol, template_mol=mol,
        query_atom_names=names, template_atom_name_to_coord=name_to_coord,
        mode="identity",
    )
    rp = _radial_prior_stage(pair, list(matched), eligible=True)
    pairs = rp["radial_prior_pairs"]
    assert len(pairs) == k  # all 6 retained, none dropped
    assert {(p.anchor_name, p.partner_name) for p in pairs} == {
        (f"C{i + 1}", f"O{i + 1}") for i in range(k)
    }


# ---------------------------------------------------------------------------
# _build_tracked_graph defensive check
# ---------------------------------------------------------------------------


def test_build_tracked_graph_rejects_missing_name():
    # A tracked name absent from query_mol → graph unsafe → None (codex R7 #2).
    mol = _make_chain_mol(4)
    g = _build_tracked_graph(mol, {"C1", "C2", "C3", "C4", "C99"})
    assert g is None
