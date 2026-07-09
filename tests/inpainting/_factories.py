"""Shared factories for tests/inpainting/.

Cross-file factories are kept as plain functions (not @pytest.fixture) because
they take parameters (e.g. ring size, matched-name set) — plain factories
compose better than parametrized fixtures for this style.

No `pytest.importorskip("rdkit.Chem")` at this scope: `test_geometry.py` and
`test_sampler.py` do not require RDKit. Per-file importorskip lives in the
files that actually need it (`test_matching.py`, `test_radial_prior.py`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

Chem = pytest.importorskip("rdkit.Chem")

from boltz.data.parse.inpainting import LigandPair


def _make_ring_mol(n: int = 8) -> "Chem.Mol":
    """Carbocyclic n-ring with named atoms and a puckered n-gon conformer.

    Ring bonds are in-ring single bonds → all non-rotatable, so every
    unmatched atom is rigid-fragment-connected.
    """
    rw = Chem.RWMol()
    for i in range(n):
        a = Chem.Atom(6)
        a.SetProp("name", f"C{i + 1}")
        rw.AddAtom(a)
    for i in range(n):
        rw.AddBond(i, (i + 1) % n, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(n)
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        # Puckered (alternating z) so the atom set has genuine 3D spread —
        # a planar set would fail the rank-ratio gate.
        z = 0.6 if i % 2 == 0 else -0.6
        conf.SetAtomPosition(
            i, Chem.rdGeometry.Point3D(2.0 * math.cos(ang), 2.0 * math.sin(ang), z)
        )
    mol.AddConformer(conf, assignId=True)
    return mol


def _ring_pair(matched_names, transform=None):
    """Build a LigandPair for an 8-ring, matching `matched_names` by identity.

    `transform` (R, t) is applied to the query conformer to produce template
    coords; default = identity transform → kabsch_rmsd ≈ 0.
    """
    mol = _make_ring_mol(8)
    conf = mol.GetConformer()
    names = [f"C{i + 1}" for i in range(8)]
    if transform is None:
        R = np.eye(3)
        t = np.zeros(3)
    else:
        R, t = transform
    name_to_coord = {}
    for i, nm in enumerate(names):
        if nm not in matched_names:
            continue
        p = conf.GetAtomPosition(i)
        q = np.array([p.x, p.y, p.z])
        name_to_coord[nm] = list((R @ q) + t)
    return LigandPair(
        template_name="T",
        query_chain="L",
        template_chain="L",
        query_ccd="LIG",
        template_ccd="LIG",
        query_mol=mol,
        template_mol=mol,
        query_atom_names=names,
        template_atom_name_to_coord=name_to_coord,
        mode="identity",
    )


def _ring_bond_length() -> float:
    """Adjacent-atom distance in the _make_ring_mol(8) conformer."""
    conf = _make_ring_mol(8).GetConformer()
    p0 = conf.GetAtomPosition(0)
    p1 = conf.GetAtomPosition(1)
    return math.dist((p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z))
