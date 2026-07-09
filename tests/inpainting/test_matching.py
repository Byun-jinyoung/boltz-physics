"""`build_ligand_matching` integration — defensive guards.

Duplicate atom-name guard (parse-time `_build_tracked_graph` returns None) is
load-bearing for the radial prior path; this test prevents regression.

Shared ring factories (`_make_ring_mol`, `_ring_pair`) live in `_factories.py`.
"""

from __future__ import annotations

import pytest

Chem = pytest.importorskip("rdkit.Chem")

from boltz.data.parse.inpainting import (
    LigandPair,
    build_ligand_matching,
)

from ._factories import _make_ring_mol


def test_duplicate_atom_name_hard_error():
    mol = _make_ring_mol(8)
    names = ["C1", "C1"] + [f"C{i + 1}" for i in range(2, 8)]
    pair = LigandPair(
        template_name="T",
        query_chain="L",
        template_chain="L",
        query_ccd="LIG",
        template_ccd="LIG",
        query_mol=mol,
        template_mol=mol,
        query_atom_names=names,
        template_atom_name_to_coord={},
        mode="identity",
    )
    with pytest.raises(ValueError, match="duplicate atom names"):
        build_ligand_matching(pair)
