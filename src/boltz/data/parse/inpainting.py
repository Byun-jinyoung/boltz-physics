"""Internal preprocess helper for ligand template inpainting.

Builds typed `LigandMatchingInfo` objects directly from in-memory
query / template molecules, with no JSON sidecar required at runtime.

Scope (per docs/plans/template_inpainting/internal_preprocess_inpainting_recommendation.md):
- Heavy-atom MCS via rdFMCS (`completeRingsOnly`, `ringMatchesRingOnly`,
  `bondCompare=CompareOrderExact`, `matchChiralTag=False`, `timeout=10`).
- Symmetry tiebreaker: first SubstructMatch on each side.
  Kabsch RMSD tiebreaker is left as a future extension.
- Precedence (C5): user-override > identity (same CCD) > auto MCS.
- 0-match policy (current recommendation, see §3 A2 in design doc):
  warn + treat all atoms as unmatched (full inpaint).
- Multi-template: callers supply `template_name` so each
  `(template_name, query_chain, template_chain)` triple is recorded.

The module is import-free with respect to `boltz.data.parse.schema` to
avoid circular imports — schema.py depends on this helper, not the
reverse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Mol, rdFMCS

from boltz.data.types import (
    LigandAtomMatch,
    LigandMatchingInfo,
    LigandRadialPrior,
)

try:
    from rdkit import rdBase

    _RDKIT_VERSION: Optional[str] = rdBase.rdkitVersion
except Exception:  # pragma: no cover - extremely unlikely
    _RDKIT_VERSION = None


__all__ = [
    "LigandPair",
    "build_ligand_matching",
    "find_ligand_chain_atom_info",
    "build_template_atom_name_to_coord",
]


# ---------------------------------------------------------------------------
# Structure introspection helpers
# ---------------------------------------------------------------------------


def find_ligand_chain_atom_info(structure, chain_name: str) -> Optional[dict]:
    """Locate a ligand (NONPOLYMER) chain inside a parsed `StructureV2`.

    Returns
    -------
    dict | None
        ``{"chain_name", "ccd", "atom_names", "atom_coords", "is_present"}``
        or None if the chain is not present or is not a NONPOLYMER chain.
        Coordinates are returned only when each atom is present (otherwise
        the slot is set to None and the consumer must guard).
    """
    from boltz.data import const

    nonpolymer_id = const.chain_type_ids["NONPOLYMER"]

    for chain in structure.chains:
        if str(chain["name"]) != chain_name:
            continue
        if int(chain["mol_type"]) != nonpolymer_id:
            return None
        aidx = int(chain["atom_idx"])
        anum = int(chain["atom_num"])
        res_idx = int(chain["res_idx"])
        ccd = str(structure.residues[res_idx]["name"])
        atoms = structure.atoms[aidx : aidx + anum]
        names = [str(a["name"]) for a in atoms]
        coords = [list(map(float, a["coords"])) for a in atoms]
        is_present = [bool(a["is_present"]) for a in atoms]
        return {
            "chain_name": chain_name,
            "ccd": ccd,
            "atom_names": names,
            "atom_coords": coords,
            "is_present": is_present,
        }
    return None


def build_template_atom_name_to_coord(template_lig: dict) -> dict[str, list[float]]:
    """Map template ligand atom name → 3D coord (skip absent atoms)."""
    out: dict[str, list[float]] = {}
    for i, name in enumerate(template_lig["atom_names"]):
        if template_lig["is_present"][i]:
            out[name] = template_lig["atom_coords"][i]
    return out


# ---------------------------------------------------------------------------
# Input bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LigandPair:
    """Per (query_chain, template_chain) input bundle for the matching helper.

    The schema-layer caller is responsible for resolving these fields from
    the YAML `inpainting:` block + parsed structures.
    """

    template_name: str
    query_chain: str
    template_chain: str
    query_ccd: str
    template_ccd: str
    query_mol: Mol
    template_mol: Mol
    query_atom_names: list[str]
    template_atom_name_to_coord: dict[str, list[float]]
    user_atom_mapping: Optional[dict[str, str]] = None  # query_name -> template_name
    mode: Optional[str] = None  # "auto_mcs" | "user_override" | "identity" | "mixed"


# ---------------------------------------------------------------------------
# rdFMCS wrapper
# ---------------------------------------------------------------------------


def _run_mcs(
    query_mol: Mol,
    template_mol: Mol,
    *,
    timeout: int = 10,
):
    """Run heavy-atom rdFMCS matching.

    Returns
    -------
    (mcs_result, q_match_idx_list, t_match_idx_list, q_noh, t_noh)
        Tuple on success, or `(None, None, None, None, None)` on failure.
        `q_match_idx_list` and `t_match_idx_list` index into the H-stripped
        molecules (`q_noh`, `t_noh`).
    """
    q_noh = Chem.RemoveHs(query_mol)
    t_noh = Chem.RemoveHs(template_mol)

    mcs = rdFMCS.FindMCS(
        [q_noh, t_noh],
        completeRingsOnly=True,
        matchValences=True,
        ringMatchesRingOnly=True,
        matchChiralTag=False,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=timeout,
    )
    if mcs.numAtoms == 0 or mcs.smartsString is None:
        return None, None, None, None, None

    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return None, None, None, None, None

    q_matches = q_noh.GetSubstructMatches(patt, uniquify=False, maxMatches=1000)
    t_matches = t_noh.GetSubstructMatches(patt, uniquify=False, maxMatches=1000)
    if not q_matches or not t_matches:
        return mcs, None, None, q_noh, t_noh

    # First match on each side (Kabsch RMSD tiebreaker deferred).
    return mcs, list(q_matches[0]), list(t_matches[0]), q_noh, t_noh


def _atom_names_from_noh(mol: Mol) -> list[str]:
    """Extract atom names from an H-stripped Mol."""
    out = []
    for a in mol.GetAtoms():
        if a.HasProp("name"):
            out.append(a.GetProp("name"))
        else:
            out.append("")
    return out


# ---------------------------------------------------------------------------
# Builders for each precedence path
# ---------------------------------------------------------------------------


def _build_user_override(
    pair: LigandPair,
    template_name_to_index: dict[str, int],
) -> tuple[list[LigandAtomMatch], list[str], list[str]]:
    """Produce atom_matching list from user-supplied query→template name dict.

    Returns
    -------
    atom_matching, matched_q_names, warnings
    """
    matches: list[LigandAtomMatch] = []
    matched_q_names: list[str] = []
    warnings: list[str] = []

    if not pair.user_atom_mapping:
        return matches, matched_q_names, warnings

    q_name_to_index = {n: i for i, n in enumerate(pair.query_atom_names)}

    for q_name, t_name in pair.user_atom_mapping.items():
        if q_name not in q_name_to_index:
            warnings.append(
                f"user_override: query atom '{q_name}' not found in chain "
                f"{pair.query_chain!r}"
            )
            continue
        if t_name not in pair.template_atom_name_to_coord:
            warnings.append(
                f"user_override: template atom '{t_name}' not present in chain "
                f"{pair.template_chain!r} structure"
            )
            continue
        coord = pair.template_atom_name_to_coord[t_name]
        matches.append(
            LigandAtomMatch(
                query_name=q_name,
                template_name=t_name,
                template_coord=list(coord),
                query_atom_index=q_name_to_index[q_name],
                template_atom_index=template_name_to_index.get(t_name),
            )
        )
        matched_q_names.append(q_name)

    return matches, matched_q_names, warnings


def _build_identity(
    pair: LigandPair,
    template_name_to_index: dict[str, int],
) -> tuple[list[LigandAtomMatch], list[str], list[str]]:
    """Same-CCD identity match: query atom name == template atom name.

    Only atoms that are both in the query atom list and present in the
    template structure are matched. Atoms missing from the template
    structure (disorder, partial fragment) are left unmatched.
    """
    matches: list[LigandAtomMatch] = []
    matched_q_names: list[str] = []
    warnings: list[str] = []

    for q_idx, q_name in enumerate(pair.query_atom_names):
        coord = pair.template_atom_name_to_coord.get(q_name)
        if coord is None:
            continue
        matches.append(
            LigandAtomMatch(
                query_name=q_name,
                template_name=q_name,
                template_coord=list(coord),
                query_atom_index=q_idx,
                template_atom_index=template_name_to_index.get(q_name),
            )
        )
        matched_q_names.append(q_name)

    return matches, matched_q_names, warnings


def _build_auto_mcs(
    pair: LigandPair,
    template_name_to_index: dict[str, int],
    *,
    timeout: int = 10,
) -> tuple[list[LigandAtomMatch], list[str], list[str], Optional[str]]:
    """Run heavy-atom rdFMCS and produce LigandAtomMatch list.

    Returns
    -------
    atom_matching, matched_q_names, warnings, mcs_smarts
    """
    matches: list[LigandAtomMatch] = []
    matched_q_names: list[str] = []
    warnings: list[str] = []

    mcs, q_idx_list, t_idx_list, q_noh, t_noh = _run_mcs(
        pair.query_mol, pair.template_mol, timeout=timeout
    )
    if mcs is None:
        warnings.append(
            f"rdFMCS found 0 common atoms between query CCD {pair.query_ccd!r} "
            f"and template CCD {pair.template_ccd!r}; all query atoms will be "
            f"treated as unmatched (full inpaint)."
        )
        return matches, matched_q_names, warnings, None
    if q_idx_list is None or t_idx_list is None:
        warnings.append(
            f"rdFMCS produced a SMARTS but SubstructMatch returned no hit "
            f"(query CCD={pair.query_ccd!r}, template CCD={pair.template_ccd!r})."
        )
        return matches, matched_q_names, warnings, mcs.smartsString

    q_atom_names_noh = _atom_names_from_noh(q_noh)
    t_atom_names_noh = _atom_names_from_noh(t_noh)

    q_name_to_index = {n: i for i, n in enumerate(pair.query_atom_names)}

    for qi, ti in zip(q_idx_list, t_idx_list):
        q_name = q_atom_names_noh[qi] if qi < len(q_atom_names_noh) else ""
        t_name = t_atom_names_noh[ti] if ti < len(t_atom_names_noh) else ""
        if not q_name or not t_name:
            continue
        coord = pair.template_atom_name_to_coord.get(t_name)
        if coord is None:
            # Template Mol exposes the atom by name but the parsed structure
            # is missing it (disorder / partial fragment). Skip.
            continue
        matches.append(
            LigandAtomMatch(
                query_name=q_name,
                template_name=t_name,
                template_coord=list(coord),
                query_atom_index=q_name_to_index.get(q_name),
                template_atom_index=template_name_to_index.get(t_name),
            )
        )
        matched_q_names.append(q_name)

    return matches, matched_q_names, warnings, mcs.smartsString


# ---------------------------------------------------------------------------
# D+G template-extension stage (DG_implementation_spec.md v3)
#
# At parse time, Kabsch-align the query ligand's own conformer onto the matched
# template atoms and synthesize approximate "soft hint" coordinates for
# rigid-fragment-connected unmatched atoms. A multi-signal scope gate (G)
# suppresses the hints when the case is outside the validated envelope.
# ---------------------------------------------------------------------------

# Radial prior (DG spec v4 §10) cross-bond enumeration cap. Designed to handle
# many cross-bonds (inositol target = 6); env-overridable for sweeps.
RADIAL_CROSS_BOND_MAX = 64  # max cross-bonds the radial prior will enumerate


def _dg_thresholds() -> dict:
    """Resolve radial-prior thresholds, env override > module default."""
    import os

    def _f(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, default))
        except (TypeError, ValueError):
            return default

    return {
        "radial_cross_bond_max": _f(
            "BOLTZ_INPAINT_RADIAL_CROSS_BOND_MAX", RADIAL_CROSS_BOND_MAX
        ),
    }


def _build_tracked_graph(
    query_mol: Mol, name_set: set[str]
) -> Optional[dict]:
    """Build the heavy-atom bond graph of `query_mol` restricted to tracked atoms.

    Tracked atoms are those whose RDKit `name` prop is in `name_set` (the query
    chain atom names). Returns a dict with `adj` (name -> set[name]) and `edges`
    (list of name pairs), or None if atom names do not map 1:1 (duplicate /
    missing names → unsafe).
    """
    idx_to_name: dict[int, str] = {}
    name_to_idx: dict[str, int] = {}
    for atom in query_mol.GetAtoms():
        if not atom.HasProp("name"):
            continue
        nm = atom.GetProp("name")
        if nm not in name_set:
            continue
        if nm in name_to_idx:
            # Duplicate name inside query_mol — atom-name keying is unsafe.
            return None
        idx_to_name[atom.GetIdx()] = nm
        name_to_idx[nm] = atom.GetIdx()

    if set(name_to_idx) != name_set:
        # A tracked atom name is absent from query_mol — the graph would be
        # partial and silently under-enumerate bonds / cross-bonds. Treat as
        # unsafe (codex R7 #2): callers fall back to FREE / no-prior.
        return None

    adj: dict[str, set[str]] = {n: set() for n in name_to_idx}
    edges: list[tuple[str, str]] = []
    for bond in query_mol.GetBonds():
        ai = bond.GetBeginAtomIdx()
        bi = bond.GetEndAtomIdx()
        if ai not in idx_to_name or bi not in idx_to_name:
            continue
        na, nb = idx_to_name[ai], idx_to_name[bi]
        adj[na].add(nb)
        adj[nb].add(na)
        edges.append((na, nb))
    return {"adj": adj, "edges": edges}


def _get_conformer_positions(query_mol: Mol) -> Optional[dict[str, np.ndarray]]:
    """Map query atom name -> 3D conformer position.

    Uses the existing conformer; if none, attempts a deterministic embed.
    Returns None when no conformer can be obtained.
    """
    mol = query_mol
    if mol.GetNumConformers() == 0:
        mol = Chem.Mol(query_mol)
        try:
            from rdkit.Chem import AllChem

            if AllChem.EmbedMolecule(mol, randomSeed=0xF00D) != 0:
                return None
        except Exception:
            return None
    conf = mol.GetConformer()
    out: dict[str, np.ndarray] = {}
    for atom in mol.GetAtoms():
        if not atom.HasProp("name"):
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        out[atom.GetProp("name")] = np.array([p.x, p.y, p.z], dtype=float)
    return out


def _radial_prior_stage(
    pair: LigandPair,
    matched_q_names: list[str],
    *,
    eligible: bool,
) -> dict:
    """Option 1 (DG spec v4 §10): enumerate LP cross-bonds and record a
    distance-only radial prior for each.

    A cross-bond joins one matched (anchor) and one unmatched (partner) ligand
    atom. For each, the CCD-ideal conformer bond length is recorded; the
    sampler later biases only ‖partner − anchor‖ toward it, leaving torsion
    free. Unlike the soft hint this needs no Kabsch and no rigid-fragment
    scope, so it covers *all* cross-bonds incl. rotatable esters.

    Returns {"radial_prior_pairs": [...], "warnings": [...]}. Any failure
    routes to an empty list (no prior, no crash).
    """
    warnings: list[str] = []
    result: dict = {"radial_prior_pairs": [], "warnings": warnings}

    matched_names = set(matched_q_names)
    name_set = set(pair.query_atom_names)
    unmatched_names = [n for n in pair.query_atom_names if n not in matched_names]
    if not matched_names or not unmatched_names:
        return result  # full match or 0-match chain — no cross-bonds

    if not eligible:
        warnings.append(
            "radial-prior: source/CCD not eligible (auto-mcs or cross-CCD "
            "mixed); no radial prior."
        )
        return result

    graph = _build_tracked_graph(pair.query_mol, name_set)
    if graph is None:
        warnings.append(
            "radial-prior: query_mol atom names do not map 1:1 to query "
            "chain; no radial prior."
        )
        return result

    # Enumerate cross-bonds: bonds with exactly one matched endpoint.
    cross_edges: list[tuple[str, str]] = []
    for a, b in graph["edges"]:
        a_m, b_m = a in matched_names, b in matched_names
        if a_m == b_m:
            continue
        anchor, partner = (a, b) if a_m else (b, a)
        cross_edges.append((anchor, partner))
    if not cross_edges:
        return result

    # Drop shared-partner cross-bonds (codex R7 #5): a partner bonded to >=2
    # matched anchors is over-determined; sequentially projecting it per pair
    # would be a Gauss-Seidel sweep = an iterative solver, which the L2
    # constraints forbid. Dropping them leaves every retained partner with
    # exactly one anchor → all pairs independent (no constraint coupling).
    from collections import Counter

    partner_count = Counter(p for _, p in cross_edges)
    shared = {p for p, c in partner_count.items() if c > 1}
    if shared:
        warnings.append(
            f"radial-prior: {len(shared)} unmatched atom(s) bonded to >=2 "
            f"matched anchors (over-determined); their cross-bonds dropped."
        )
        cross_edges = [(a, p) for a, p in cross_edges if p not in shared]
    if not cross_edges:
        return result

    # Radial prior uses its OWN cap (RADIAL_CROSS_BOND_MAX) — it must handle
    # many cross-bonds (inositol target = 6), not the soft-hint cap of 3.
    thr = _dg_thresholds()
    if len(cross_edges) > thr["radial_cross_bond_max"]:
        warnings.append(
            f"radial-prior: cross_bond_count={len(cross_edges)} > "
            f"{thr['radial_cross_bond_max']:g} cap; no radial prior."
        )
        return result

    positions = _get_conformer_positions(pair.query_mol)
    if positions is None:
        warnings.append(
            "radial-prior: no query conformer and embedding failed; no "
            "radial prior."
        )
        return result

    name_to_qidx = {n: i for i, n in enumerate(pair.query_atom_names)}
    priors: list[LigandRadialPrior] = []
    for anchor, partner in cross_edges:
        pa, pp = positions.get(anchor), positions.get(partner)
        if pa is None or pp is None:
            warnings.append(
                f"radial-prior: missing conformer coord for cross-bond "
                f"{anchor}-{partner}; skipped."
            )
            continue
        ideal = float(np.linalg.norm(pa - pp))
        priors.append(
            LigandRadialPrior(
                anchor_name=anchor,
                partner_name=partner,
                anchor_atom_index=name_to_qidx.get(anchor),
                partner_atom_index=name_to_qidx.get(partner),
                ideal_length=ideal,
            )
        )
    result["radial_prior_pairs"] = priors
    if not priors:
        warnings.append(
            "radial-prior: no usable cross-bonds; no radial prior."
        )
    return result


# ---------------------------------------------------------------------------
# Top-level entrypoint
# ---------------------------------------------------------------------------


def build_ligand_matching(
    pair: LigandPair,
    template_name_to_index: Optional[dict[str, int]] = None,
    *,
    mcs_timeout: int = 10,
) -> LigandMatchingInfo:
    """Build a `LigandMatchingInfo` for one (query_chain, template_chain) pair.

    Precedence (C5):
        1. user-override (any explicit `atom_mapping` entries)
        2. identity (same CCD, atom-name)
        3. auto MCS (rdFMCS heavy-atom)

    `mode == "user_override"` forces (1) only and skips fallbacks.
    `mode == "mixed"` runs (1) then auto-MCS for atoms not yet matched.
    `mode == "auto_mcs"` skips (1)(2) and goes straight to auto-MCS.
    `mode == "identity"` forces (2) only.
    `mode is None` → auto-decide: if `user_atom_mapping` non-empty → mixed
    behaviour with same-CCD identity skipped; else identity if same CCD;
    else auto-MCS.
    """
    if template_name_to_index is None:
        template_name_to_index = {}

    # Radial prior (and other atom-name-keyed paths) require unique query
    # atom names; `_build_tracked_graph` returns None otherwise.
    if len(pair.query_atom_names) != len(set(pair.query_atom_names)):
        msg = (
            f"inpainting query chain {pair.query_chain!r}: ligand has duplicate "
            f"atom names — atom-name-keyed inpainting is unsafe. "
            f"Provide a ligand with unique atom names."
        )
        raise ValueError(msg)

    has_override = bool(pair.user_atom_mapping)
    same_ccd = pair.query_ccd == pair.template_ccd

    # Decide effective execution path.
    mode = pair.mode
    if mode is None:
        if has_override:
            mode = "mixed"
        elif same_ccd:
            mode = "identity"
        else:
            mode = "auto_mcs"

    matches: list[LigandAtomMatch] = []
    matched_q_names: list[str] = []
    warnings: list[str] = []
    mcs_smarts: Optional[str] = None
    source = mode

    if mode == "user_override":
        m, n, w = _build_user_override(pair, template_name_to_index)
        matches.extend(m)
        matched_q_names.extend(n)
        warnings.extend(w)

    elif mode == "identity":
        if not same_ccd:
            warnings.append(
                f"mode=identity requested but CCDs differ "
                f"(query={pair.query_ccd!r}, template={pair.template_ccd!r}); "
                f"falling back to auto MCS."
            )
            m, n, w, mcs_smarts = _build_auto_mcs(
                pair, template_name_to_index, timeout=mcs_timeout
            )
            source = "auto-mcs"
        else:
            m, n, w = _build_identity(pair, template_name_to_index)
        matches.extend(m)
        matched_q_names.extend(n)
        warnings.extend(w)

    elif mode == "auto_mcs":
        m, n, w, mcs_smarts = _build_auto_mcs(
            pair, template_name_to_index, timeout=mcs_timeout
        )
        matches.extend(m)
        matched_q_names.extend(n)
        warnings.extend(w)

    elif mode == "mixed":
        # 1. user-override first
        m, n, w = _build_user_override(pair, template_name_to_index)
        matches.extend(m)
        matched_q_names.extend(n)
        warnings.extend(w)
        already = set(matched_q_names)
        # 2. fill remaining atoms.
        #    - same-CCD pairs prefer identity (atom-name) fallback per user
        #      policy (§4 in design doc): "explicit override 기본 / same-CCD
        #      fallback 유지 / auto MCS 사용". Same-CCD identity is faster
        #      and deterministic — preferred over MCS when applicable.
        #    - cross-CCD pairs fall through to auto-MCS.
        if same_ccd:
            m2, _, w2 = _build_identity(pair, template_name_to_index)
            warnings.extend(w2)
            for am in m2:
                if am.query_name in already:
                    continue
                matches.append(am)
                matched_q_names.append(am.query_name)
        else:
            m2, _, w2, mcs_smarts = _build_auto_mcs(
                pair, template_name_to_index, timeout=mcs_timeout
            )
            warnings.extend(w2)
            for am in m2:
                if am.query_name in already:
                    continue
                matches.append(am)
                matched_q_names.append(am.query_name)

    else:
        warnings.append(f"unknown mode={mode!r}; treating as auto_mcs.")
        m, n, w, mcs_smarts = _build_auto_mcs(
            pair, template_name_to_index, timeout=mcs_timeout
        )
        matches.extend(m)
        matched_q_names.extend(n)
        warnings.extend(w)
        source = "auto-mcs"

    # Normalize source label to dataclass enum form (hyphens, not underscores
    # for "auto-mcs"; underscores allowed elsewhere).
    source_label_map = {
        "auto_mcs": "auto-mcs",
        "user_override": "user-override",
        "identity": "identity",
        "mixed": "mixed",
    }
    source = source_label_map.get(source, source)

    matched_set = set(matched_q_names)
    unmatched = [n for n in pair.query_atom_names if n not in matched_set]

    # Radial prior (DG spec v4 §10) — bond-local distance prior on LP
    # cross-bonds. Eligibility: chirality-safe correspondences only — identity
    # / user-override / same-CCD mixed (whose fill path is identity, not
    # auto-MCS). auto-mcs and cross-CCD mixed → FREE (no radial prior).
    radial_eligible = source in ("identity", "user-override") or (
        source == "mixed" and same_ccd
    )
    rp = _radial_prior_stage(
        pair, matched_q_names, eligible=radial_eligible
    )
    warnings.extend(rp["warnings"])

    return LigandMatchingInfo(
        query_chain=pair.query_chain,
        template_chain=pair.template_chain,
        template_name=pair.template_name,
        query_ccd=pair.query_ccd,
        template_ccd=pair.template_ccd,
        source=source,
        atom_matching=matches,
        unmatched_query_atoms=unmatched,
        mcs_smarts=mcs_smarts,
        num_matched_atoms=len(matches),
        rdkit_version=_RDKIT_VERSION,
        warnings=warnings,
        radial_prior_pairs=rp["radial_prior_pairs"],
    )
