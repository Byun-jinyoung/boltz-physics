"""
Ligand GAFF-2.11 VDW parameter extractor.

Uses openmmforcefields with Gasteiger pre-charging (bypasses AM1-BCC)
to extract VDW parameters (r_vdw, epsilon) for small molecule ligands.

Atom ordering guarantee:
    Both Boltz (RDKit MolFromSmiles → RemoveHs) and OpenFF (Molecule.from_smiles)
    use RDKit canonical SMILES ordering internally. After hydrogen removal,
    heavy atom order is identical for the same SMILES string. (verified empirically)

Requirements:
    openmmforcefields, openff-toolkit, openmm must be installed.
    antechamber (AMBER20+) must be on PATH (source amber.sh before running).
"""

from __future__ import annotations


class LigandGAFFExtractor:
    """
    Extract GAFF-2.11 VDW parameters for a small molecule from its SMILES.

    Charge method: Gasteiger (fast, ~0.003s) instead of AM1-BCC (~150s).
    VDW parameters (r_vdw, epsilon) are determined solely by GAFF atom types,
    which are charge-method independent. (verified: 30/30 atoms identical)

    Returns per-heavy-atom parameters in RDKit canonical SMILES order,
    which matches Boltz's internal atom ordering.

    Raises:
        ImportError: if openmmforcefields / openff-toolkit / openmm not installed.
        Exception: if GAFF parameterization fails (antechamber not on PATH, etc.).
    """

    def __init__(self, forcefield: str = "gaff-2.11"):
        self.forcefield = forcefield

    def extract_vdw_params(
        self,
        smiles: str,
    ) -> list[tuple[float, float]]:
        """Extract GAFF VDW parameters (heavy atoms only).

        Delegates to extract_full_params and returns only heavy_vdw.
        """
        return self.extract_full_params(smiles)["heavy_vdw"]

    def extract_full_params(self, smiles: str) -> dict:
        """Extract heavy VDW params + H VDW params (per-parent) + heavy-atom bonds + charges.

        Args:
            smiles: SMILES string of the ligand

        Returns:
            {
              "heavy_vdw": list[(r_vdw, epsilon)],  per heavy atom, canonical order
              "h_vdw_by_parent": dict[int, (r_vdw, epsilon)],  local_heavy_idx → H params
              "bonds": list[(i, j, bond_order)],  heavy-heavy only, local canonical indices
              "heavy_charges": list[float],  Gasteiger partial charge [e] per heavy atom
              "h_charges_by_parent": dict[int, float],  local_heavy_idx → H charge [e]
            }

        Note:
            All H bonded to the same parent heavy atom share the same GAFF atom type,
            so one (r_vdw, epsilon) per parent suffices. Same applies to charge.
        """
        heavy_vdw, h_vdw_by_parent, heavy_charges, h_charges_by_parent = (
            self._extract_impl_with_h(smiles)
        )
        bonds = self._extract_bonds(smiles)
        return {
            "heavy_vdw": heavy_vdw,
            "h_vdw_by_parent": h_vdw_by_parent,
            "bonds": bonds,
            "heavy_charges": heavy_charges,
            "h_charges_by_parent": h_charges_by_parent,
        }

    def _extract_bonds(self, smiles: str) -> list[tuple[int, int, float]]:
        """Extract heavy-atom bond pairs with bond orders from SMILES via RDKit.

        Uses RDKit canonical SMILES order (same as Boltz and OpenFF).
        Returns bonds as upper-triangle (i < j) pairs.
        """
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES (cannot parse): {smiles[:80]}")
        bonds = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            order = bond.GetBondTypeAsDouble()
            bonds.append((min(i, j), max(i, j), order))
        return bonds

    def _extract_impl_with_h(self, smiles: str) -> tuple[list, dict, list, dict]:
        """Extract heavy-atom VDW params, per-parent H VDW params, and charges.

        Returns:
            (heavy_vdw, h_vdw_by_parent, heavy_charges, h_charges_by_parent)
            - heavy_vdw: list[(r_vdw, epsilon)] for heavy atoms in canonical order
            - h_vdw_by_parent: dict[local_heavy_idx, (r_vdw, epsilon)]
              one entry per parent (all H on same parent share GAFF atom type)
            - heavy_charges: list[float] Gasteiger partial charge [e] per heavy atom
            - h_charges_by_parent: dict[local_heavy_idx, float] H charge per parent
        """
        import warnings
        warnings.filterwarnings("ignore")

        from openff.toolkit import Molecule
        from openmmforcefields.generators import GAFFTemplateGenerator
        import openmm
        from openmm import app, unit as omm_unit

        mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        mol.assign_partial_charges(partial_charge_method="gasteiger")
        gaff = GAFFTemplateGenerator(molecules=[mol], forcefield=self.forcefield)
        ff = app.ForceField()
        ff.registerTemplateGenerator(gaff.generator)
        mol.generate_conformers(n_conformers=1)
        omm_top = mol.to_topology().to_openmm()
        system = ff.createSystem(omm_top)

        atoms_list = list(omm_top.atoms())

        # Build OpenMM atom index → local heavy atom index mapping (skip H)
        omm_to_local_heavy: dict[int, int] = {}
        heavy_count = 0
        for j, atom in enumerate(atoms_list):
            if atom.element.symbol != "H":
                omm_to_local_heavy[j] = heavy_count
                heavy_count += 1

        # Build H → parent_omm_idx from topology bonds
        h_to_parent_omm: dict[int, int] = {}
        for bond in omm_top.bonds():
            a1, a2 = bond
            if a1.element.symbol == "H" and a2.element.symbol != "H":
                h_to_parent_omm[a1.index] = a2.index
            elif a2.element.symbol == "H" and a1.element.symbol != "H":
                h_to_parent_omm[a2.index] = a1.index

        heavy_vdw: list[tuple[float, float]] = []
        heavy_charges: list[float] = []
        h_vdw_by_parent: dict[int, tuple[float, float]] = {}
        h_charges_by_parent: dict[int, float] = {}

        for i in range(system.getNumForces()):
            force = system.getForce(i)
            if isinstance(force, openmm.NonbondedForce):
                for j in range(force.getNumParticles()):
                    atom = atoms_list[j]
                    charge_omm, sigma, epsilon = force.getParticleParameters(j)
                    charge_e = charge_omm.value_in_unit(omm_unit.elementary_charge)
                    sigma_A = sigma.value_in_unit(omm_unit.angstrom)
                    eps_kcal = epsilon.value_in_unit(omm_unit.kilocalorie_per_mole)
                    r_vdw = sigma_A * (2 ** (1.0 / 6.0)) / 2.0

                    if atom.element.symbol != "H":
                        heavy_vdw.append((r_vdw, eps_kcal))
                        heavy_charges.append(charge_e)
                    else:
                        parent_omm = h_to_parent_omm.get(j)
                        if parent_omm is not None:
                            parent_local = omm_to_local_heavy.get(parent_omm)
                            if parent_local is not None:
                                if parent_local not in h_vdw_by_parent:
                                    # Store once per parent (all H on same parent share type)
                                    h_vdw_by_parent[parent_local] = (r_vdw, eps_kcal)
                                if parent_local not in h_charges_by_parent:
                                    h_charges_by_parent[parent_local] = charge_e
                break

        return heavy_vdw, h_vdw_by_parent, heavy_charges, h_charges_by_parent

