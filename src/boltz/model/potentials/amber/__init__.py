"""
Amber force field module.

This module provides all Amber force field potentials and utilities:
- Bonded: AmberBondPotential, AmberAnglePotential, AmberDihedralPotential,
          NMRDistancePotential, NMRResidueCOMPotential, NMRChainCOMPotential
- Nonbonded: AmberNonbondedPotential, VDWCalculator, ElectrostaticCalculator
- Utils: GradientProtection, hydrogen utilities, topology utilities
"""

from boltz.model.potentials.amber.base import AmberPotential
from boltz.model.potentials.amber.energy_func import (
    HarmonicPotential,
    PeriodicPotential,
    AnglePotential,
    DihedralPotential,
    FlatBottomHarmonicPotential,
)
from boltz.model.potentials.amber.bonded import (
    AmberBondPotential,
    AmberAnglePotential,
    AmberDihedralPotential,
    NMRDistancePotential,
    NMRResidueCOMPotential,
    NMRChainCOMPotential,
    MinDistancePotential,
)
from boltz.model.potentials.amber.nonbonded import (
    AmberNonbondedPotential,
    VDWCalculator,
    ElectrostaticCalculator,
)

__all__ = [
    # Base
    "AmberPotential",
    # Energy functions
    "HarmonicPotential",
    "PeriodicPotential",
    "AnglePotential",
    "DihedralPotential",
    "FlatBottomHarmonicPotential",
    # Bonded potentials
    "AmberBondPotential",
    "AmberAnglePotential",
    "AmberDihedralPotential",
    "NMRDistancePotential",
    "NMRResidueCOMPotential",
    "NMRChainCOMPotential",
    "MinDistancePotential",
    # Nonbonded potentials
    "AmberNonbondedPotential",
    "VDWCalculator",
    "ElectrostaticCalculator",
]
