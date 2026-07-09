"""
Potentials package for molecular structure constraints.

This package provides various potential functions for guiding molecular structure
prediction, including bonded interactions, non-bonded interactions, and
experimental constraints.
"""

# Re-export from main potentials module (upstream v2.2.1)
from boltz.model.potentials.potentials import (
    Potential,
    FlatBottomPotential,
    DistancePotential,
    DihedralPotential,
    AbsDihedralPotential,
    PoseBustersPotential,
    ConnectionsPotential,
    VDWOverlapPotential,
    SymmetricChainCOMPotential,
    StereoBondPotential,
    ChiralAtomPotential,
    PlanarBondPotential,
    get_potentials,
)

# Re-export from amber module (user-added code)
from boltz.model.potentials.amber import (
    # Base potentials
    HarmonicPotential,
    PeriodicPotential,
    AnglePotential,
    # Amber potentials
    AmberPotential,
    AmberBondPotential,
    AmberAnglePotential,
    AmberDihedralPotential,
    # Nonbonded potentials
    AmberNonbondedPotential,
    VDWCalculator,
    ElectrostaticCalculator,
    # NMR potentials
    MinDistancePotential,
    NMRDistancePotential,
)

__all__ = [
    # Base classes (original)
    "Potential",
    "FlatBottomPotential",
    "DistancePotential",
    "DihedralPotential",
    "AbsDihedralPotential",
    # Original potentials
    "PoseBustersPotential",
    "ConnectionsPotential",
    "VDWOverlapPotential",
    "SymmetricChainCOMPotential",
    "StereoBondPotential",
    "ChiralAtomPotential",
    "PlanarBondPotential",
    # get_potentials function
    "get_potentials",
    # User-added base potentials
    "HarmonicPotential",
    "PeriodicPotential",
    "AnglePotential",
    # User-added Amber potentials
    "AmberPotential",
    "AmberBondPotential",
    "AmberAnglePotential",
    "AmberDihedralPotential",
    # User-added Nonbonded potentials
    "AmberNonbondedPotential",
    "VDWCalculator",
    "ElectrostaticCalculator",
    # User-added NMR potentials
    "MinDistancePotential",
    "NMRDistancePotential",
]
