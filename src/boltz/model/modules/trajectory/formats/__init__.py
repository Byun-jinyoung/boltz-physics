"""Trajectory output formats.

This module provides functions for converting trajectory data to various
file formats for visualization and analysis.

Currently Supported Formats
---------------------------
- Multi-model PDB: VMD-compatible trajectory format with proper topology inference
"""

from boltz.model.modules.trajectory.formats.multimodel_pdb import to_multimodel_pdb

__all__ = ["to_multimodel_pdb"]
