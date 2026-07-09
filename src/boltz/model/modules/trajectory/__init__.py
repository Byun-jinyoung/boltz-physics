"""Trajectory collection and output module.

This module provides functionality for collecting intermediate coordinates
during diffusion sampling and writing them to various file formats.

Supports dual-mode collection:
- vanilla: Pure network predictions (before guidance/resampling)
- guided: After guidance updates and FK resampling (matches final CIF)

Key Components
--------------
TrajectoryCollector
    Callback interface for collecting trajectory data during diffusion sampling.
TrajectoryWriter
    Writes trajectory files in various formats (individual PDB, multi-model PDB).
create_collector
    Factory function to create a TrajectoryCollector instance.

Constants
---------
COLLECT_MODE_VANILLA, COLLECT_MODE_GUIDED, COLLECT_MODE_BOTH
    Collection mode constants.

Example
-------
>>> from boltz.model.modules.trajectory import create_collector, TrajectoryWriter
>>> collector = create_collector(
...     num_steps=100, multiplicity=1, num_atoms=1000, collect_mode="both"
... )
>>> # During diffusion loop:
>>> collector.on_step_vanilla(step_idx, noised_coords, denoised_coords)
>>> # After guidance + resampling:
>>> collector.on_step_guided(step_idx, noised_coords, denoised_coords)
>>> # After sampling:
>>> results = collector.get_results()
>>> writer = TrajectoryWriter(boltz2=True)
>>> writer.write(**results, ...)
"""

from boltz.model.modules.trajectory.collector import (
    COLLECT_MODE_BOTH,
    COLLECT_MODE_GUIDED,
    COLLECT_MODE_VANILLA,
    TrajectoryCollector,
    create_collector,
)
from boltz.model.modules.trajectory.writer import TrajectoryWriter

__all__ = [
    # Classes
    "TrajectoryCollector",
    "TrajectoryWriter",
    # Factory function
    "create_collector",
    # Constants
    "COLLECT_MODE_VANILLA",
    "COLLECT_MODE_GUIDED",
    "COLLECT_MODE_BOTH",
]
