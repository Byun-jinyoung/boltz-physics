"""Trajectory file writer.

This module provides the TrajectoryWriter class for writing trajectory data
to various file formats, including individual PDB files and multi-model PDB.

Supports dual-mode output:
- vanilla: Pure network predictions (before guidance/resampling)
- guided: After guidance updates and FK resampling (matches final CIF)
"""

from dataclasses import replace
from pathlib import Path
from typing import Union

from torch import Tensor

from boltz.data.types import Structure, StructureV2
from boltz.data.write.pdb import to_pdb
from boltz.model.modules.trajectory.formats.multimodel_pdb import to_multimodel_pdb

# -----------------------------------------------------------------------------
# Output path constants
# -----------------------------------------------------------------------------
# Top-level subdirectory names for collection modes
VANILLA_SUBDIR = "vanilla"
GUIDED_SUBDIR = "guided"

# Subdirectory names for trajectory types
DENOISED_SUBDIR = "denoised"
NOISED_SUBDIR = "noised"

# Multi-model PDB filenames
DENOISED_MULTIMODEL_FILENAME = "denoised_trajectory.pdb"
NOISED_MULTIMODEL_FILENAME = "noised_trajectory.pdb"

# Individual step PDB filename pattern (use with .format(step_idx))
STEP_FILENAME_PATTERN = "step_{:03d}.pdb"


class TrajectoryWriter:
    """Writes trajectory files in various formats.

    Supports individual PDB files per step and multi-model PDB files
    for trajectory visualization in tools like VMD.

    This class encapsulates all trajectory output logic, allowing the
    main BoltzWriter to delegate trajectory handling with minimal code.

    Supports dual-mode output:
    - vanilla: Pure network predictions (before guidance/resampling)
    - guided: After guidance updates and FK resampling (matches final CIF)

    Attributes
    ----------
    boltz2 : bool
        Whether to use Boltz2 format for PDB output

    Example
    -------
    >>> writer = TrajectoryWriter(boltz2=True)
    >>> results = collector.get_results()
    >>> writer.write(
    ...     **results,
    ...     structure=structure,
    ...     output_dir=Path("output/trajectory/model_0"),
    ...     model_idx=0,
    ...     pad_mask=pad_mask,
    ... )
    """

    def __init__(self, boltz2: bool = False) -> None:
        """Initialize the writer.

        Parameters
        ----------
        boltz2 : bool
            Whether to use Boltz2 format for PDB output
        """
        self.boltz2 = boltz2

    def write(
        self,
        vanilla_denoised_traj: Tensor | None = None,
        vanilla_noised_traj: Tensor | None = None,
        guided_denoised_traj: Tensor | None = None,
        guided_noised_traj: Tensor | None = None,
        denoised_traj: Tensor | None = None,
        noised_traj: Tensor | None = None,
        structure: Union[Structure, StructureV2] = None,
        output_dir: Path = None,
        model_idx: int = 0,
        pad_mask: Tensor = None,
    ) -> None:
        """Write trajectory files.

        Outputs both individual step PDB files and a combined multi-model PDB
        for VMD-compatible trajectory visualization.

        Supports dual-mode output structure:
        - vanilla/: Pure network predictions
        - guided/: After guidance + resampling (matches final CIF)

        Parameters
        ----------
        vanilla_denoised_traj : Tensor | None
            Vanilla denoised trajectory (before guidance)
        vanilla_noised_traj : Tensor | None
            Vanilla noised trajectory (before guidance)
        guided_denoised_traj : Tensor | None
            Guided denoised trajectory (after guidance + resampling)
        guided_noised_traj : Tensor | None
            Guided noised trajectory (after guidance + resampling)
        denoised_traj : Tensor | None
            Legacy parameter - treated as guided_denoised_traj
        noised_traj : Tensor | None
            Legacy parameter - treated as guided_noised_traj
        structure : Structure | StructureV2
            Template structure with atom metadata
        output_dir : Path
            Base output directory for trajectory files.
            Will create subdirectories: vanilla/, guided/
        model_idx : int
            Current model index (used to select from multiplicity dimension)
        pad_mask : Tensor
            Atom padding mask, shape (batch, num_atoms)
        """
        # Write vanilla trajectory if available
        if vanilla_denoised_traj is not None:
            vanilla_dir = output_dir / VANILLA_SUBDIR
            self._write_trajectory_pair(
                denoised_traj=vanilla_denoised_traj,
                noised_traj=vanilla_noised_traj,
                structure=structure,
                output_dir=vanilla_dir,
                model_idx=model_idx,
                pad_mask=pad_mask,
            )

        # Write guided trajectory if available
        # Use guided_* parameters, fallback to legacy denoised/noised_traj
        effective_guided_denoised = guided_denoised_traj if guided_denoised_traj is not None else denoised_traj
        effective_guided_noised = guided_noised_traj if guided_noised_traj is not None else noised_traj

        if effective_guided_denoised is not None:
            guided_dir = output_dir / GUIDED_SUBDIR
            self._write_trajectory_pair(
                denoised_traj=effective_guided_denoised,
                noised_traj=effective_guided_noised,
                structure=structure,
                output_dir=guided_dir,
                model_idx=model_idx,
                pad_mask=pad_mask,
            )

    def _write_trajectory_pair(
        self,
        denoised_traj: Tensor,
        noised_traj: Tensor | None,
        structure: Union[Structure, StructureV2],
        output_dir: Path,
        model_idx: int,
        pad_mask: Tensor,
    ) -> None:
        """Write a pair of denoised/noised trajectories to a directory.

        Parameters
        ----------
        denoised_traj : Tensor
            Denoised trajectory, shape (num_steps, multiplicity, num_atoms, 3)
        noised_traj : Tensor | None
            Noised trajectory (optional), same shape as denoised_traj
        structure : Structure | StructureV2
            Template structure with atom metadata
        output_dir : Path
            Output directory (e.g., vanilla/ or guided/)
        model_idx : int
            Current model index
        pad_mask : Tensor
            Atom padding mask
        """
        # Write denoised trajectory
        self._write_trajectory_type(
            trajectory=denoised_traj,
            structure=structure,
            output_dir=output_dir,
            subdir_name=DENOISED_SUBDIR,
            multimodel_filename=DENOISED_MULTIMODEL_FILENAME,
            model_idx=model_idx,
            pad_mask=pad_mask,
        )

        # Write noised trajectory if available
        if noised_traj is not None:
            self._write_trajectory_type(
                trajectory=noised_traj,
                structure=structure,
                output_dir=output_dir,
                subdir_name=NOISED_SUBDIR,
                multimodel_filename=NOISED_MULTIMODEL_FILENAME,
                model_idx=model_idx,
                pad_mask=pad_mask,
            )

    def _write_trajectory_type(
        self,
        trajectory: Tensor,
        structure: Union[Structure, StructureV2],
        output_dir: Path,
        subdir_name: str,
        multimodel_filename: str,
        model_idx: int,
        pad_mask: Tensor,
    ) -> None:
        """Write a single trajectory type (individual PDBs + multi-model PDB).

        This is a helper method that encapsulates the common pattern of writing
        both individual step PDB files and a combined multi-model PDB file.

        Parameters
        ----------
        trajectory : Tensor
            Trajectory tensor, shape (num_steps, multiplicity, num_atoms, 3)
        structure : Structure | StructureV2
            Template structure with atom metadata
        output_dir : Path
            Base output directory
        subdir_name : str
            Subdirectory name for individual PDB files (e.g., "denoised")
        multimodel_filename : str
            Filename for the multi-model PDB file (e.g., "denoised_trajectory.pdb")
        model_idx : int
            Current model index (selects from multiplicity dimension)
        pad_mask : Tensor
            Atom padding mask
        """
        subdir = output_dir / subdir_name
        structures = self._write_individual_pdbs(
            trajectory=trajectory,
            structure=structure,
            output_dir=subdir,
            model_idx=model_idx,
            pad_mask=pad_mask,
        )
        self._write_multimodel_pdb(
            structures=structures,
            output_path=output_dir / multimodel_filename,
        )

    def _prepare_structure(
        self,
        coords: Tensor,
        structure: Union[Structure, StructureV2],
        pad_mask: Tensor,
    ) -> Union[Structure, StructureV2]:
        """Convert step coordinates to a Structure object.

        Parameters
        ----------
        coords : Tensor
            Atom coordinates for a single step, shape (num_atoms, 3)
        structure : Structure | StructureV2
            Template structure with atom metadata
        pad_mask : Tensor
            Atom padding mask

        Returns
        -------
        Structure | StructureV2
            New structure with updated coordinates
        """
        coords_unpad = coords[pad_mask.bool().cpu()].numpy()
        step_atoms = structure.atoms.copy()
        step_atoms["coords"] = coords_unpad
        return replace(structure, atoms=step_atoms)

    def _write_individual_pdbs(
        self,
        trajectory: Tensor,
        structure: Union[Structure, StructureV2],
        output_dir: Path,
        model_idx: int,
        pad_mask: Tensor,
    ) -> list[Union[Structure, StructureV2]]:
        """Write individual PDB files for each step.

        Parameters
        ----------
        trajectory : Tensor
            Trajectory tensor with shape (num_steps, multiplicity, num_atoms, 3)
        structure : Structure | StructureV2
            Template structure with atom metadata
        output_dir : Path
            Directory to save individual PDB files
        model_idx : int
            Current model index (selects from multiplicity dimension)
        pad_mask : Tensor
            Atom padding mask

        Returns
        -------
        list[Structure | StructureV2]
            List of Structure objects for each step (for multi-model PDB generation)

        Raises
        ------
        OSError
            If directory creation or file writing fails
        """
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            msg = f"Failed to create trajectory directory: {output_dir}"
            raise OSError(msg) from e

        structures = []
        num_steps = trajectory.shape[0]

        for step_idx in range(num_steps):
            coords = trajectory[step_idx, model_idx]
            step_structure = self._prepare_structure(coords, structure, pad_mask)
            structures.append(step_structure)

            pdb_path = output_dir / STEP_FILENAME_PATTERN.format(step_idx)
            try:
                with pdb_path.open("w") as f:
                    f.write(to_pdb(step_structure, boltz2=self.boltz2))
            except OSError as e:
                msg = f"Failed to write trajectory step file: {pdb_path}"
                raise OSError(msg) from e

        return structures

    def _write_multimodel_pdb(
        self,
        structures: list[Union[Structure, StructureV2]],
        output_path: Path,
    ) -> None:
        """Write a multi-model PDB file from structures.

        The last structure is placed as MODEL 1 for VMD topology inference,
        followed by the remaining structures in original order.

        Parameters
        ----------
        structures : list[Structure | StructureV2]
            List of Structure objects, one per step
        output_path : Path
            Path to save the multi-model PDB file
        """
        step_indices = list(range(len(structures)))
        multimodel_content = to_multimodel_pdb(
            structures=structures,
            step_indices=step_indices,
            reference_step_idx=-1,  # Last step as MODEL 1 for VMD topology
            boltz2=self.boltz2,
        )
        with output_path.open("w") as f:
            f.write(multimodel_content)
