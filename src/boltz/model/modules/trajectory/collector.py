"""Trajectory collector for diffusion sampling.

This module provides the TrajectoryCollector class that collects intermediate
coordinates during the diffusion sampling loop without embedding collection
logic inline in the diffusion module.

Supports two collection modes:
- vanilla: Network prediction only (before guidance/resampling)
- guided: After guidance updates and FK resampling
- both: Collect both trajectories (default)
"""

import torch
from torch import Tensor

# Valid collection modes
COLLECT_MODE_VANILLA = "vanilla"
COLLECT_MODE_GUIDED = "guided"
COLLECT_MODE_BOTH = "both"
VALID_COLLECT_MODES = (COLLECT_MODE_VANILLA, COLLECT_MODE_GUIDED, COLLECT_MODE_BOTH)


class TrajectoryCollector:
    """Collects intermediate coordinates during diffusion sampling.

    This class provides a callback interface for diffusion sampling loops
    to collect trajectory data. By using a collector object instead of inline
    code, the diffusion module only needs hook calls, reducing code
    coupling and merge conflicts with upstream changes.

    Supports dual-mode collection:
    - vanilla: Pure network predictions (before guidance/resampling)
    - guided: Coordinates after guidance updates and FK resampling

    Attributes
    ----------
    collect_mode : str
        Collection mode: "vanilla", "guided", or "both"
    vanilla_denoised_traj : Tensor or None
        Vanilla denoised coordinates (if collect_mode includes vanilla)
    vanilla_noised_traj : Tensor or None
        Vanilla noised coordinates (if collect_mode includes vanilla)
    guided_denoised_traj : Tensor or None
        Guided denoised coordinates (if collect_mode includes guided)
    guided_noised_traj : Tensor or None
        Guided noised coordinates (if collect_mode includes guided)

    Example
    -------
    >>> collector = TrajectoryCollector(num_steps=100, multiplicity=1, num_atoms=500)
    >>> for step_idx in range(100):
    ...     # ... network forward ...
    ...     collector.on_step_vanilla(step_idx, atom_coords, atom_coords_denoised)
    ...     # ... guidance + resampling ...
    ...     collector.on_step_guided(step_idx, atom_coords, atom_coords_denoised)
    >>> results = collector.get_results()
    """

    def __init__(
        self,
        num_steps: int,
        multiplicity: int,
        num_atoms: int,
        collect_mode: str = COLLECT_MODE_BOTH,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Initialize trajectory storage.

        Parameters
        ----------
        num_steps : int
            Number of diffusion sampling steps
        multiplicity : int
            Number of parallel samples (diffusion_samples * num_particles if FK steering)
        num_atoms : int
            Number of atoms in the structure (padded)
        collect_mode : str
            Collection mode:
            - "vanilla": Network prediction only (pure predictions)
            - "guided": After guidance + resampling (matches final CIF)
            - "both": Both trajectories (default)
        dtype : torch.dtype
            Data type for storage tensors (default: float32)
        device : str
            Device for storage. 'cpu' is recommended to save GPU memory.
        """
        if collect_mode not in VALID_COLLECT_MODES:
            raise ValueError(
                f"Invalid collect_mode: {collect_mode}. "
                f"Must be one of {VALID_COLLECT_MODES}"
            )

        self.collect_mode = collect_mode
        self._enabled = True
        self._num_steps = num_steps
        shape = (num_steps, multiplicity, num_atoms, 3)

        # Vanilla trajectory storage (pure network predictions)
        if collect_mode in (COLLECT_MODE_VANILLA, COLLECT_MODE_BOTH):
            self.vanilla_denoised_traj = torch.zeros(shape, dtype=dtype, device=device)
            self.vanilla_noised_traj = torch.zeros(shape, dtype=dtype, device=device)
        else:
            self.vanilla_denoised_traj = None
            self.vanilla_noised_traj = None

        # Guided trajectory storage (after guidance + resampling)
        if collect_mode in (COLLECT_MODE_GUIDED, COLLECT_MODE_BOTH):
            self.guided_denoised_traj = torch.zeros(shape, dtype=dtype, device=device)
            self.guided_noised_traj = torch.zeros(shape, dtype=dtype, device=device)
        else:
            self.guided_denoised_traj = None
            self.guided_noised_traj = None

        # Legacy attributes for backward compatibility
        # These point to guided trajectory (matches final CIF)
        self.denoised_traj = self.guided_denoised_traj
        self.noised_traj = self.guided_noised_traj

    def on_step(
        self,
        step_idx: int,
        noised_coords: Tensor,
        denoised_coords: Tensor,
    ) -> None:
        """Legacy callback - delegates to on_step_vanilla for backward compatibility.

        .. deprecated::
            Use on_step_vanilla() and on_step_guided() instead.

        Parameters
        ----------
        step_idx : int
            Current step index (0-indexed, 0 to num_steps-1)
        noised_coords : Tensor
            Noised atom coordinates at this step
        denoised_coords : Tensor
            Denoised (predicted) atom coordinates at this step
        """
        # Legacy behavior: save to vanilla (before guidance)
        self.on_step_vanilla(step_idx, noised_coords, denoised_coords)

    def on_step_vanilla(
        self,
        step_idx: int,
        noised_coords: Tensor,
        denoised_coords: Tensor,
    ) -> None:
        """Callback for vanilla trajectory (network prediction, before guidance).

        Call this immediately after network forward, before any guidance updates
        or FK resampling. This captures the pure network predictions.

        Parameters
        ----------
        step_idx : int
            Current step index (0-indexed, 0 to num_steps-1)
        noised_coords : Tensor
            Noised atom coordinates at this step, shape (multiplicity, num_atoms, 3)
        denoised_coords : Tensor
            Denoised (predicted) atom coordinates at this step, shape (multiplicity, num_atoms, 3)
        """
        if not self._enabled or not (0 <= step_idx < self._num_steps):
            return
        if self.vanilla_denoised_traj is not None:
            self.vanilla_denoised_traj[step_idx] = denoised_coords.detach().cpu()
            self.vanilla_noised_traj[step_idx] = noised_coords.detach().cpu()

    def on_step_guided(
        self,
        step_idx: int,
        noised_coords: Tensor,
        denoised_coords: Tensor,
    ) -> None:
        """Callback for guided trajectory (after guidance + resampling).

        Call this after guidance updates and FK resampling are applied.
        This captures coordinates that match the final CIF output.

        Parameters
        ----------
        step_idx : int
            Current step index (0-indexed, 0 to num_steps-1)
        noised_coords : Tensor
            Noised atom coordinates after resampling, shape (multiplicity, num_atoms, 3)
        denoised_coords : Tensor
            Denoised coordinates after guidance + resampling, shape (multiplicity, num_atoms, 3)
        """
        if not self._enabled or not (0 <= step_idx < self._num_steps):
            return
        if self.guided_denoised_traj is not None:
            # After FK resampling, coords may have fewer samples than
            # the storage tensor (which was sized for pre-resampling).
            # Pad with the last sample to fill the remaining slots.
            storage_m = self.guided_denoised_traj.shape[1]
            input_m = denoised_coords.shape[0]
            denoised_cpu = denoised_coords.detach().cpu()
            noised_cpu = noised_coords.detach().cpu()
            if input_m < storage_m:
                pad = storage_m - input_m
                denoised_cpu = torch.cat([denoised_cpu, denoised_cpu[-1:].expand(pad, -1, -1)], dim=0)
                noised_cpu = torch.cat([noised_cpu, noised_cpu[-1:].expand(pad, -1, -1)], dim=0)
            elif input_m > storage_m:
                denoised_cpu = denoised_cpu[:storage_m]
                noised_cpu = noised_cpu[:storage_m]
            self.guided_denoised_traj[step_idx] = denoised_cpu
            self.guided_noised_traj[step_idx] = noised_cpu

    def get_results(self) -> dict[str, Tensor]:
        """Return collected trajectories.

        Returns
        -------
        dict[str, Tensor]
            Dictionary with keys based on collect_mode:
            - 'vanilla_denoised_traj', 'vanilla_noised_traj': If vanilla collected
            - 'guided_denoised_traj', 'guided_noised_traj': If guided collected
            - 'denoised_traj', 'noised_traj': Legacy keys (alias to guided)
        """
        result = {}

        # Vanilla trajectory (pure network predictions)
        if self.vanilla_denoised_traj is not None:
            result["vanilla_denoised_traj"] = self.vanilla_denoised_traj
            result["vanilla_noised_traj"] = self.vanilla_noised_traj

        # Guided trajectory (after guidance + resampling)
        if self.guided_denoised_traj is not None:
            result["guided_denoised_traj"] = self.guided_denoised_traj
            result["guided_noised_traj"] = self.guided_noised_traj
            # Legacy keys for backward compatibility
            result["denoised_traj"] = self.guided_denoised_traj
            result["noised_traj"] = self.guided_noised_traj

        return result

    def disable(self) -> None:
        """Disable trajectory collection.

        Subsequent calls to on_step() will be ignored.
        """
        self._enabled = False

    def enable(self) -> None:
        """Enable trajectory collection.

        Calls to on_step() will collect data again.
        """
        self._enabled = True

    @property
    def enabled(self) -> bool:
        """Check if collection is enabled."""
        return self._enabled


def create_collector(
    num_steps: int,
    multiplicity: int,
    num_atoms: int,
    collect_mode: str = COLLECT_MODE_BOTH,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
) -> TrajectoryCollector:
    """Factory function to create a TrajectoryCollector.

    This is the recommended way to create a collector, as it provides
    a clean interface that can be imported from the trajectory module.

    Parameters
    ----------
    num_steps : int
        Number of diffusion sampling steps
    multiplicity : int
        Number of parallel samples
    num_atoms : int
        Number of atoms in the structure (padded)
    collect_mode : str
        Collection mode:
        - "vanilla": Network prediction only (pure predictions)
        - "guided": After guidance + resampling (matches final CIF)
        - "both": Both trajectories (default)
    dtype : torch.dtype
        Data type for storage tensors
    device : str
        Device for storage ('cpu' recommended)

    Returns
    -------
    TrajectoryCollector
        Configured collector instance ready for use in diffusion sampling

    Example
    -------
    >>> from boltz.model.modules.trajectory import create_collector
    >>> collector = create_collector(
    ...     num_steps=200,
    ...     multiplicity=1,
    ...     num_atoms=atom_mask.shape[-1],
    ...     collect_mode="both",
    ... )
    """
    return TrajectoryCollector(
        num_steps=num_steps,
        multiplicity=multiplicity,
        num_atoms=num_atoms,
        collect_mode=collect_mode,
        dtype=dtype,
        device=device,
    )
