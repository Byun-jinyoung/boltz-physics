"""
Amber force field base classes.

This module provides the abstract base class for all Amber potentials.
"""

from abc import ABC


class AmberPotential(ABC):
    """
    Abstract base class for Amber force field potentials.

    This mixin-style ABC provides common functionality for all Amber potentials:
    - Parameter initialization for per-pair gradient capping
    - Common potential type identification ('bonded')
    - Steering debug logging

    Design Notes:
    - Does NOT inherit from Potential to avoid diamond inheritance
    - Gradient capping is handled by Potential._apply_per_pair_gradient_cap()
      which uses per_pair_threshold, per_pair_alpha, per_pair_max_cap attributes
    - Works with any n_atoms_per_constraint (2 for bonds, 3 for angles, 4 for dihedrals)

    Usage:
        class AmberBondPotential(AmberPotential, HarmonicPotential, DistancePotential):
            def __init__(self, ...):
                super().__init__(parameters, debug_enabled)
                self._init_amber_params(threshold=200.0, max_cap=200.0, alpha=12.0, max_grad_norm=1000.0)
    """

    def _init_amber_params(
        self,
        threshold: float,
        max_cap: float,
        alpha: float,
        max_grad_norm: float,
    ) -> None:
        """Initialize Amber-specific parameters.

        These parameters are used by Potential._apply_per_pair_gradient_cap()
        for per-pair gradient capping.

        Args:
            threshold: Per-pair gradient capping threshold
            max_cap: Maximum gradient cap value
            alpha: Log compression alpha parameter
            max_grad_norm: Maximum gradient norm for per-atom capping
        """
        self.per_pair_threshold = threshold
        self.per_pair_max_cap = max_cap
        self.per_pair_alpha = alpha
        self.max_gradient_norm = max_grad_norm
        self._config_logged = False  # Track if config has been logged
        self._steering_call_count = 0  # Track steering calls for debugging

    def _log_config(self, message: str) -> None:
        """Log configuration message (only when debug_enabled)."""
        if hasattr(self, 'debug_enabled') and self.debug_enabled:
            print(f"[{self.__class__.__name__}] {message}")

    def _mark_config_logged(self) -> None:
        """Mark that configuration has been logged."""
        self._config_logged = True

    def _log_steering_debug(
        self,
        energy_value: float,
        grad_norm: float,
        n_constraints: int,
        step_info: str = ""
    ) -> None:
        """Log steering debug information.

        Args:
            energy_value: Total energy value
            grad_norm: Gradient norm
            n_constraints: Number of constraints
            step_info: Optional step information string
        """
        if not hasattr(self, 'debug_enabled') or not self.debug_enabled:
            return

        self._steering_call_count += 1
        prefix = f"[{self.__class__.__name__} STEER]"

        # Only log every N calls to avoid spam, or always log if grad is zero
        should_log = (self._steering_call_count <= 3 or
                      self._steering_call_count % 50 == 0 or
                      grad_norm < 1e-10)

        if should_log:
            print(f"{prefix} call #{self._steering_call_count}: "
                  f"E={energy_value:.4f}, |∇E|={grad_norm:.6f}, "
                  f"constraints={n_constraints} {step_info}")

            if grad_norm < 1e-10:
                print(f"{prefix} WARNING: Zero gradient detected!")

    def _log_gradient_details(
        self,
        grad_tensor,
        name: str = "gradient"
    ) -> None:
        """Log detailed gradient statistics.

        Args:
            grad_tensor: The gradient tensor to analyze
            name: Name for logging
        """
        if not hasattr(self, 'debug_enabled') or not self.debug_enabled:
            return

        import torch

        prefix = f"[{self.__class__.__name__} GRAD]"
        norm = grad_tensor.norm().item()
        non_zero = (grad_tensor.abs() > 1e-10).sum().item()
        total = grad_tensor.numel()
        nan_count = torch.isnan(grad_tensor).sum().item()
        inf_count = torch.isinf(grad_tensor).sum().item()

        print(f"{prefix} {name}: norm={norm:.6f}, "
              f"non-zero={non_zero}/{total}, "
              f"NaN={nan_count}, Inf={inf_count}")

        if norm > 0:
            print(f"{prefix} {name} range: [{grad_tensor.min().item():.6f}, {grad_tensor.max().item():.6f}]")
