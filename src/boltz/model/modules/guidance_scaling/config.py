"""FK FF-based Guidance Scaling Configuration.

Reference:
    - docs/plans/fk_steering_potential_scaling/15_GUIDANCE_SCALING_MODULARIZATION.md
    - docs/plans/fk_steering_potential_scaling/16-1_H5_CSKIP_GUIDANCE_IMPLEMENTATION.md
"""

from dataclasses import dataclass
from typing import Literal


SigmaWeightStrategyType = Literal["H6", "cskip_linear"]


@dataclass
class GuidanceConfig:
    """Configuration for FK FF-based guidance scaling pipeline.

    Uses H6 sigma-based guidance weighting:
        x_guided = x_denoised - α(σ) · ∇E / kT
        α(σ) = γ' · σ · c_skip(σ)

    Attributes:
        enable_sigma_weighting: Always True (sigma-based guidance).
        sigma_weight_strategy: Strategy type. Only H6 (cskip_linear) supported.
        lambda_guidance: Overall guidance strength [0.1, 2.0].
        sigma_data: EDM sigma_data parameter [Å]. Default 16.0 for Boltz-2.
        sigma_ref: Unused, kept for factory compatibility.
        sigma_threshold: Unused, kept for factory compatibility.
        max_displacement: Maximum per-atom displacement / max_step for sigma weighting [Å].
        kT: Thermal energy at 300K [kcal/mol].
    """

    enable_sigma_weighting: bool = True
    sigma_weight_strategy: SigmaWeightStrategyType = "H6"
    lambda_guidance: float = 0.5
    sigma_data: float = 16.0
    sigma_ref: float = 1.0
    sigma_threshold: float = 10.0

    max_displacement: float = 5.0  # [Å] - used as max_step for sigma weighting
    kT: float = 0.593  # [kcal/mol] at 300K

    def __post_init__(self):
        """Validate configuration parameters."""
        assert self.lambda_guidance > 0, f"lambda_guidance must be positive, got {self.lambda_guidance}"
        assert self.sigma_data > 0, f"sigma_data must be positive, got {self.sigma_data}"
        assert self.max_displacement > 0, f"max_displacement must be positive, got {self.max_displacement}"
        assert self.kT > 0, f"kT must be positive, got {self.kT}"

    def get_header_string(self, ratio_target: float) -> str:
        """Generate header string for logging."""
        lines = [
            "=" * 80,
            "[FK-Steering] Sigma-based Guidance (H6)",
            f"  Formula: x_guided = x_denoised - α(σ) · ∇E / kT",
            f"  Strategy: {self.sigma_weight_strategy}",
            f"",
            f"  Parameters:",
            f"    lambda_guidance = {self.lambda_guidance}",
            f"    sigma_data = {self.sigma_data} Å",
            f"    kT = {self.kT:.3f} kcal/mol",
            f"    max_step = {self.max_displacement} Å",
            "=" * 80,
        ]
        return "\n".join(lines)

    @classmethod
    def default(cls) -> "GuidanceConfig":
        """Create default configuration with H6 sigma weighting."""
        return cls()
