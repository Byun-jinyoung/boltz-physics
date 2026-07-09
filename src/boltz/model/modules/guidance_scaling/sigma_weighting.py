"""Sigma-dependent Guidance Weighting.

Implements H6 (CSkipLinear) σ-based guidance weighting for FK-steering.

Formula:
    α(σ) = γ' · σ · c_skip(σ) = γ' · σ · σ_data² / (σ² + σ_data²)

Key property:
    Δx_effective ∝ α/σ = γ'·c_skip → constant at low σ (no α-collapse)

Reference: docs/plans/fk_steering_potential_scaling/16_DISPLACEMENT_SCALE_ANALYSIS.md
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Tuple, Union

import torch


# =============================================================================
# Enums and Type Aliases
# =============================================================================

StrategyTypeStr = Literal["H6", "cskip_linear"]


# =============================================================================
# Abstract Base Class
# =============================================================================

class SigmaWeightStrategy(ABC):
    """Abstract base class for sigma-dependent guidance weighting.

    All strategies compute a weighting factor α(σ) that modulates guidance strength
    based on the current noise level σ.

    The guided coordinates are computed as:
        x_guided = x_denoised - α(σ) · ∇E(x) / kT
    """

    @abstractmethod
    def compute_alpha(self, sigma: Union[float, torch.Tensor]) -> torch.Tensor:
        """Compute guidance weight alpha given noise level sigma.

        Args:
            sigma: Current noise level [Å], scalar or tensor shape () or (batch,)

        Returns:
            alpha: Guidance weight, same shape as sigma input.
                   For most strategies, alpha ∈ [0, ∞) with higher values
                   meaning stronger guidance.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name for logging and identification."""
        pass

    @property
    def is_bounded(self) -> bool:
        """Whether the strategy produces bounded alpha values.

        Returns:
            True if alpha is bounded for all sigma > 0, False otherwise.
        """
        return False

    def _ensure_tensor(self, sigma: Union[float, torch.Tensor]) -> torch.Tensor:
        """Convert sigma to tensor if necessary."""
        if isinstance(sigma, (int, float)):
            return torch.tensor(sigma, dtype=torch.float32)
        return sigma


class CSkipLinearStrategy(SigmaWeightStrategy):
    """H6: c_skip-based weighting with σ¹ term (Linear Decay).

    Modified version of H5 that uses σ instead of σ² for the sigma-dependent term.
    This prevents α(σ) from collapsing too aggressively at low σ, maintaining
    meaningful guidance during the refinement phase.

    Formula:
        α(σ) = γ' · σ · c_skip(σ) = γ' · σ · σ_data² / (σ² + σ_data²)

    vs H5:
        α(σ) = γ  · σ² · c_skip(σ) = γ  · σ² · σ_data² / (σ² + σ_data²)

    Key difference:
        - H5: Δx_effective ∝ α/σ = γ·σ·c_skip → vanishes at low σ
        - H6: Δx_effective ∝ α/σ = γ'·c_skip → constant at low σ

    Behavior:
        - α → 0 as σ → 0 (still decays, but linearly instead of quadratically)
        - α = γ'·σ_data·0.5 when σ = σ_data
        - α → γ'·σ_data as σ → ∞ (bounded)

    Gamma conversion (γ' from λ):
        To match H5's α value at σ=σ_data:
            γ'·σ_data·0.5 = γ·σ_data²·0.5
            γ' = γ·σ_data = λ/σ_data
    """

    def __init__(
        self,
        lambda_guidance: float = 0.5,
        sigma_data: float = 16.0,
        gamma: float = None,
    ):
        """Initialize CSkipLinearStrategy.

        Args:
            lambda_guidance: Guidance strength parameter.
                If gamma is not provided, gamma = lambda_guidance / sigma_data
                (matches H5's α at σ=σ_data).
            sigma_data: EDM sigma_data parameter [Å]. Default 16.0 for Boltz-2.
            gamma: Direct guidance coefficient [1/Å]. If None, computed from
                lambda_guidance.
        """
        self.sigma_data = sigma_data
        if gamma is None:
            # γ' = λ / σ_data so that at σ=σ_data: α = γ'·σ_data·0.5 = λ·0.5
            # This matches H5's value at σ=σ_data for backward compatibility
            self.gamma = lambda_guidance / sigma_data
        else:
            self.gamma = gamma
        self.lambda_guidance = lambda_guidance

    def compute_alpha(self, sigma: Union[float, torch.Tensor]) -> torch.Tensor:
        """Compute α(σ) = γ' · σ · c_skip(σ).

        Linear decay version: replaces σ² with σ for sustained guidance at low σ.
        """
        sigma_t = self._ensure_tensor(sigma)
        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma_t ** 2
        c_skip = sigma_data_sq / (sigma_sq + sigma_data_sq)
        return self.gamma * sigma_t * c_skip

    @property
    def name(self) -> str:
        return f"H6_CSkipLinear(γ={self.gamma:.6f}, σ_data={self.sigma_data})"

    @property
    def is_bounded(self) -> bool:
        # α = γ'·σ·c_skip = γ'·σ·σ_data²/(σ²+σ_data²)
        # As σ→∞: α → γ'·σ_data²/σ → 0 (actually decreasing, not bounded at max)
        # But maximum occurs near σ=σ_data: α_max ≈ γ'·σ_data·0.5
        # Overall: bounded above
        return True


# =============================================================================
# Factory Function
# =============================================================================

def create_sigma_weight_strategy(
    strategy_type: StrategyTypeStr = "H6",
    lambda_guidance: float = 0.5,
    sigma_data: float = 16.0,
    gamma: float = None,
    **kwargs,
) -> SigmaWeightStrategy:
    """Create sigma weighting strategy.

    Args:
        strategy_type: "H6" or "cskip_linear".
        lambda_guidance: Guidance strength [0.1, 2.0].
        sigma_data: EDM sigma_data [Å]. Default 16.0 for Boltz-2.
        gamma: Guidance coefficient. If None, computed from lambda_guidance.

    Returns:
        CSkipLinearStrategy instance.
    """
    st = strategy_type.upper() if strategy_type.startswith("H") else strategy_type.lower()

    if st in ("H6", "cskip_linear"):
        return CSkipLinearStrategy(lambda_guidance, sigma_data, gamma)
    else:
        raise ValueError(f"Unknown strategy type: {strategy_type}. Valid: ['H6', 'cskip_linear']")


# =============================================================================
# Sigma-Based Guidance Class
# =============================================================================

@dataclass
class SigmaGuidanceResult:
    """Result container for sigma-based guidance computation.

    Attributes:
        x_guided: Guided coordinates after applying energy gradient.
        alpha: The computed guidance weight α(σ).
        max_disp_raw: Maximum raw displacement before clamping.
        max_disp_clamped: Maximum displacement after clamping.
        n_atoms_clamped: Number of atoms that were clamped.
        clamping_ratio: Fraction of atoms that were clamped.
    """
    x_guided: torch.Tensor
    alpha: float
    max_disp_raw: float
    max_disp_clamped: float
    n_atoms_clamped: int
    clamping_ratio: float


class SigmaGuidance:
    """Sigma-dependent guidance in x-space (denoised coordinate space).

    This class applies energy-based guidance using σ-dependent weighting:
        x_guided = x_denoised - α(σ) · ∇E(x) / kT

    Unlike displacement-based gw, this approach:
    1. Does NOT depend on x_noisy (only uses x_denoised)
    2. Automatically suppresses guidance at high σ
    3. Avoids the O(σ) displacement explosion problem

    Reference: 16_DISPLACEMENT_SCALE_ANALYSIS.md Section 8.2
    """

    def __init__(
        self,
        strategy: SigmaWeightStrategy,
        kT: float = 0.593,
        max_step: float = 0.1,
        epsilon: float = 1e-8,
        sigma_data: float = 16.0,
    ):
        """Initialize SigmaGuidance.

        Args:
            strategy: Sigma weighting strategy (H1-H5).
            kT: Thermal energy [kcal/mol]. Default 0.593 at 300K.
            max_step: Base maximum per-atom displacement [Å]. Safety cap at low σ.
            epsilon: Small value for numerical stability.
            sigma_data: Reference sigma for adaptive clamping [Å]. At σ > sigma_data,
                max_step scales linearly with σ/sigma_data.
        """
        self.strategy = strategy
        self.kT = kT
        self.max_step = max_step
        self.epsilon = epsilon
        self.sigma_data = sigma_data

    def apply(
        self,
        x_denoised: torch.Tensor,
        gradient_E: torch.Tensor,
        sigma: float,
    ) -> Tuple[torch.Tensor, SigmaGuidanceResult]:
        """Apply sigma-weighted guidance to denoised coordinates.

        Args:
            x_denoised: Denoised coordinates (..., n_atoms, 3) [Å].
            gradient_E: Energy gradient (..., n_atoms, 3) [kcal/mol/Å].
            sigma: Current noise level [Å].

        Returns:
            Tuple of (x_guided, result) where:
            - x_guided: Guided coordinates (..., n_atoms, 3) [Å]
            - result: SigmaGuidanceResult with debugging info
        """
        # Compute α(σ)
        sigma_tensor = torch.tensor(sigma, device=x_denoised.device, dtype=x_denoised.dtype)
        alpha = self.strategy.compute_alpha(sigma_tensor)
        alpha_scalar = alpha.item()

        # Raw displacement: α · ∇E / kT
        # Units: [1] · [kcal/mol/Å] / [kcal/mol] = [1/Å]
        # We want [Å], so the formula naturally gives the right units
        raw_displacement = (alpha_scalar / self.kT) * gradient_E

        # Compute norms for scaling
        disp_norm = raw_displacement.norm(dim=-1)  # (..., n_atoms)
        max_disp_raw = disp_norm.max().item()

        # Adaptive max_step: relax clamping at high σ
        # At σ > sigma_data: effective_max_step = max_step * (σ / sigma_data)
        # At σ ≤ sigma_data: effective_max_step = max_step (unchanged)
        # This allows larger corrections when structure is far from final
        sigma_ratio = max(1.0, sigma / self.sigma_data)
        effective_max_step = self.max_step * sigma_ratio

        # Global scaling: apply uniform scale to ALL atoms (preserves Newton's 3rd Law)
        # Unlike per-atom clamping which can violate action-reaction symmetry,
        # global scaling ensures that bonded atom pairs receive the same scale factor.
        if max_disp_raw > effective_max_step:
            global_scale = effective_max_step / (max_disp_raw + self.epsilon)
            displacement = raw_displacement * global_scale
            was_scaled = True
        else:
            displacement = raw_displacement
            was_scaled = False

        # Statistics (for global scaling, all atoms are scaled uniformly or none)
        total_atoms = disp_norm.numel()
        n_atoms_clamped = total_atoms if was_scaled else 0
        clamping_ratio = 1.0 if was_scaled else 0.0
        max_disp_clamped = displacement.norm(dim=-1).max().item()

        # Apply guidance (subtract because we're doing gradient descent on energy)
        x_guided = x_denoised - displacement

        result = SigmaGuidanceResult(
            x_guided=x_guided,
            alpha=alpha_scalar,
            max_disp_raw=max_disp_raw,
            max_disp_clamped=max_disp_clamped,
            n_atoms_clamped=n_atoms_clamped,
            clamping_ratio=clamping_ratio,
        )

        return x_guided, result

    def get_log_string(self, sigma: float, result: SigmaGuidanceResult) -> str:
        """Generate log string for current step.

        Args:
            sigma: Current noise level [Å].
            result: Result from apply().

        Returns:
            Formatted log string.
        """
        return (
            f"[σ-Guidance] {self.strategy.name}: "
            f"σ={sigma:.2f}Å, α={result.alpha:.6f}, "
            f"max_disp={result.max_disp_clamped:.4f}Å, "
            f"clamped={result.clamping_ratio*100:.1f}%"
        )


# =============================================================================
# Convenience Functions
# =============================================================================

def compute_cskip(sigma: Union[float, torch.Tensor], sigma_data: float = 16.0) -> torch.Tensor:
    """Compute EDM c_skip coefficient.

    c_skip(σ) = σ_data² / (σ² + σ_data²)

    This is the coefficient that determines how much of the noisy input
    is "skipped" to the output in the EDM denoiser formula.

    Args:
        sigma: Noise level [Å].
        sigma_data: EDM sigma_data parameter [Å].

    Returns:
        c_skip value in range (0, 1].
    """
    if isinstance(sigma, (int, float)):
        sigma = torch.tensor(sigma, dtype=torch.float32)
    sigma_data_sq = sigma_data ** 2
    return sigma_data_sq / (sigma ** 2 + sigma_data_sq)


