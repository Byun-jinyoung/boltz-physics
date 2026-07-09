"""FK FF-based Guidance Scaling Pipeline.

Integrates sigma-weighted guidance scaling into a single interface.
Reference:
    - docs/plans/fk_steering_potential_scaling/15_GUIDANCE_SCALING_MODULARIZATION.md
    - docs/plans/fk_steering_potential_scaling/16-1_H5_CSKIP_GUIDANCE_IMPLEMENTATION.md
"""

from typing import Optional, Tuple

import torch

from .config import GuidanceConfig
from .sigma_weighting import (
    SigmaGuidance,
    SigmaGuidanceResult,
    create_sigma_weight_strategy,
)


class GuidanceScalingPipeline:
    """FK FF-based Guidance Scaling Pipeline.

    Sigma Weighting (H6):
        x_guided = x_denoised - α(σ) · ∇E / kT
        where α(σ) = γ' · σ · c_skip(σ)
    """

    def __init__(self, config: Optional[GuidanceConfig] = None):
        """Initialize pipeline with config (defaults if None)."""
        self.config = config if config is not None else GuidanceConfig.default()

        # Statistics Accumulator (for summary logging)
        self._stats = {
            "alpha_values": [],
            "max_disp_raw_values": [],
            "max_disp_clamped_values": [],
            "n_clamped_total": 0,
            "n_steps_logged": 0,
            "n_nan_detected": 0,
        }

        strategy = create_sigma_weight_strategy(
            strategy_type=self.config.sigma_weight_strategy,
            lambda_guidance=self.config.lambda_guidance,
            sigma_data=self.config.sigma_data,
            sigma_ref=self.config.sigma_ref,
            sigma_threshold=self.config.sigma_threshold,
        )
        self.sigma_guidance = SigmaGuidance(
            strategy=strategy,
            kT=self.config.kT,
            max_step=self.config.max_displacement,
            sigma_data=self.config.sigma_data,
        )

    def apply_sigma_guidance(
        self,
        coords_denoised: torch.Tensor,
        gradient_E: torch.Tensor,
        sigma: float,
    ) -> Tuple[torch.Tensor, SigmaGuidanceResult]:
        """Apply sigma-based guidance.

        Args:
            coords_denoised: Denoised coordinates (..., n_atoms, 3) [Å].
            gradient_E: Total energy gradient (..., n_atoms, 3) [kcal/mol/Å].
            sigma: Current noise level [Å].

        Returns:
            Tuple of (guidance_update, SigmaGuidanceResult).
        """
        x_guided, result = self.sigma_guidance.apply(
            coords_denoised, gradient_E, sigma
        )
        guidance_update = coords_denoised - x_guided
        return guidance_update, result

    def log_sigma_guidance(
        self,
        result: SigmaGuidanceResult,
        step_idx: int,
        sigma: float,
    ) -> None:
        """Log sigma guidance statistics and accumulate for summary."""
        has_nan = (
            result.alpha != result.alpha or
            result.max_disp_raw != result.max_disp_raw or
            result.max_disp_clamped != result.max_disp_clamped
        )
        nan_flag = " [NaN!]" if has_nan else ""

        dx_eff = result.alpha / sigma if sigma > 1e-10 else 0.0

        sigma_ratio = max(1.0, sigma / self.config.sigma_data)
        eff_max_step = self.config.max_displacement * sigma_ratio

        print(
            f"  [σ-GUID] step={step_idx}: "
            f"σ={sigma:.2f}Å, α={result.alpha:.6f}, "
            f"Δx_eff={dx_eff:.6f}, "
            f"disp_raw={result.max_disp_raw:.4f}Å, "
            f"disp_clamp={result.max_disp_clamped:.4f}Å, "
            f"eff_max={eff_max_step:.2f}Å, "
            f"clamped={result.n_atoms_clamped} ({result.clamping_ratio*100:.1f}%)"
            f"{nan_flag}"
        )

        self._stats["alpha_values"].append(result.alpha)
        self._stats["max_disp_raw_values"].append(result.max_disp_raw)
        self._stats["max_disp_clamped_values"].append(result.max_disp_clamped)
        self._stats["n_clamped_total"] += result.n_atoms_clamped
        self._stats["n_steps_logged"] += 1
        if has_nan:
            self._stats["n_nan_detected"] += 1

    def print_header(self, ratio_target: float) -> None:
        """Print configuration header at step 0."""
        header = self.config.get_header_string(ratio_target)
        print(f"\n{header}")
        strategy = self.sigma_guidance.strategy
        print(f"  Strategy object: {strategy.name}")
        print(f"  γ = {strategy.gamma:.6f}, σ_data = {strategy.sigma_data}")
        test_sigmas = [16.0, 1.6, 0.16]
        for s in test_sigmas:
            a = strategy.compute_alpha(s).item()
            dx = a / s
            print(f"  σ={s:>6.2f}: α={a:.6f}, Δx_eff={dx:.6f}")
        print()

    def log_summary(self) -> None:
        """Print summary statistics at the end of diffusion sampling."""
        n_steps = self._stats["n_steps_logged"]
        if n_steps == 0:
            print("[σ-GUID Summary] No steps logged")
            return

        alpha_values = self._stats["alpha_values"]
        disp_raw_values = self._stats["max_disp_raw_values"]
        disp_clamp_values = self._stats["max_disp_clamped_values"]

        alpha_mean = sum(alpha_values) / len(alpha_values)
        alpha_min = min(alpha_values)
        alpha_max = max(alpha_values)

        disp_raw_max = max(disp_raw_values)
        disp_clamp_max = max(disp_clamp_values)

        n_nan = self._stats["n_nan_detected"]
        n_clamped = self._stats["n_clamped_total"]

        lines = [
            "=" * 60,
            "[σ-GUID Summary] Sigma Weighting Statistics",
            f"  Strategy: {self.config.sigma_weight_strategy}",
            f"  Lambda:   {self.config.lambda_guidance}",
            f"  Steps logged: {n_steps}",
            "",
            f"  Alpha (α):",
            f"    mean = {alpha_mean:.6f}",
            f"    min  = {alpha_min:.6f}",
            f"    max  = {alpha_max:.6f}",
            "",
            f"  Displacement:",
            f"    max_raw    = {disp_raw_max:.4f} Å",
            f"    max_clamp  = {disp_clamp_max:.4f} Å",
            f"    n_clamped  = {n_clamped} atoms (total)",
            "",
            f"  Stability:",
            f"    NaN detected = {n_nan} steps",
            "=" * 60,
        ]
        print("\n".join(lines))

    def __repr__(self) -> str:
        return (
            f"GuidanceScalingPipeline(\n"
            f"  sigma_guidance={self.sigma_guidance},\n"
            f"  strategy={self.config.sigma_weight_strategy},\n"
            f"  lambda={self.config.lambda_guidance},\n"
            f")"
        )
