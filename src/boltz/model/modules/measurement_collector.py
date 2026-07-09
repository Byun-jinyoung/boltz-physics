"""
Measurement collector for score and gradient behavior analysis.

This module provides tools for collecting empirical measurements during
diffusion sampling to answer theoretical open questions about score and
gradient magnitude scaling with noise level σ.

Theory reference: docs/plans/fk_steering_potential_scaling/01_THEORETICAL_BACKGROUND.md
Measurement plan: docs/plans/fk_steering_potential_scaling/02_EMPIRICAL_MEASUREMENTS.md
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch


class ScoreGradientMeasurementCollector:
    """
    Collects score and gradient measurements during diffusion sampling.

    Purpose: Answer Open Questions from theoretical framework
    - Q1: Score magnitude behavior ||s(σ)||
    - Q2: Gradient magnitude behavior ||∇E(σ)/kT|| per potential
    - Q3: Ratio behavior ratio(σ) = ||∇E/kT|| / ||s||

    Theory:
    - Score: s = (x_0_pred - x_t) / t_hat² [Å⁻¹]
    - Gradient: ∇E / kT [Å⁻¹] (Boltzmann normalization)
    - Ratio: ||∇E/kT|| / ||s|| [dimensionless]
    """

    def __init__(self, output_dir: Path, structure_id: str):
        """
        Initialize measurement collector.

        Args:
            output_dir: Directory to save measurements
            structure_id: Identifier for the structure being sampled
        """
        self.measurements: List[Dict] = []
        self.output_dir = Path(output_dir)
        self.structure_id = structure_id

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def record_step(
        self,
        step_idx: int,
        sigma: float,
        t_hat: float,
        gamma: float,
        score: torch.Tensor,
        gradients: Dict[str, torch.Tensor],
    ):
        """
        Record measurements for one diffusion step.

        Args:
            step_idx: Diffusion step index
            sigma: Noise level σ [Å]
            t_hat: Augmented noise level σ(1+γ) [Å]
            gamma: Gamma parameter (0.0 or 0.8)
            score: Score tensor s = (x_0_pred - x_t) / t_hat² [Å⁻¹]
                   Shape: [batch, n_atoms, 3]
            gradients: Dict mapping potential_type -> gradient tensor
                      Each gradient: ∇E/kT [Å⁻¹]
                      Shape: [batch, n_atoms, 3]

        Theory reference:
        - Score definition: 01_THEORETICAL_BACKGROUND.md Line 75, 87
        - Gradient definition: 01_THEORETICAL_BACKGROUND.md Line 128-129
        - Ratio definition: 01_THEORETICAL_BACKGROUND.md Line 145
        """
        # Compute score magnitude (per-atom mean for size-independence)
        # ||s|| [Å⁻¹]
        score_mag = torch.norm(score, dim=-1).mean().item()

        # Compute gradient magnitudes and ratios per potential type
        gradient_data = {}
        for pot_type, grad in gradients.items():
            # ||∇E/kT|| [Å⁻¹]
            grad_mag = torch.norm(grad, dim=-1).mean().item()

            # ratio = ||∇E/kT|| / ||s|| [dimensionless]
            ratio = grad_mag / score_mag if score_mag > 0 else 0.0

            gradient_data[pot_type] = {
                "magnitude": grad_mag,  # [Å⁻¹]
                "ratio": ratio          # dimensionless
            }

        # Record step data
        self.measurements.append({
            "step_idx": step_idx,
            "sigma": sigma,              # [Å]
            "t_hat": t_hat,              # [Å]
            "gamma": gamma,              # 0.0 or 0.8
            "score_magnitude": score_mag,  # [Å⁻¹]
            "gradients": gradient_data
        })

    def export_json(self, filename: Optional[str] = None) -> Path:
        """
        Export measurements to JSON file.

        Args:
            filename: Optional custom filename. Defaults to {structure_id}_measurements.json

        Returns:
            Path to exported JSON file
        """
        if filename is None:
            filename = f"{self.structure_id}_measurements.json"

        output_file = self.output_dir / filename

        # Export measurements with metadata
        data = {
            "structure_id": self.structure_id,
            "num_steps": len(self.measurements),
            "measurements": self.measurements
        }

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

        return output_file

    def get_summary_statistics(self) -> Dict:
        """
        Compute summary statistics for collected measurements.

        Returns:
            Dictionary with statistical summaries:
            - Score: mean, std, min, max
            - Gradients (per type): mean, std, min, max
            - Ratios (per type): mean, std, CV
        """
        if not self.measurements:
            return {}

        # Collect score magnitudes
        score_mags = [m["score_magnitude"] for m in self.measurements]

        # Collect gradient data per potential type
        potential_types = self.measurements[0]["gradients"].keys()

        summary = {
            "score": {
                "mean": sum(score_mags) / len(score_mags),
                "std": torch.tensor(score_mags).std().item(),
                "min": min(score_mags),
                "max": max(score_mags)
            },
            "gradients": {}
        }

        for pot_type in potential_types:
            grad_mags = [m["gradients"][pot_type]["magnitude"] for m in self.measurements]
            ratios = [m["gradients"][pot_type]["ratio"] for m in self.measurements]

            ratio_mean = sum(ratios) / len(ratios)
            ratio_std = torch.tensor(ratios).std().item()
            ratio_cv = ratio_std / ratio_mean if ratio_mean > 0 else 0.0

            summary["gradients"][pot_type] = {
                "magnitude": {
                    "mean": sum(grad_mags) / len(grad_mags),
                    "std": torch.tensor(grad_mags).std().item(),
                    "min": min(grad_mags),
                    "max": max(grad_mags)
                },
                "ratio": {
                    "mean": ratio_mean,
                    "std": ratio_std,
                    "cv": ratio_cv  # Coefficient of variation
                }
            }

        return summary
