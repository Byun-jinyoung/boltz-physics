"""Force Field Gradient Logging for FK-Steering debugging.

This module provides unified logging utilities for analyzing per-potential gradients
and guidance update distributions during diffusion sampling.

Components:
    - GradientLogger: CSV logger for step-wise gradient magnitudes
    - log_potential_gradients: Per-potential gradient statistics (console)
    - log_kt_verification: Phase 6 kT normalization verification (console)
    - log_guidance_distribution: Guidance distribution analysis (console)
    - log_per_pair_capping_diagnostics: Newton's 3rd Law verification (console)
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


# =============================================================================
# GradientLogger: CSV-based step-wise gradient logging
# =============================================================================

class GradientLogger:
    """Logger for tracking gradient magnitudes during diffusion.

    Logs the following at each diffusion step:
    1. Score model update magnitude
    2. Each steering potential's gradient magnitude (raw and weighted)
    3. Total steering effect

    Usage:
        logger = GradientLogger(output_path="gradient_log.csv")
        logger.log_step(step_idx, sigma, score_update_norm, steering_dict)
        logger.save()
    """

    def __init__(self, output_path: Optional[str] = None):
        """
        Initialize gradient logger.

        Args:
            output_path: Path to save CSV log (None for no CSV output)
        """
        self.output_path = output_path
        self.records: List[Dict] = []

    def log_step(
        self,
        step_idx: int,
        sigma: float,
        score_update_norm: float,
        steering_gradients: Dict[str, Dict[str, float]],
        guidance_update_norm: float = 0.0,
        **extra_fields,
    ):
        """
        Log gradient magnitudes for a single step.

        Args:
            step_idx: Diffusion step index
            sigma: Current sigma value
            score_update_norm: Norm of score model's coordinate update
            steering_gradients: Dict of {potential_name: {"raw": norm, "weighted": norm}}
            guidance_update_norm: Total guidance update norm
            **extra_fields: Additional fields to include in the record
                (e.g., alpha, dx_eff, clamping_ratio, eff_max_step)
        """
        record = {
            "step": step_idx,
            "sigma": sigma,
            "score_update_norm": score_update_norm,
            "guidance_update_norm": guidance_update_norm,
        }

        # Add per-potential gradients
        for name, grads in steering_gradients.items():
            record[f"{name}_raw"] = grads.get("raw", 0.0)
            record[f"{name}_weighted"] = grads.get("weighted", 0.0)

        # Calculate ratios
        if score_update_norm > 1e-10:
            record["steering_to_score_ratio"] = guidance_update_norm / score_update_norm
        else:
            record["steering_to_score_ratio"] = 0.0

        # Add extra verification fields (alpha, dx_eff, clamping, etc.)
        record.update(extra_fields)

        self.records.append(record)

    def save(self):
        """Save logs to CSV file."""
        if not self.output_path or not self.records:
            return

        output_path = Path(self.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Get all field names
        fieldnames = list(self.records[0].keys())
        for record in self.records:
            for key in record.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)

        print(f"\n[GRAD LOG] Saved {len(self.records)} records to {output_path}")

    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.records:
            return {}

        # Convert to numpy for easier analysis
        score_norms = np.array([r["score_update_norm"] for r in self.records])
        steering_norms = np.array([r["guidance_update_norm"] for r in self.records])
        ratios = np.array([r["steering_to_score_ratio"] for r in self.records])

        return {
            "n_steps": len(self.records),
            "score_update": {
                "mean": float(np.mean(score_norms)),
                "max": float(np.max(score_norms)),
                "min": float(np.min(score_norms)),
            },
            "steering_update": {
                "mean": float(np.mean(steering_norms)),
                "max": float(np.max(steering_norms)),
                "min": float(np.min(steering_norms)),
            },
            "ratio": {
                "mean": float(np.mean(ratios)),
                "max": float(np.max(ratios)),
                "min": float(np.min(ratios)),
            },
        }

    def print_summary(self):
        """Print summary statistics to console."""
        summary = self.get_summary()
        if not summary:
            return
        print(f"\n[GRAD LOG] Summary ({summary['n_steps']} steps):")
        print(f"  Score update:    mean={summary['score_update']['mean']:.4f}, max={summary['score_update']['max']:.4f}")
        print(f"  Steering update: mean={summary['steering_update']['mean']:.4f}, max={summary['steering_update']['max']:.4f}")
        print(f"  Ratio (steer/score): mean={summary['ratio']['mean']:.4f}")


# =============================================================================
# Console logging utilities
# =============================================================================


def format_atom_info(idx: int, atom_info: Optional[Dict]) -> str:
    """Format atom information for display.

    Args:
        idx: Atom index.
        atom_info: Dictionary with chain_ids, residue_indices,
                   residue_names, atom_names.

    Returns:
        "A:GLU45:OE1" or "atom_123" if info unavailable.
    """
    if atom_info is None:
        return f"atom_{idx}"

    chain_ids = atom_info.get('chain_ids')
    res_indices = atom_info.get('residue_indices')
    res_names = atom_info.get('residue_names')
    atom_names = atom_info.get('atom_names')

    if chain_ids and idx < len(chain_ids):
        chain = chain_ids[idx]
        res_idx = res_indices[idx].item() if res_indices is not None else "?"
        res_name = res_names[res_idx] if res_names and isinstance(res_idx, int) and res_idx < len(res_names) else "?"
        atom_name = atom_names[idx] if atom_names else "?"
        return f"{chain}:{res_name}{res_idx}:{atom_name}"

    return f"atom_{idx}"


def extract_atom_info(potentials: List) -> Optional[Dict]:
    """Extract atom_info from any potential with _feature_cache.

    Args:
        potentials: List of potential objects.

    Returns:
        Dictionary with chain_ids, residue_indices, residue_names, atom_names,
        or None if no potential has _feature_cache.
    """
    for potential in potentials:
        if hasattr(potential, '_feature_cache') and potential._feature_cache:
            cache = potential._feature_cache
            if cache.get("chain_ids") is not None:
                return {
                    'chain_ids': cache.get("chain_ids"),
                    'residue_indices': cache.get("residue_indices"),
                    'residue_names': cache.get("residue_names"),
                    'atom_names': cache.get("atom_names"),
                }
    return None


def log_potential_gradients(
    potential_gradients: Dict[str, torch.Tensor],
    atom_info: Optional[Dict],
    step_idx: int,
    num_steps: int,
    sigma: float,
) -> None:
    """Log per-potential gradient statistics.

    Args:
        potential_gradients: Dict mapping potential name to gradient tensor.
        atom_info: Atom information dict (optional).
        step_idx: Current step index (0-based).
        num_steps: Total number of steps.
        sigma: Current noise level [Å].
    """
    print(f"\n[Potential Gradient Analysis] Step {step_idx}/{num_steps}, σ={sigma:.2f}Å")
    print(f"{'Potential':<22} | {'||∇E|| mean':>12} | {'||∇E|| max':>12} | {'atoms':>6}")
    print("-" * 60)

    for pot_name, grad in potential_gradients.items():
        grad_norms = torch.norm(grad, dim=-1).view(-1)
        g_mean = grad_norms.mean().item()
        g_max = grad_norms.max().item()
        n_atoms = grad_norms.numel()
        print(f"{pot_name:<22} | {g_mean:>12.4f} | {g_max:>12.4f} | {n_atoms:>6}")

    # Top-5 atoms per potential
    print(f"\nTop-5 atoms by ||∇E|| per potential:")
    for pot_name, grad in potential_gradients.items():
        grad_norms = torch.norm(grad, dim=-1).view(-1)
        top_k = min(5, grad_norms.numel())
        top_vals, top_idxs = torch.topk(grad_norms, top_k)

        atoms_list = []
        for val, idx in zip(top_vals, top_idxs):
            idx_int = idx.item()
            atom_str = format_atom_info(idx_int, atom_info)
            atoms_list.append(f"{atom_str}({val.item():.2f})")
        print(f"  {pot_name}: {', '.join(atoms_list)}")


def log_kt_verification(
    potential_gradients: Dict[str, torch.Tensor],
    guidance_update: torch.Tensor,
    atom_coords_denoised: torch.Tensor,
    atom_coords_noisy: torch.Tensor,
    ratio_target: float,
    kT: float,
) -> None:
    """Log Phase 6 kT normalization verification.

    Args:
        potential_gradients: Dict mapping potential name to gradient tensor.
        guidance_update: Guidance update tensor, shape (..., n_atoms, 3) [Å].
        atom_coords_denoised: Denoised coordinates, shape (..., n_atoms, 3) [Å].
        atom_coords_noisy: Noisy coordinates, shape (..., n_atoms, 3) [Å].
        ratio_target: Phase 6 ratio target parameter.
        kT: Thermal energy [kcal/mol].
    """
    raw_disp = torch.norm(atom_coords_denoised - atom_coords_noisy, dim=-1)
    D_mean_log = torch.clamp(raw_disp, max=1.0).mean().item()

    total_grad_mean = sum(
        torch.norm(g, dim=-1).mean().item() for g in potential_gradients.values()
    ) / len(potential_gradients)

    expected_ratio = D_mean_log * total_grad_mean / (ratio_target * kT)

    gu_norms = torch.norm(guidance_update, dim=-1).view(-1)
    disp_norms = torch.clamp(raw_disp.view(-1), min=1e-10)
    actual_ratio = (gu_norms / disp_norms).mean().item()

    error_pct = abs(actual_ratio - expected_ratio) / expected_ratio * 100 if expected_ratio > 1e-10 else 0
    status = "OK" if error_pct < 20 else "WARNING"

    print(f"\n[kT Normalization Verification]")
    print(f"  expected = D_mean({D_mean_log:.4f}) × ||∇E||_mean({total_grad_mean:.4f}) / (r({ratio_target}) × kT({kT})) = {expected_ratio:.4f}")
    print(f"  actual   = ||guidance|| / ||Δx|| = {actual_ratio:.4f}")
    print(f"  error    = {error_pct:.1f}% ({status})")


def log_guidance_distribution(
    guidance_update: torch.Tensor,
    atom_info: Optional[Dict],
    step_idx: int,
) -> None:
    """Log guidance_update distribution analysis (Phase F).

    Args:
        guidance_update: Guidance update tensor, shape (..., n_atoms, 3) [Å].
        atom_info: Atom information dict (optional).
        step_idx: Current step index.
    """
    # Ensure 3D tensor
    gu = guidance_update
    if gu.dim() == 2:
        gu = gu.unsqueeze(0)

    # Per-atom update magnitude
    update_norms = torch.norm(gu, dim=-1).view(-1)
    n_atoms_gu = update_norms.numel()

    if n_atoms_gu == 0:
        return

    gu_mean = update_norms.mean().item()
    gu_std = update_norms.std().item()
    gu_max = update_norms.max().item()
    gu_min = update_norms.min().item()

    # Percentiles
    sorted_gu, _ = torch.sort(update_norms)
    p50 = sorted_gu[int(n_atoms_gu * 0.50)].item()
    p90 = sorted_gu[int(n_atoms_gu * 0.90)].item()
    p95 = sorted_gu[int(n_atoms_gu * 0.95)].item()
    p99 = sorted_gu[min(int(n_atoms_gu * 0.99), n_atoms_gu - 1)].item()

    # Max/Mean ratio
    max_mean_ratio = gu_max / gu_mean if gu_mean > 1e-8 else float('inf')

    # Outlier count
    n_outlier_5x = (update_norms > gu_mean * 5).sum().item()
    n_outlier_10x = (update_norms > gu_mean * 10).sum().item()

    print(f"\n[Phase F] guidance_update 분포 (step={step_idx}):")
    print(f"  n_atoms={n_atoms_gu}, mean={gu_mean:.4e}Å, std={gu_std:.4e}Å")
    print(f"  min={gu_min:.4e}Å, max={gu_max:.4e}Å, max/mean={max_mean_ratio:.1f}x")
    print(f"  percentiles: p50={p50:.4e}, p90={p90:.4e}, p95={p95:.4e}, p99={p99:.4e}")
    print(f"  outliers: >5x_mean={n_outlier_5x}, >10x_mean={n_outlier_10x}")

    # Top-5 outlier atoms
    if n_outlier_5x > 0:
        top_k = min(5, n_atoms_gu)
        top_gu_values, top_gu_indices = torch.topk(update_norms, top_k)

        print(f"  Top-{top_k} atoms by guidance_update magnitude:")
        for rank, (val, idx) in enumerate(zip(top_gu_values, top_gu_indices)):
            idx_int = idx.item()
            ratio_gu = val.item() / gu_mean if gu_mean > 1e-8 else float('inf')
            atom_info_str = format_atom_info(idx_int, atom_info)
            print(f"    {rank+1}. {atom_info_str:25s} update={val.item():.4e}Å, ratio_to_mean={ratio_gu:.1f}x")


def log_per_pair_capping_diagnostics(
    potential_name: str,
    grad_value: torch.Tensor,
    grad_capped: torch.Tensor,
    dEnergy: Optional[torch.Tensor],
    scale_per_pair: torch.Tensor,
    threshold: float,
    n_atoms_per_pair: int,
) -> None:
    """Log comprehensive per-pair gradient capping diagnostics.

    This function provides detailed analysis for verifying Phase 6.2 per-pair
    capping implementation, including dEnergy effect and Newton's 3rd Law.

    Args:
        potential_name: Name of the potential (e.g., "NMRDistancePotential").
        grad_value: Original gradient, shape (n_atoms_per_pair, n_pairs, 3).
        grad_capped: Capped gradient, same shape as grad_value.
        dEnergy: Energy derivative per pair, shape (n_pairs,) or None.
        scale_per_pair: Scale factor per pair, shape (n_pairs,).
        threshold: Capping threshold value.
        n_atoms_per_pair: Number of atoms per interaction (2, 3, or 4).
    """
    n_pairs = grad_value.shape[1]
    body_type = {2: "2-body", 3: "3-body", 4: "4-body"}.get(n_atoms_per_pair, f"{n_atoms_per_pair}-body")

    print(f"\n{'═' * 75}")
    print(f"[Per-Pair Capping Diagnostics] {potential_name} ({body_type})")
    print(f"{'═' * 75}")

    # 1. GRAD_VALUE ANALYSIS
    print(f"\n1. GRAD_VALUE ANALYSIS")
    print(f"{'─' * 75}")
    grad_norms = torch.norm(grad_value, dim=-1)  # (n_atoms_per_pair, n_pairs)
    grad_norms_flat = grad_norms.view(-1)

    g_min = grad_norms_flat.min().item()
    g_max = grad_norms_flat.max().item()
    g_mean = grad_norms_flat.mean().item()

    print(f"  ||grad_value|| per atom:")
    print(f"    range: [{g_min:.4f}, {g_max:.4f}]")
    print(f"    mean:  {g_mean:.4f}")

    # Check if unit vectors (distance potential)
    is_unit_vector = abs(g_mean - 1.0) < 0.01 and abs(g_max - 1.0) < 0.05
    if is_unit_vector:
        print(f"  Verdict: ✓ Unit vectors confirmed (Distance potential)")
    else:
        print(f"  Verdict: Non-unit vectors (Angle/Dihedral potential)")

    # 2. dENERGY EFFECT VERIFICATION
    print(f"\n2. dENERGY EFFECT VERIFICATION")
    print(f"{'─' * 75}")

    if dEnergy is not None:
        dE_abs = dEnergy.abs()
        dE_min = dE_abs.min().item()
        dE_max = dE_abs.max().item()
        dE_mean = dE_abs.mean().item()

        print(f"  |dEnergy| statistics:")
        print(f"    range: [{dE_min:.2f}, {dE_max:.2f}]")
        print(f"    mean:  {dE_mean:.2f}")

        # Effective norm calculation
        effective_norms = dE_abs.unsqueeze(0) * grad_norms  # (n_atoms_per_pair, n_pairs)
        max_effective = effective_norms.max(dim=0).values  # (n_pairs,)
        max_grad_only = grad_norms.max(dim=0).values  # (n_pairs,)

        n_capped_with_dE = (max_effective > threshold).sum().item()
        n_capped_without_dE = (max_grad_only > threshold).sum().item()

        print(f"\n  Comparison (why dEnergy matters):")
        print(f"    WITHOUT dEnergy: max_norm = max(||grad||) = {max_grad_only.max().item():.2f}")
        print(f"      → {n_capped_without_dE}/{n_pairs} would be capped (θ={threshold})")
        print(f"    WITH dEnergy:    max_eff  = max(|dE|×||g||) = {max_effective.max().item():.2f}")
        print(f"      → {n_capped_with_dE}/{n_pairs} pairs capped")

        if is_unit_vector and n_capped_without_dE == 0 and n_capped_with_dE > 0:
            print(f"\n  Verdict: ✓ dEnergy enables proper capping for distance potentials")
        elif n_capped_with_dE > 0:
            print(f"\n  Verdict: ✓ dEnergy effective norm applied")
        else:
            print(f"\n  Verdict: No capping needed (all below threshold)")
    else:
        print(f"  dEnergy: None (using ||grad_value|| only)")
        max_grad_only = grad_norms.max(dim=0).values
        n_capped = (max_grad_only > threshold).sum().item()
        print(f"  Capped pairs: {n_capped}/{n_pairs}")

    # 3. CAPPING STATISTICS
    print(f"\n3. CAPPING STATISTICS")
    print(f"{'─' * 75}")

    n_capped = (scale_per_pair < 1.0).sum().item()
    print(f"  Total pairs: {n_pairs}")
    print(f"  Capped pairs: {n_capped} ({100*n_capped/n_pairs:.1f}%)")

    print(f"\n  Scale factor distribution:")
    s_min = scale_per_pair.min().item()
    s_max = scale_per_pair.max().item()
    s_mean = scale_per_pair.mean().item()
    print(f"    min:  {s_min:.4f}   (strongest compression)")
    print(f"    max:  {s_max:.4f}   (no compression)")
    print(f"    mean: {s_mean:.4f}")

    # Percentiles for capped pairs only
    if n_capped > 0:
        capped_scales = scale_per_pair[scale_per_pair < 1.0]
        sorted_scales, _ = torch.sort(capped_scales)
        n_c = len(sorted_scales)
        p50 = sorted_scales[int(n_c * 0.50)].item() if n_c > 0 else 1.0
        p10 = sorted_scales[int(n_c * 0.10)].item() if n_c > 0 else 1.0
        print(f"\n  Capped pairs scale percentiles:")
        print(f"    p10={p10:.4f}, p50={p50:.4f}")

    # 4. NEWTON'S 3RD LAW VERIFICATION
    print(f"\n4. NEWTON'S 3RD LAW VERIFICATION")
    print(f"{'─' * 75}")

    _verify_newton_third_law(
        grad_value=grad_value,
        grad_capped=grad_capped,
        n_atoms_per_pair=n_atoms_per_pair,
        body_type=body_type,
    )

    print(f"\n{'═' * 75}\n")


def _verify_newton_third_law(
    grad_value: torch.Tensor,
    grad_capped: torch.Tensor,
    n_atoms_per_pair: int,
    body_type: str,
    tolerance: float = 1e-6,
) -> None:
    """Verify Newton's 3rd Law preservation after per-pair capping.

    For each interaction pair/triplet/quadruplet, the sum of gradients
    must be zero: Σᵢ ∇Eᵢ = 0.

    Args:
        grad_value: Original gradient, shape (n_atoms_per_pair, n_pairs, 3).
        grad_capped: Capped gradient, same shape.
        n_atoms_per_pair: 2, 3, or 4.
        body_type: "2-body", "3-body", or "4-body".
        tolerance: Numerical tolerance for zero check.
    """
    formula = {
        2: "∇Eᵢ + ∇Eⱼ = 0",
        3: "∇Eᵢ + ∇Eⱼ + ∇Eₖ = 0",
        4: "∇Eᵢ + ∇Eⱼ + ∇Eₖ + ∇Eₗ = 0",
    }.get(n_atoms_per_pair, "Σ ∇Eᵢ = 0")

    print(f"  Formula: {formula}")

    # Gradient magnitude per atom position (for asymmetry analysis)
    if n_atoms_per_pair >= 3:
        print(f"\n  Gradient magnitude asymmetry (expected for {body_type}):")
        grad_norms = torch.norm(grad_value, dim=-1)  # (n_atoms_per_pair, n_pairs)
        for i in range(n_atoms_per_pair):
            pos_name = ["i (end)", "j (center)", "k (end)", "l (end)"][i] if n_atoms_per_pair <= 4 else f"atom_{i}"
            mean_norm = grad_norms[i].mean().item()
            print(f"    Atom {pos_name}: mean ||∇E|| = {mean_norm:.4f}")

    # Vector sum check (before capping)
    sum_before = grad_value.sum(dim=0)  # (n_pairs, 3)
    sum_before_norms = torch.norm(sum_before, dim=-1)  # (n_pairs,)
    mean_before = sum_before_norms.mean().item()
    max_before = sum_before_norms.max().item()

    # Vector sum check (after capping)
    sum_after = grad_capped.sum(dim=0)  # (n_pairs, 3)
    sum_after_norms = torch.norm(sum_after, dim=-1)  # (n_pairs,)
    mean_after = sum_after_norms.mean().item()
    max_after = sum_after_norms.max().item()

    print(f"\n  Vector sum check:")
    print(f"    Before capping: ||Σ grad||: mean={mean_before:.2e}, max={max_before:.2e}")
    print(f"    After capping:  ||Σ grad||: mean={mean_after:.2e}, max={max_after:.2e}")

    # PASS/FAIL verdict
    if max_after < tolerance:
        print(f"\n  Verdict: ✓ PASS (all < {tolerance:.0e} threshold)")
    else:
        print(f"\n  Verdict: ⚠ WARNING (max={max_after:.2e} > {tolerance:.0e})")

    # Ratio preservation check
    print(f"\n  Ratio preservation within pair:")
    grad_norms_before = torch.norm(grad_value, dim=-1)  # (n_atoms_per_pair, n_pairs)
    grad_norms_after = torch.norm(grad_capped, dim=-1)

    # Pick a sample pair for demonstration
    sample_idx = 0
    before_norms = grad_norms_before[:, sample_idx].tolist()
    after_norms = grad_norms_after[:, sample_idx].tolist()

    # Normalize ratios
    before_max = max(before_norms) if max(before_norms) > 1e-10 else 1.0
    after_max = max(after_norms) if max(after_norms) > 1e-10 else 1.0
    before_ratio = [f"{n/before_max:.2f}" for n in before_norms]
    after_ratio = [f"{n/after_max:.2f}" for n in after_norms]

    print(f"    Sample pair[0]:")
    print(f"      Before: norms=[{', '.join(f'{n:.4f}' for n in before_norms)}] → ratio=[{', '.join(before_ratio)}]")
    print(f"      After:  norms=[{', '.join(f'{n:.4f}' for n in after_norms)}] → ratio=[{', '.join(after_ratio)}]")

    if before_ratio == after_ratio:
        print(f"    Verdict: ✓ Ratio preserved")
