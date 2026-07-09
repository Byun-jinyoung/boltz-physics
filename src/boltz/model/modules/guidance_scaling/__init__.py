"""FK FF-based Guidance Scaling Module.

Modular components for FK (Forward Kinematics) FF (Force Field)-based guidance scaling:

- config: Scaling parameters configuration
- pipeline: Integrated pipeline combining all components
- sigma_weighting: H6 (CSkipLinear) sigma-dependent guidance weighting
"""

from .config import GuidanceConfig
from .pipeline import GuidanceScalingPipeline

from .sigma_weighting import (
    SigmaWeightStrategy,
    CSkipLinearStrategy,
    create_sigma_weight_strategy,
    SigmaGuidance,
    SigmaGuidanceResult,
    compute_cskip,
)


__all__ = [
    "GuidanceConfig",
    "GuidanceScalingPipeline",
    "SigmaWeightStrategy",
    "CSkipLinearStrategy",
    "create_sigma_weight_strategy",
    "SigmaGuidance",
    "SigmaGuidanceResult",
    "compute_cskip",
]
