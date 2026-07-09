"""
DFIRE Potential Module for Boltz FK Steering

Two variants available:
- DFIREGaussianSpline: Nadaraya-Watson kernel (best accuracy, TM corr: -0.503)
- DFIREPotentialTorch: Catmull-Rom cubic spline (3x faster, TM corr: -0.416)

Gradient Computation:
  Uses ANALYTICAL gradients (no autograd required) - works in inference_mode.

  Gaussian Spline Energy:
    E(r) = Σ(E_k × w_k) / Σ(w_k)
    where w_k = exp(-0.5 × ((r - μ_k)/σ_k)²)

  Analytical Gradient (quotient rule):
    dE/dr = (d_num/dr - E × d_den/dr) / den
    where dw_k/dr = w_k × (-(r - μ_k) / σ_k²)

  Per-atom gradient via chain rule:
    ∂E/∂coords_i = Σ_j dE/dr_ij × ∂r_ij/∂coords_i
"""

from .dfire_potential import DFIREPotential
from .catmullrom import DFIREPotentialTorch
from .gaussian_spline import DFIREGaussianSpline
from .atom_type_mapper import DFIREAtomTypeMapper, extract_atom_types_from_feats

__all__ = [
    'DFIREPotential',
    'DFIREPotentialTorch',
    'DFIREGaussianSpline',
    'DFIREAtomTypeMapper',
    'extract_atom_types_from_feats',
]
