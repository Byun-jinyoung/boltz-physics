#!/usr/bin/env python3
"""
DFIRE Potential for Boltz FK Steering
Wrapper class that integrates DFIRE engines with Boltz Potential interface
"""

import torch
from typing import Dict, Optional
from pathlib import Path

from boltz.model.potentials.potentials import DistancePotential, ParameterSchedule

# Import DFIRE engines
from .catmullrom import DFIREPotentialTorch
from .gaussian_spline import DFIREGaussianSpline


class DFIREPotential(DistancePotential):
    """
    DFIRE Statistical Potential for FK Steering.
    
    Integrates DFIRE energy calculation with Boltz's potential interface.
    Supports two variants:
    - gaussian: DFIREGaussianSpline (Nadaraya-Watson, best accuracy)
    - catmullrom: DFIREPotentialTorch (Cubic spline, faster)
    
    Example usage in get_potentials():
        DFIREPotential(
            lib_path="/path/to/2A10dfire40_gaussian.pt",
            variant="gaussian",
            parameters={
                "guidance_interval": 5,
                "guidance_weight": PiecewiseStepFunction(
                    thresholds=[0.4],
                    values=[0.0, 0.15]  # Late-stage activation
                ),
            }
        )
    """
    
    def __init__(
        self,
        lib_path: str,
        variant: str = "gaussian",  # "gaussian" | "catmullrom"
        parameters: Optional[Dict] = None,
        debug_enabled: bool = False,
        device: str = "cpu",
    ):
        """
        Initialize DFIRE potential.
        
        Args:
            lib_path: Path to DFIRE library file (.pt for gaussian, .lib for catmullrom)
            variant: "gaussian" (accurate) or "catmullrom" (fast)
            parameters: Boltz potential parameters (guidance_weight, etc.)
            debug_enabled: Enable debug logging
            device: torch device
        """
        # Note: upstream DistancePotential doesn't accept debug_enabled
        # so we only pass parameters to super()
        super().__init__(parameters=parameters)
        
        self.lib_path = lib_path
        self.variant = variant
        self.device = device
        self.debug_enabled = debug_enabled  # Store locally instead
        self._engines = {}  # Per-device engine cache: {device_str: engine}
    
    def _log_debug(self, message: str):
        """Print debug message if debug_enabled is True."""
        if self.debug_enabled:
            print(f"[DFIRE] {message}")

    def _load_engine(self, device: str = None):
        """
        Lazy load DFIRE engine with per-device caching.
        
        Args:
            device: Override device (auto-detected from coords if None)
            
        Returns:
            Cached engine for the specified device
        """
        target_device = device or self.device
        
        # Return cached engine if exists for this device
        if target_device in self._engines:
            return self._engines[target_device]
            
        path = Path(self.lib_path)
        if not path.exists():
            raise FileNotFoundError(f"DFIRE library not found: {self.lib_path}")
        
        if self.variant == "gaussian":
            if not self.lib_path.endswith('.pt'):
                raise ValueError("Gaussian variant requires .pt file")
            engine = DFIREGaussianSpline.load_from_pt(self.lib_path, target_device)
        elif self.variant == "catmullrom":
            if self.lib_path.endswith('.lib'):
                engine = DFIREPotentialTorch.load_from_lib(self.lib_path, target_device)
            else:
                raise ValueError("CatmullRom variant requires .lib file")
        else:
            raise ValueError(f"Unknown variant: {self.variant}. Use 'gaussian' or 'catmullrom'")
        
        # Cache engine for this device
        self._engines[target_device] = engine
        print(f"[DFIRE] Potential loaded: variant={self.variant}, device={target_device}")
        
        return engine

    def compute_args(self, feats, parameters):
        """Not used — DFIREPotential overrides compute() directly."""
        return None, None, None

    def compute_function(self, value, *args, compute_derivative=False):
        """Not used — DFIREPotential overrides compute() directly."""
        raise NotImplementedError

    def _is_active(self, parameters: Optional[Dict]) -> bool:
        """Check diffusion progress against optional activation threshold."""
        if not parameters:
            return True

        threshold = parameters.get("activation_threshold", None)
        step_idx = parameters.get("step_idx", None)
        total_steps = parameters.get("total_steps", None)

        if threshold is None or step_idx is None or total_steps is None:
            return True

        denom = max(int(total_steps) - 1, 1)
        progress = float(step_idx) / float(denom)
        return progress >= float(threshold)

    def _extract_atom_chain_ids(self, feats: Dict, n_atoms: int, device: str) -> torch.Tensor:
        """Decode atom-level chain ids from token-level asym_id features."""
        atom_to_token = feats.get("atom_to_token")
        asym_id = feats.get("asym_id")
        if atom_to_token is None or asym_id is None:
            raise ValueError("feats must contain atom_to_token and asym_id for interface DFIRE mode")

        if atom_to_token.dim() > 2:
            atom_to_token = atom_to_token.squeeze(0)
        if asym_id.dim() > 1:
            asym_id = asym_id.squeeze(0)

        atom_to_token = atom_to_token[:n_atoms].to(device=device)
        token_indices = atom_to_token.argmax(dim=-1).to(dtype=torch.long)
        return asym_id.to(device=device, dtype=torch.long).index_select(0, token_indices)

    def _build_pair_mask(
        self,
        chain_ids: torch.Tensor,
        mode: str,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build upper-triangle pair mask for total/interface/gbind modes."""
        if mode == "total":
            return None

        if mode not in {"interface", "gbind"}:
            raise ValueError(f"Unknown DFIRE mode: {mode}")

        n_atoms = int(chain_ids.shape[0])
        triu_indices = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
        i_idx = triu_indices[0]
        j_idx = triu_indices[1]
        return chain_ids[i_idx] != chain_ids[j_idx]

    def _apply_mode_transform(self, energy: torch.Tensor, parameters: Optional[Dict]) -> torch.Tensor:
        """Apply optional Gbind affine transform: BE = w * G + b."""
        if not parameters:
            return energy
        if parameters.get("mode", "total") != "gbind":
            return energy

        weight = float(parameters.get("gbind_weight", 1.0))
        bias = float(parameters.get("gbind_bias", 0.0))
        return (weight * energy) + bias

    def _get_mode_weight_bias(self, parameters: Optional[Dict]) -> tuple[str, float, float]:
        """Return DFIRE mode and affine params."""
        if not parameters:
            return "total", 1.0, 0.0
        mode = parameters.get("mode", "total")
        weight = float(parameters.get("gbind_weight", 1.0))
        bias = float(parameters.get("gbind_bias", 0.0))
        return mode, weight, bias
    
    def compute(self, coords, feats, parameters):
        """
        Compute DFIRE energy.

        Override base compute() because DFIRE has its own pair computation logic.

        Args:
            coords: [B, N, 3] or [N, 3] atomic coordinates
            feats: Boltz feature dictionary
            parameters: Computed parameters from schedule

        Returns:
            energy: scalar tensor
        """
        if not self._is_active(parameters):
            if coords.dim() == 3:
                return torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
            return torch.tensor(0.0, device=coords.device, dtype=coords.dtype)

        device = str(coords.device)
        engine = self._load_engine(device=device)
        batched = coords.dim() == 3
        coords_batch = coords if batched else coords.unsqueeze(0)

        # Extract atom types from feats using the mapper
        from .atom_type_mapper import extract_atom_types_from_feats

        try:
            atom_types, valid_mask = extract_atom_types_from_feats(
                feats,
                engine.type_index,
                device=device
            )

            n_atoms = len(atom_types)
            N_valid = valid_mask.sum().item()
            if N_valid == 0:
                if batched:
                    return torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
                return torch.tensor(0.0, device=coords.device, dtype=coords.dtype)

            valid_atom_types = atom_types[valid_mask]
            mode, _, _ = self._get_mode_weight_bias(parameters)
            atom_chain_ids = self._extract_atom_chain_ids(feats, n_atoms, device=device)
            valid_chain_ids = atom_chain_ids[valid_mask]

        except Exception as e:
            if self.debug_enabled:
                self._log_debug(f"DFIRE atom type extraction failed: {e}")
            if batched:
                return torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
            return torch.tensor(0.0, device=coords.device, dtype=coords.dtype)

        energies = []
        for b in range(coords_batch.shape[0]):
            coords_2d = coords_batch[b]
            if coords_2d.shape[0] > n_atoms:
                coords_2d = coords_2d[:n_atoms]

            valid_coords = coords_2d[valid_mask]
            pair_mask = self._build_pair_mask(
                valid_chain_ids, mode=mode, device=valid_coords.device
            )

            if hasattr(engine, "calculate_energy_vectorized"):
                try:
                    raw_energy, info = engine.calculate_energy_vectorized(
                        valid_coords,
                        valid_atom_types,
                        debug_grad=(self.debug_enabled and b == 0),
                        pair_mask=pair_mask,
                    )
                except TypeError:
                    raw_energy, info = engine.calculate_energy_vectorized(
                        valid_coords,
                        valid_atom_types,
                        pair_mask=pair_mask,
                    )
            else:
                raw_energy, info = engine.calculate_energy(
                    valid_coords, valid_atom_types, pair_mask=pair_mask
                )

            energy = self._apply_mode_transform(raw_energy, parameters)
            energies.append(energy)

            if self.debug_enabled and b == 0:
                self._log_debug(
                    f"DFIRE mode={mode}: raw={info['total_energy']:.4f}, "
                    f"final={energy.item():.4f}, contacts={info['contacts_scored']}, "
                    f"valid_atoms={N_valid}/{n_atoms}"
                )

        stacked = torch.stack(energies, dim=0)
        return stacked if batched else stacked[0]
    
    def compute_gradient(self, coords, feats, parameters):
        """
        Compute DFIRE energy gradient using ANALYTICAL gradients.

        No autograd needed - works in inference_mode!
        Uses Gaussian spline's calculate_energy_and_gradient() method.
        """
        if not self._is_active(parameters):
            return torch.zeros_like(coords)

        device = str(coords.device)
        engine = self._load_engine(device=device)
        batched = coords.dim() == 3
        coords_batch = coords if batched else coords.unsqueeze(0)

        # Extract atom types from feats
        from .atom_type_mapper import extract_atom_types_from_feats

        try:
            atom_types, valid_mask = extract_atom_types_from_feats(
                feats,
                engine.type_index,
                device=device
            )

            n_atoms = len(atom_types)
            N_valid = valid_mask.sum().item()
            if N_valid == 0:
                return torch.zeros_like(coords)

            valid_atom_types = atom_types[valid_mask]
            mode, gbind_weight, _ = self._get_mode_weight_bias(parameters)
            atom_chain_ids = self._extract_atom_chain_ids(feats, n_atoms, device=device)
            valid_chain_ids = atom_chain_ids[valid_mask]

        except Exception as e:
            if self.debug_enabled:
                self._log_debug(f"[GRAD] Atom type extraction failed: {e}")
            return torch.zeros_like(coords)

        if not hasattr(engine, "calculate_energy_and_gradient"):
            if self.debug_enabled:
                self._log_debug("[GRAD] WARNING: Engine lacks analytical gradient, returning zeros")
            return torch.zeros_like(coords)

        batch_grads = []
        for b in range(coords_batch.shape[0]):
            coords_2d = coords_batch[b]
            if coords_2d.shape[0] > n_atoms:
                coords_2d = coords_2d[:n_atoms]

            valid_coords = coords_2d[valid_mask]
            pair_mask = self._build_pair_mask(
                valid_chain_ids, mode=mode, device=valid_coords.device
            )

            energy, valid_grad, info = engine.calculate_energy_and_gradient(
                valid_coords, valid_atom_types, pair_mask=pair_mask
            )

            if mode == "gbind":
                valid_grad = valid_grad * gbind_weight

            grad_2d = torch.zeros(n_atoms, 3, device=device, dtype=coords.dtype)
            grad_2d[valid_mask] = valid_grad

            if grad_2d.shape[0] < coords_batch.shape[1]:
                padded_grad = torch.zeros(
                    coords_batch.shape[1], 3, device=device, dtype=coords.dtype
                )
                padded_grad[: grad_2d.shape[0]] = grad_2d
                grad_2d = padded_grad

            batch_grads.append(grad_2d)

            if self.debug_enabled and b == 0:
                final_energy = self._apply_mode_transform(energy, parameters)
                self._log_debug(
                    f"[GRAD] mode={mode}: rawE={energy.item():.4f}, finalE={final_energy.item():.4f}, "
                    f"grad_norm={valid_grad.norm().item():.6f}, contacts={info['contacts_scored']}"
                )

        grad = torch.stack(batch_grads, dim=0)
        if not batched:
            grad = grad[0]

        # Apply gradient protection
        raw_grad_norm = grad.norm().item()
        try:
            from boltz.model.potentials.utils.gradient_protection import GradientProtection
            grad = GradientProtection.replace_nan_inf(grad)
            max_norm = float(parameters.get("grad_max_norm", 100.0)) if parameters else 100.0
            if max_norm > 0.0:
                grad = GradientProtection.clamp_global_norm(grad, max_norm=max_norm)
        except ImportError:
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

        if self.debug_enabled:
            final_grad_norm = grad.norm().item()
            self._log_debug(f"[GRAD] Raw norm: {raw_grad_norm:.6f} -> Final norm: {final_grad_norm:.6f}")
            self._log_debug(f"[GRAD] Non-zero elements: {(grad.abs() > 1e-10).sum().item()}/{grad.numel()}")
            self._log_debug(f"[GRAD] ===== compute_gradient END =====")

        return grad
    
    def get_type(self) -> str:
        """DFIRE is a statistical/knowledge-based potential (long-range)."""
        return 'other'  # Could also be 'statistical' if we add that category
