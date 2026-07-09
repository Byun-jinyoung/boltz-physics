# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang

from __future__ import annotations

from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from einops import rearrange
from torch import nn
from torch.nn import Module

import boltz.model.layers.initialize as init
import os

from boltz.data import const


# ---------------------------------------------------------------------------
# Unmatched-source mode selector (env var BOLTZ_INPAINT_UNMATCHED_MODE).
#
# Values:
#   "com_carry"           — §6.7 legacy: matched-anchor COM init at step 0 +
#                            previous-Boltz-coords carry at step >=1.
#   "free" (default)      — Stage 1 main-only: unmatched atoms get NO explicit
#                            mean injection (pure σ-schedule diffusion). step 0
#                            uses init_sigma·randn (default), no COM bias.
#
# Read once at sample()-entry to avoid per-step env lookup overhead.
# ---------------------------------------------------------------------------
_VALID_UNMATCHED_MODES = {"com_carry", "free"}


def _read_stage2_config() -> dict | None:
    """Read BOLTZ_INPAINT_STAGE2 env var. Disabled by default.

    Format: comma-separated key=value pairs. Recognised keys:
      target=protein|ligand_unmatched|unified (required when set)
      window=<int>           (default 2, used by 'protein' and 'unified')
      sigma_start=<float>    (default 1.5)
      steps=<int>            (default 25)
      cutoff=<float>         (default 4.0, used by 'ligand_unmatched' and 'unified')
      region_mode=0|1        (default 0, used by 'protein' and 'unified')

    target='unified' (§ 12.5): refine_mask = (PATCHR protein boundary window)
        ∪ ligand_unmatched ∪ (protein within cutoff Å of unmatched ligand).
        ligand-aware extension of PATCHR boundary refinement.

    Example:
      BOLTZ_INPAINT_STAGE2='target=unified,sigma_start=1.5,steps=15,cutoff=4.0'

    Returns None if env var unset/empty (Stage 2 disabled).
    """
    raw = os.environ.get("BOLTZ_INPAINT_STAGE2", "").strip()
    if not raw:
        return None
    cfg: dict = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        cfg[k.strip().lower()] = v.strip()
    if "target" not in cfg or cfg["target"] not in ("protein", "ligand_unmatched", "unified"):
        print(
            f"[Inpainting] Warning: BOLTZ_INPAINT_STAGE2 invalid 'target' "
            f"({cfg.get('target')!r}). Disabling Stage 2."
        )
        return None
    return cfg


def _read_unmatched_mode() -> str:
    """Read BOLTZ_INPAINT_UNMATCHED_MODE env var. Default: 'free' (2026-05-12).

    Empty/unset env → silent default 'free' (chemistry validity).
    Invalid non-empty value → warning + fallback to 'free'.
    """
    raw = os.environ.get("BOLTZ_INPAINT_UNMATCHED_MODE", "").strip().lower()
    if not raw:
        return "free"
    if raw not in _VALID_UNMATCHED_MODES:
        print(
            f"[Inpainting] Warning: BOLTZ_INPAINT_UNMATCHED_MODE='{raw}' invalid. "
            f"Valid: {sorted(_VALID_UNMATCHED_MODES)}. Falling back to 'free'."
        )
        return "free"
    return raw
from boltz.model.loss.diffusionv2 import (
    apply_rigid_transform,
    smooth_lddt_loss,
    weighted_rigid_align,
)
from boltz.model.modules.encodersv2 import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    SingleConditioning,
)
from boltz.model.modules.transformersv2 import (
    DiffusionTransformer,
)
from boltz.model.modules.utils import (
    LinearNoBias,
    center_random_augmentation,
    compute_random_augmentation,
    default,
    log,
)
from boltz.model.potentials.potentials import get_potentials, Potential
from boltz.model.modules.ff_gradient_logging import (
    GradientLogger,
    extract_atom_info,
    log_potential_gradients,
    log_kt_verification,
    log_guidance_distribution,
)
from boltz.model.modules.guidance_scaling import (
    GuidanceConfig,
    GuidanceScalingPipeline,
)

# Potentials for which gradients are logged for analysis
LOGGED_POTENTIALS = frozenset([
    "AmberBondPotential",
    "AmberAnglePotential",
    "AmberDihedralPotential",
    "NMRDistancePotential",
    "AmberNonbondedPotential",
])


def _matched_com(
    template_coords: torch.Tensor,   # (mult, atoms, 3)
    matched_mask: torch.Tensor,      # (mult, atoms) bool
) -> torch.Tensor:                   # (mult, 3)
    """Compute the per-sample COM of matched anchor atoms.

    Used for step-0 init of unmatched ligand atoms. Only the ligand anchor
    subset (`matched_for_com_mask`) contributes; polymer fixed atoms are not
    included.
    """
    weights = matched_mask.float().unsqueeze(-1)  # (mult, atoms, 1)
    denom = weights.sum(dim=1).clamp(min=1.0)     # (mult, 1)
    return (template_coords.float() * weights).sum(dim=1) / denom


def _read_radial_config() -> tuple[float, float, float]:
    """Read the Option-1 bond-local radial-prior config (DG spec v4 §10.2).

    Returns ``(w_radial, tol, eps)``:
      - ``w_radial`` : fraction of the over-extension closed per step. Held
        CONSTANT across the schedule (no σ-anneal — §10.2); the deadband is
        the self-limiting shutoff. Default ≥ 0.5 (must rival the score).
      - ``tol``      : deadband (Å). The prior fires only when the bond is
        longer than ``ideal + tol`` — one-sided, never perturbs short bonds.
      - ``eps``      : near-zero distance guard; skip the pair when the
        partner sits on the anchor (avoids division blow-up).
    Defaults provisional — frozen by the DG spec P10 calibration pass.
    """
    w_radial = float(os.environ.get("BOLTZ_INPAINT_RADIAL_W", "0.5"))
    tol = float(os.environ.get("BOLTZ_INPAINT_RADIAL_TOL", "0.1"))
    eps = float(os.environ.get("BOLTZ_INPAINT_RADIAL_EPS", "1e-3"))
    return w_radial, tol, eps


# ---------------------------------------------------------------------------
# PATCHR Boundary Refinement Stage 2 helpers (polymer-only port).
# Source: ref_repo/patchr/src/boltz/model/modules/diffusionv2.py:37-135
# ---------------------------------------------------------------------------
def get_boundary_region_mask(
    template_mask: torch.Tensor,   # (batch, n_atoms) bool — multiplicity-expanded
    feats: dict,                   # contains atom_to_token, asym_id
    boundary_window: int = 2,
) -> torch.Tensor:                 # (batch, n_atoms) bool
    """Atom-level mask for residues within ±boundary_window of any
    template/generated transition (chain-aware).

    Steps:
      1. residue_template_mask = (atom_to_token^T @ template_mask) > 0
      2. boundary_residues_initial: residues where template status flips between
         consecutive same-chain residues
      3. expand to ±boundary_window (sequential distance, same chain only)
      4. project residue mask back to atom-level via atom_to_token

    PATCHR original is residue-level; ligand atoms (NONPOLYMER) typically have
    one token per atom or per residue, so this mask alone does NOT separate
    ligand vs protein. PATCHR additionally intersects with PROTEIN-only mask
    in the caller (sample()).
    """
    atom_to_token = feats["atom_to_token"].float()  # (B, N_atm, N_tok)
    # residue-level template flag: any atom of that token is template
    residue_template_mask = (
        atom_to_token.transpose(1, 2) @ template_mask.unsqueeze(-1).float()
    ).squeeze(-1) > 0  # (B, N_tok)

    asym_id = feats.get("asym_id", None)
    if asym_id is not None:
        if asym_id.dim() > 1:
            asym_id = asym_id[0]
        asym_id_np = (
            asym_id.cpu().numpy() if isinstance(asym_id, torch.Tensor) else asym_id
        )
    else:
        asym_id_np = None

    batch_size, n_residues = residue_template_mask.shape
    boundary_residues_initial = torch.zeros_like(residue_template_mask, dtype=torch.bool)

    # 1) Find residues at template/generated transitions (same chain only).
    for b in range(batch_size):
        for i in range(n_residues):
            if i > 0:
                if asym_id_np is None or asym_id_np[i] == asym_id_np[i - 1]:
                    if residue_template_mask[b, i] != residue_template_mask[b, i - 1]:
                        boundary_residues_initial[b, i] = True
                        boundary_residues_initial[b, i - 1] = True
            if i < n_residues - 1:
                if asym_id_np is None or asym_id_np[i] == asym_id_np[i + 1]:
                    if residue_template_mask[b, i] != residue_template_mask[b, i + 1]:
                        boundary_residues_initial[b, i] = True
                        boundary_residues_initial[b, i + 1] = True

    # 2) Expand to ±boundary_window (sequential distance, same chain only).
    boundary_region_residues = torch.zeros_like(residue_template_mask, dtype=torch.bool)
    for b in range(batch_size):
        boundary_indices = torch.where(boundary_residues_initial[b])[0].cpu().numpy()
        if len(boundary_indices) == 0:
            continue
        for i in range(n_residues):
            min_distance = float("inf")
            for boundary_idx in boundary_indices:
                if asym_id_np is not None and asym_id_np[i] != asym_id_np[boundary_idx]:
                    continue
                if i == boundary_idx:
                    distance = 0
                elif i < boundary_idx:
                    same_chain = True
                    for j in range(i, boundary_idx):
                        if asym_id_np is not None and j + 1 < len(asym_id_np):
                            if asym_id_np[j] != asym_id_np[j + 1]:
                                same_chain = False
                                break
                    distance = boundary_idx - i if same_chain else float("inf")
                else:  # i > boundary_idx
                    same_chain = True
                    for j in range(boundary_idx, i):
                        if asym_id_np is not None and j + 1 < len(asym_id_np):
                            if asym_id_np[j] != asym_id_np[j + 1]:
                                same_chain = False
                                break
                    distance = i - boundary_idx if same_chain else float("inf")
                if distance < min_distance:
                    min_distance = distance
            if min_distance <= boundary_window:
                boundary_region_residues[b, i] = True

    # 3) Project residue mask → atom mask via atom_to_token.
    boundary_region_atom_mask = (
        atom_to_token @ boundary_region_residues.unsqueeze(-1).float()
    ).squeeze(-1) > 0  # (B, N_atm)
    return boundary_region_atom_mask


class DiffusionModule(Module):
    """Diffusion module"""

    def __init__(
        self,
        token_s: int,
        atom_s: int,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        sigma_data: int = 16,
        dim_fourier: int = 256,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        token_transformer_depth: int = 24,
        token_transformer_heads: int = 8,
        atom_decoder_depth: int = 3,
        atom_decoder_heads: int = 4,
        conditioning_transition_layers: int = 2,
        activation_checkpointing: bool = False,
        transformer_post_ln: bool = False,
    ) -> None:
        super().__init__()

        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.sigma_data = sigma_data
        self.activation_checkpointing = activation_checkpointing

        # conditioning
        self.single_conditioner = SingleConditioning(
            sigma_data=sigma_data,
            token_s=token_s,
            dim_fourier=dim_fourier,
            num_transitions=conditioning_transition_layers,
        )

        self.atom_attention_encoder = AtomAttentionEncoder(
            atom_s=atom_s,
            token_s=token_s,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=atom_encoder_depth,
            atom_encoder_heads=atom_encoder_heads,
            structure_prediction=True,
            activation_checkpointing=activation_checkpointing,
            transformer_post_layer_norm=transformer_post_ln,
        )

        self.s_to_a_linear = nn.Sequential(
            nn.LayerNorm(2 * token_s), LinearNoBias(2 * token_s, 2 * token_s)
        )
        init.final_init_(self.s_to_a_linear[1].weight)

        self.token_transformer = DiffusionTransformer(
            dim=2 * token_s,
            dim_single_cond=2 * token_s,
            depth=token_transformer_depth,
            heads=token_transformer_heads,
            activation_checkpointing=activation_checkpointing,
            # post_layer_norm=transformer_post_ln,
        )

        self.a_norm = nn.LayerNorm(
            2 * token_s
        )  # if not transformer_post_ln else nn.Identity()

        self.atom_attention_decoder = AtomAttentionDecoder(
            atom_s=atom_s,
            token_s=token_s,
            attn_window_queries=atoms_per_window_queries,
            attn_window_keys=atoms_per_window_keys,
            atom_decoder_depth=atom_decoder_depth,
            atom_decoder_heads=atom_decoder_heads,
            activation_checkpointing=activation_checkpointing,
            # transformer_post_layer_norm=transformer_post_ln,
        )

    def forward(
        self,
        s_inputs,  # Float['b n ts']
        s_trunk,  # Float['b n ts']
        r_noisy,  # Float['bm m 3']
        times,  # Float['bm 1 1']
        feats,
        diffusion_conditioning,
        multiplicity=1,
    ):
        if self.activation_checkpointing and self.training:
            s, normed_fourier = torch.utils.checkpoint.checkpoint(
                self.single_conditioner,
                times,
                s_trunk.repeat_interleave(multiplicity, 0),
                s_inputs.repeat_interleave(multiplicity, 0),
            )
        else:
            s, normed_fourier = self.single_conditioner(
                times,
                s_trunk.repeat_interleave(multiplicity, 0),
                s_inputs.repeat_interleave(multiplicity, 0),
            )

        # Sequence-local Atom Attention and aggregation to coarse-grained tokens
        a, q_skip, c_skip, to_keys = self.atom_attention_encoder(
            feats=feats,
            q=diffusion_conditioning["q"].float(),
            c=diffusion_conditioning["c"].float(),
            atom_enc_bias=diffusion_conditioning["atom_enc_bias"].float(),
            to_keys=diffusion_conditioning["to_keys"],
            r=r_noisy,  # Float['b m 3'],
            multiplicity=multiplicity,
        )

        # Full self-attention on token level
        a = a + self.s_to_a_linear(s)

        mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
        a = self.token_transformer(
            a,
            mask=mask.float(),
            s=s,
            bias=diffusion_conditioning[
                "token_trans_bias"
            ].float(),  # note z is not expanded with multiplicity until after bias is computed
            multiplicity=multiplicity,
        )
        a = self.a_norm(a)

        # Broadcast token activations to atoms and run Sequence-local Atom Attention
        r_update = self.atom_attention_decoder(
            a=a,
            q=q_skip,
            c=c_skip,
            atom_dec_bias=diffusion_conditioning["atom_dec_bias"].float(),
            feats=feats,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )

        return r_update


class AtomDiffusion(Module):
    def __init__(
        self,
        score_model_args,
        num_sampling_steps: int = 5,  # number of sampling steps
        sigma_min: float = 0.0004,  # min noise level
        sigma_max: float = 160.0,  # max noise level
        sigma_data: float = 16.0,  # standard deviation of data distribution
        rho: float = 7,  # controls the sampling schedule
        P_mean: float = -1.2,  # mean of log-normal distribution from which noise is drawn for training
        P_std: float = 1.5,  # standard deviation of log-normal distribution from which noise is drawn for training
        gamma_0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale: float = 1.003,
        step_scale: float = 1.5,
        step_scale_random: list = None,
        coordinate_augmentation: bool = True,
        coordinate_augmentation_inference=None,
        compile_score: bool = False,
        alignment_reverse_diff: bool = False,
        synchronize_sigmas: bool = False,
        # Inpainting parameters (PATCHR Option B port)
        template_noise_injection: bool = True,
        # PATCHR Boundary Refinement Stage 2 (polymer-only by default)
        boundary_refinement_enabled: bool = False,
        boundary_refinement_window: int = 2,
        boundary_refinement_sigma_start: float = 1.5,
        boundary_refinement_steps: int = 25,
        boundary_refinement_inpainting_region_mode: bool = False,
        boundary_refinement_target: str = "protein",  # "protein" | "ligand_unmatched"
        boundary_refinement_ligand_cutoff: float = 4.0,  # Å, used when target="ligand_unmatched"
    ):
        super().__init__()
        self.score_model = DiffusionModule(
            **score_model_args,
        )
        if compile_score:
            self.score_model = torch.compile(
                self.score_model, dynamic=False, fullgraph=False
            )

        # parameters
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho
        self.P_mean = P_mean
        self.P_std = P_std
        self.num_sampling_steps = num_sampling_steps
        self.gamma_0 = gamma_0
        self.gamma_min = gamma_min
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.step_scale_random = step_scale_random
        self.coordinate_augmentation = coordinate_augmentation
        self.coordinate_augmentation_inference = (
            coordinate_augmentation_inference
            if coordinate_augmentation_inference is not None
            else coordinate_augmentation
        )
        self.alignment_reverse_diff = alignment_reverse_diff
        self.synchronize_sigmas = synchronize_sigmas

        # Inpainting parameters (PATCHR Option B port)
        self.template_noise_injection = template_noise_injection

        # PATCHR Boundary Refinement Stage 2 (polymer-only by default).
        # boundary_refinement_target='ligand_unmatched' extends to ligand
        # tail + nearby-protein refinement.
        self.boundary_refinement_enabled = boundary_refinement_enabled
        self.boundary_refinement_window = boundary_refinement_window
        self.boundary_refinement_sigma_start = boundary_refinement_sigma_start
        self.boundary_refinement_steps = boundary_refinement_steps
        self.boundary_refinement_inpainting_region_mode = boundary_refinement_inpainting_region_mode
        self.boundary_refinement_target = boundary_refinement_target
        self.boundary_refinement_ligand_cutoff = boundary_refinement_ligand_cutoff

        self.token_s = score_model_args["token_s"]
        self.register_buffer("zero", torch.tensor(0.0), persistent=False)

    @property
    def device(self):
        return next(self.score_model.parameters()).device

    def c_skip(self, sigma):
        return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma):
        return sigma * self.sigma_data / torch.sqrt(self.sigma_data**2 + sigma**2)

    def c_in(self, sigma):
        return 1 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def c_noise(self, sigma):
        return log(sigma / self.sigma_data) * 0.25

    def preconditioned_network_forward(
        self,
        noised_atom_coords,  #: Float['b m 3'],
        sigma,  #: Float['b'] | Float[' '] | float,
        network_condition_kwargs: dict,
    ):
        batch, device = noised_atom_coords.shape[0], noised_atom_coords.device

        if isinstance(sigma, float):
            sigma = torch.full((batch,), sigma, device=device)

        padded_sigma = rearrange(sigma, "b -> b 1 1")

        r_update = self.score_model(
            r_noisy=self.c_in(padded_sigma) * noised_atom_coords,
            times=self.c_noise(sigma),
            **network_condition_kwargs,
        )

        denoised_coords = (
            self.c_skip(padded_sigma) * noised_atom_coords
            + self.c_out(padded_sigma) * r_update
        )
        return denoised_coords

    def sample_schedule(self, num_sampling_steps=None, sigma_max_override=None):
        """Karras schedule. `sigma_max_override` (data-normalized, i.e. divided
        by sigma_data) lets the boundary refinement stage start from a smaller
        sigma than `self.sigma_max`. Default keeps backward compatibility."""
        num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
        sigma_max = default(sigma_max_override, self.sigma_max)
        inv_rho = 1 / self.rho

        steps = torch.arange(
            num_sampling_steps, device=self.device, dtype=torch.float32
        )
        sigmas = (
            sigma_max**inv_rho
            + steps
            / (num_sampling_steps - 1)
            * (self.sigma_min**inv_rho - sigma_max**inv_rho)
        ) ** self.rho

        sigmas = sigmas * self.sigma_data

        sigmas = F.pad(sigmas, (0, 1), value=0.0)  # last step is sigma value of 0.
        return sigmas

    def inject_template_noise(
        self,
        template_coords_clean,
        current_sigma,
        template_mask,
    ):
        """
        Inject noise into template coordinates to match current noise level.

        The known (template) region needs to have the same noise level as the
        generated region to be properly merged during inpainting.

        Args:
            template_coords_clean: Clean template coordinates (no noise)
            current_sigma: Current sigma value (noise level)
            template_mask: Boolean mask for template atoms (not used internally;
                caller indexes template_coords_clean with it)

        Returns:
            Template coordinates with noise added
        """
        noise = torch.randn_like(template_coords_clean) * current_sigma
        template_coords_noisy = template_coords_clean + noise
        return template_coords_noisy

    def _enrich_parameters(
        self,
        parameters: dict,
        step_idx: int,
        total_steps: int,
        sigma: float,
        feats: dict,
        steering_args: dict,
        guidance_step: int = 0,
    ) -> dict:
        """Enrich potential parameters with common metadata."""
        parameters["step_idx"] = step_idx
        parameters["guidance_step"] = guidance_step
        parameters["total_steps"] = total_steps
        parameters["sigma"] = sigma
        record = feats.get("record")
        if record is not None:
            parameters["structure_id"] = record[0].id if isinstance(record, list) else record.id
        else:
            parameters["structure_id"] = "structure"
        parameters["output_dir"] = steering_args.get("output_dir")
        return parameters

    def _validate_gradient(self, gradient: torch.Tensor, potential_name: str) -> bool:
        """Check gradient for NaN/Inf values. Returns True if valid."""
        if torch.isnan(gradient).any() or torch.isinf(gradient).any():
            print(f"[WARNING] NaN/Inf detected in {potential_name} gradient, skipping")
            return False
        return True

    def sample(
        self,
        atom_mask,
        num_sampling_steps=None,
        multiplicity=1,
        max_parallel_samples=None,
        steering_args=None,
        trajectory_collector=None,
        **network_condition_kwargs,
    ):
        # Inpainting (PATCHR Option B): extract template info from feats.
        # Boltz2._validate_and_prepare_inpainting populates these keys; absence
        # means inpainting is disabled for this call.
        feats = network_condition_kwargs.get("feats", {})
        inpainting_template_coords = feats.get("inpainting_template_coords", None)
        inpainting_template_mask = feats.get("inpainting_template_mask", None)
        enable_inpainting = (
            inpainting_template_coords is not None
            and inpainting_template_mask is not None
        )
        if enable_inpainting:
            print(
                f"[Inpainting] Diffusion will fix {inpainting_template_mask.sum().item()} template atoms"
            )

        if steering_args is not None and (
            steering_args["fk_steering"]
            or steering_args["physical_guidance_update"]
            or steering_args["contact_guidance_update"]
        ):
            potentials = get_potentials(steering_args, boltz2=True)

        # Initialize gradient logger for steering analysis (always enabled)
        grad_logger = None
        if steering_args is not None:
            output_dir = steering_args.get("output_dir")
            log_path = f"{output_dir}/gradient_magnitudes.csv" if output_dir else "gradient_magnitudes.csv"
            grad_logger = GradientLogger(output_path=log_path)

        if steering_args["fk_steering"]:
            multiplicity = multiplicity * steering_args["num_particles"]
            energy_traj = torch.empty((multiplicity, 0), device=self.device)
            resample_weights = torch.ones(multiplicity, device=self.device).reshape(
                -1, steering_args["num_particles"]
            )
        if (
            steering_args["physical_guidance_update"]
            or steering_args["contact_guidance_update"]
        ):
            scaled_guidance_update = torch.zeros(
                (multiplicity, *atom_mask.shape[1:], 3),
                dtype=torch.float32,
                device=self.device,
            )
        if max_parallel_samples is None:
            max_parallel_samples = multiplicity

        num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        shape = (*atom_mask.shape, 3)

        # get the schedule, which is returned as (sigma, gamma) tuple, and pair up with the next sigma and gamma
        sigmas = self.sample_schedule(num_sampling_steps)
        gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
        sigmas_and_gammas = list(zip(sigmas[:-1], sigmas[1:], gammas[1:]))
        if self.training and self.step_scale_random is not None:
            step_scale = np.random.choice(self.step_scale_random)
        else:
            step_scale = self.step_scale

        # atom position is noise at the beginning
        init_sigma = sigmas[0]
        atom_coords = init_sigma * torch.randn(shape, device=self.device)

        # Option-1 radial prior (v4 §10). When `enable_radial` is False zero
        # new code runs (byte-identical baseline).
        enable_radial = False
        radial_partner_mask_expanded = None
        radial_anchor_coord_expanded = None
        radial_length_expanded = None
        w_radial = 0.0
        radial_tol = 0.0
        radial_eps = 0.0

        # Inpainting: expand template coords/mask to match multiplicity and
        # keep an original copy for final alignment (PATCHR Option B).
        if enable_inpainting:
            template_coords_expanded = inpainting_template_coords.repeat_interleave(
                multiplicity, 0
            )
            template_mask_expanded = inpainting_template_mask.repeat_interleave(
                multiplicity, 0
            )

            # Unmatched ligand atoms:
            #   step 0  → initialize around the COM of matched ligand anchors
            #   step >=1 → keep using the previous Boltz-produced coordinates
            #              as the unmatched mean (with fresh sigma-matched
            #              noise added each step).
            #
            # This replaces the previous "ideal CCD ref_pos rigidly follows
            # the anchor" behaviour, which could drag unmatched tail dihedrals
            # into nonphysical pocket-overlap states when the ideal conformer
            # disagreed with the native bound pose.
            init_only_mask = feats.get("inpainting_init_only_mask", None)
            matched_for_com_mask = feats.get(
                "inpainting_ligand_matched_for_com_mask", None
            )
            # Read unmatched-source mode (env var).
            unmatched_mode = _read_unmatched_mode()
            print(
                f"[Inpainting] BOLTZ_INPAINT_UNMATCHED_MODE = '{unmatched_mode}' "
                f"(free=Stage1 main-only [default 2026-05-12], com_carry=§6.7 legacy)"
            )

            # Option-1 radial prior — detect availability before per-step setup.
            _radial_mask_raw = feats.get("inpainting_radial_partner_mask", None)
            _radial_anchor_raw = feats.get("inpainting_radial_anchor_coord", None)
            _radial_length_raw = feats.get("inpainting_radial_length", None)
            _radial_available = (
                _radial_mask_raw is not None
                and _radial_anchor_raw is not None
                and _radial_length_raw is not None
                and bool(_radial_mask_raw.any())
            )

            # Radial-prior setup (v4 §10): expand the sibling tensors. The
            # partner atoms keep their pure-noise init (no S0-style shift) —
            # the per-step radial projection in the loop does all the work.
            if _radial_available:
                enable_radial = True
                radial_partner_mask_expanded = (
                    _radial_mask_raw.repeat_interleave(multiplicity, 0).bool()
                )  # (mult, atoms)
                radial_anchor_coord_expanded = (
                    _radial_anchor_raw.repeat_interleave(multiplicity, 0)
                    .to(atom_coords)
                )  # (mult, atoms, 3)
                radial_length_expanded = (
                    _radial_length_raw.repeat_interleave(multiplicity, 0)
                    .to(atom_coords)
                )  # (mult, atoms)
                w_radial, radial_tol, radial_eps = _read_radial_config()
                print(
                    f"[Inpainting] radial prior: "
                    f"{int(radial_partner_mask_expanded.sum().item())} cross-bond "
                    f"partner atom(s) (w_radial={w_radial}, tol={radial_tol}, "
                    f"eps={radial_eps})."
                )

            # Set None defaults so per-step block (inside loop) can safely check.
            init_only_expanded = None
            matched_expanded = None
            if init_only_mask is not None and init_only_mask.any():
                init_only_expanded = init_only_mask.repeat_interleave(multiplicity, 0)
                if matched_for_com_mask is None or not matched_for_com_mask.any():
                    print(
                        "[Inpainting] Warning: init_only_mask set but no matched "
                        "ligand atoms — skipping unmatched COM initialization."
                    )
                    init_only_expanded = None  # disable per-step block too
                else:
                    matched_expanded = matched_for_com_mask.repeat_interleave(
                        multiplicity, 0
                    )  # (mult, atoms) bool
                    if unmatched_mode == "com_carry":
                        # §6.7 default: COM init around matched anchor.
                        matched_com = _matched_com(
                            template_coords_expanded, matched_expanded.bool()
                        )  # (mult, 3)
                        matched_com_expanded = matched_com.unsqueeze(1).expand(
                            -1, atom_coords.shape[1], -1
                        )  # (mult, atoms, 3)
                        init_noise = init_sigma * torch.randn_like(atom_coords)
                        atom_coords = torch.where(
                            init_only_expanded.unsqueeze(-1),
                            matched_com_expanded.to(atom_coords) + init_noise,
                            atom_coords,
                        )
                        print(
                            f"[Inpainting Option B-tail] COM init for unmatched tail: "
                            f"{int(init_only_expanded.sum().item())} unmatched ligand "
                            f"atoms placed around matched-anchor COM "
                            f"(σ_max={float(init_sigma):.3f})"
                        )
                    else:
                        # Stage 1 main-only ('free'): no explicit COM init.
                        # atom_coords[unmatched] keeps its original pure-noise
                        # init (init_sigma * randn from line 505 above).
                        # Per-step injection (below) also skips unmatched mean.
                        print(
                            f"[Inpainting Stage1-only] free mode: "
                            f"{int(init_only_expanded.sum().item())} unmatched "
                            f"ligand atoms keep pure σ_max·randn init "
                            f"(σ_max={float(init_sigma):.3f}, no COM bias)"
                        )

        token_repr = None
        atom_coords_denoised = None
        # Unmatched ligand source carried across steps:
        #   step 0    -> COM initialization
        #   step >= 1 -> previous Boltz-produced coordinates already
        #                transported into the current matched-anchor frame.
        unmatched_source_coords = None

        # gradually denoise
        for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(sigmas_and_gammas):
            sigma_tm, sigma_t, gamma = sigma_tm.item(), sigma_t.item(), gamma.item()

            # D+G radial prior (v4 §10.2): one-sided, deadbanded radial pull of
            # each cross-bond partner toward its matched anchor. Applied before
            # the mean-injection block — atom_coords and radial_anchor_coord
            # are both in the live template frame here. Held constant across
            # the whole σ schedule (no anneal); the deadband is the shutoff.
            # Gated by `enable_radial` — no-op and no new RNG when off.
            if enable_radial:
                _a = radial_anchor_coord_expanded             # (mult, atoms, 3)
                _delta = atom_coords - _a                     # partner − anchor
                _d = _delta.norm(dim=-1, keepdim=True)        # (mult, atoms, 1)
                _L = radial_length_expanded.unsqueeze(-1)     # (mult, atoms, 1)
                # one-sided (over-extension only) + deadband + near-zero guard
                _apply = (
                    radial_partner_mask_expanded.unsqueeze(-1)
                    & (_d > (_L + radial_tol))
                    & (_d > radial_eps)
                )
                # p += w · (d − L)/d · (a − p);  (a − p) = −_delta
                _shift = (
                    w_radial * (_d - _L) / _d.clamp(min=radial_eps) * (-_delta)
                )
                atom_coords = torch.where(
                    _apply, atom_coords + _shift, atom_coords
                )

            # Inpainting: unified per-step mean injection followed by a single
            # σ_tm noise addition.
            # per-step mean injection followed by a single σ_tm noise addition.
            #   - Matched (M): mean = template_coords_expanded[M]
            #   - Unmatched (U):
            #       step 0 starts from matched-anchor COM init
            #       step >=1 reuses the previous Boltz-produced coordinates
            #       already stored in atom_coords
            #   - Order: build mean_field first → add σ_tm × randn once.
            if enable_inpainting:
                # Initialize mean_field as a copy; only M ∪ U slots get
                # overwritten with their target mean.
                mean_field = atom_coords.clone()
                use_combined = torch.zeros_like(template_mask_expanded)

                # Matched M: mean_field[M] = template_coords_expanded[M]
                if self.template_noise_injection:
                    mean_field = torch.where(
                        template_mask_expanded.unsqueeze(-1),
                        template_coords_expanded.to(atom_coords),
                        mean_field,
                    )
                    use_combined = use_combined | template_mask_expanded

                # Unmatched U — mode-dependent:
                #   - 'com_carry' (§6.7 legacy, opt-in via env-var):
                #       step 0: COM init already applied above
                #       step >=1: use previous Boltz-produced coordinates that
                #                 were carried forward after the matched-anchor
                #                 frame transport from the previous step.
                #   - 'free' (Stage 1 main-only):
                #       no explicit mean injection — unmatched atoms participate
                #       in ordinary diffusion. use_combined excludes them.
                if init_only_expanded is not None:
                    if unmatched_mode == "com_carry":
                        if unmatched_source_coords is not None:
                            mean_field = torch.where(
                                init_only_expanded.unsqueeze(-1),
                                unmatched_source_coords.to(atom_coords),
                                mean_field,
                            )
                        use_combined = use_combined | init_only_expanded
                    # 'free' mode: skip — unmatched atoms get pure diffusion
                    # without any explicit mean source.

                # Single σ_tm × randn applied to combined region M ∪ U.
                if use_combined.any():
                    noise = sigma_tm * torch.randn_like(atom_coords)
                    atom_coords = torch.where(
                        use_combined.unsqueeze(-1),
                        mean_field + noise,
                        atom_coords,
                    )

            # Skip random augmentation when inpainting so the fixed template
            # frame is preserved between steps (patchr L556 guard).
            if not enable_inpainting:
                random_R, random_tr = compute_random_augmentation(
                    multiplicity, device=atom_coords.device, dtype=atom_coords.dtype
                )
                atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
                atom_coords = (
                    torch.einsum("bmd,bds->bms", atom_coords, random_R) + random_tr
                )
                if atom_coords_denoised is not None:
                    atom_coords_denoised -= atom_coords_denoised.mean(dim=-2, keepdims=True)
                    atom_coords_denoised = (
                        torch.einsum("bmd,bds->bms", atom_coords_denoised, random_R)
                        + random_tr
                    )
                if (
                    steering_args["physical_guidance_update"]
                    or steering_args["contact_guidance_update"]
                ) and scaled_guidance_update is not None:
                    scaled_guidance_update = torch.einsum(
                        "bmd,bds->bms", scaled_guidance_update, random_R
                    )

            t_hat = sigma_tm * (1 + gamma)
            steering_t = 1.0 - (step_idx / num_sampling_steps)
            noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            eps = sqrt(noise_var) * torch.randn(shape, device=self.device)
            atom_coords_noisy = atom_coords + eps

            with torch.no_grad():
                atom_coords_denoised = torch.zeros_like(atom_coords_noisy)
                sample_ids = torch.arange(multiplicity).to(atom_coords_noisy.device)
                sample_ids_chunks = sample_ids.chunk(
                    multiplicity % max_parallel_samples + 1
                )

                for sample_ids_chunk in sample_ids_chunks:
                    atom_coords_denoised_chunk = self.preconditioned_network_forward(
                        atom_coords_noisy[sample_ids_chunk],
                        t_hat,
                        network_condition_kwargs=dict(
                            multiplicity=sample_ids_chunk.numel(),
                            **network_condition_kwargs,
                        ),
                    )
                    atom_coords_denoised[sample_ids_chunk] = atom_coords_denoised_chunk

                if trajectory_collector is not None:
                    trajectory_collector.on_step_vanilla(step_idx, atom_coords, atom_coords_denoised)

                import os as _os
                _disable_resampling_energy = _os.environ.get("DISABLE_FK_RESAMPLING", "0") == "1"
                if steering_args["fk_steering"] and not _disable_resampling_energy and (
                    (
                        step_idx % steering_args["fk_resampling_interval"] == 0
                        and noise_var > 0
                    )
                    or step_idx == num_sampling_steps - 1
                ):
                    # Compute energy of x_0 prediction
                    energy = torch.zeros(multiplicity, device=self.device)
                    for potential in potentials:
                        parameters = potential.compute_parameters(steering_t)
                        if parameters["resampling_weight"] > 0:
                            component_energy = potential.compute(
                                atom_coords_denoised,
                                network_condition_kwargs["feats"],
                                parameters,
                            )
                            energy += parameters["resampling_weight"] * component_energy
                    energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)

                    # Compute log G values
                    if step_idx == 0:
                        log_G = -1 * energy
                    else:
                        log_G = energy_traj[:, -2] - energy_traj[:, -1]

                    # Compute ll difference between guided and unguided transition distribution
                    if (
                        steering_args["physical_guidance_update"]
                        or steering_args["contact_guidance_update"]
                    ) and noise_var > 0:
                        ll_difference = (
                            eps**2 - (eps + scaled_guidance_update) ** 2
                        ).sum(dim=(-1, -2)) / (2 * noise_var)
                    else:
                        ll_difference = torch.zeros_like(energy)

                    # Compute resampling weights
                    resample_weights = F.softmax(
                        (ll_difference + steering_args["fk_lambda"] * log_G).reshape(
                            -1, steering_args["num_particles"]
                        ),
                        dim=1,
                    )
                    

                # Compute guidance update to x_0 prediction
                if (
                    steering_args["physical_guidance_update"]
                    or steering_args["contact_guidance_update"]
                ) and step_idx < num_sampling_steps - 1:
                    # Guidance configuration
                    ratio_target = 20.0

                    if step_idx == 0:
                        guidance_config = GuidanceConfig(
                            enable_sigma_weighting=True,
                            sigma_weight_strategy="H6",
                            lambda_guidance=0.5,
                            sigma_data=self.sigma_data,
                        )
                        guidance_pipeline = GuidanceScalingPipeline(guidance_config)
                        guidance_pipeline.print_header(ratio_target)

                    guidance_update = torch.zeros_like(atom_coords_denoised)
                    steering_gradients = {}  # For logging
                    potential_gradients = {}  # Store per-potential gradients

                    for guidance_step in range(steering_args["num_gd_steps"]):
                        total_energy_gradient = torch.zeros_like(atom_coords_denoised)
                        chain_com_gradient = torch.zeros_like(atom_coords_denoised)

                        for potential in potentials:
                            parameters = potential.compute_parameters(steering_t)
                            self._enrich_parameters(
                                parameters, step_idx, num_sampling_steps, sigma_tm,
                                network_condition_kwargs["feats"], steering_args,
                                guidance_step=guidance_step,
                            )

                            original_weight = parameters.get("guidance_weight", 0.0)
                            potential_name = potential.__class__.__name__

                            # Diagnostic: log which potentials have guidance_weight > 0
                            if step_idx == 0 and guidance_step == 0:
                                print(f"[DIAG-POT] {potential_name}: guidance_weight={original_weight}, "
                                      f"resampling_weight={parameters.get('resampling_weight', 0.0)}")

                            if (
                                original_weight > 0
                                and (guidance_step) % parameters["guidance_interval"] == 0
                            ):
                                analytic_gradient = potential.compute_gradient(
                                    atom_coords_denoised + guidance_update,
                                    network_condition_kwargs["feats"],
                                    parameters,
                                )

                                if not self._validate_gradient(analytic_gradient, potential_name):
                                    continue

                                if potential_name in LOGGED_POTENTIALS:
                                    potential_gradients[potential_name] = analytic_gradient.clone()

                                # Separate chain COM gradient from global σ-guidance
                                # COM always bypasses σ-guidance (fixed scaling + independent clamping)
                                if potential_name == "NMRChainCOMPotential":
                                    chain_com_gradient += original_weight * analytic_gradient
                                # TemplateReferencePotential: direct application (no σ-weighting)
                                elif potential_name == "TemplateReferencePotential":
                                    guidance_update -= original_weight * analytic_gradient
                                else:
                                    total_energy_gradient += original_weight * analytic_gradient

                        # σ-guidance for standard potentials (with global scaling)
                        step_guidance, sigma_result = guidance_pipeline.apply_sigma_guidance(
                            atom_coords_denoised + guidance_update,
                            total_energy_gradient,
                            sigma_tm,
                        )
                        guidance_update -= step_guidance

                        # Apply chain COM gradient (bypasses σ-guidance entirely)
                        # COM uses fixed 1/kT scaling + independent clamping
                        sg = guidance_pipeline.sigma_guidance
                        if chain_com_gradient.abs().max() > 1e-8:
                            com_max_disp = 3.0

                            raw_com_disp = (1.0 / sg.kT) * chain_com_gradient
                            max_disp_raw = raw_com_disp.norm(dim=-1).max().item()

                            if max_disp_raw > com_max_disp:
                                raw_com_disp = raw_com_disp * (com_max_disp / (max_disp_raw + 1e-8))

                            guidance_update -= raw_com_disp

                        if step_idx % 10 == 0:
                            guidance_pipeline.log_sigma_guidance(sigma_result, step_idx, sigma_tm)

                    if step_idx % 10 == 0 and potential_gradients:
                        atom_info = extract_atom_info(potentials)
                        log_potential_gradients(potential_gradients, atom_info, step_idx, num_sampling_steps, sigma_tm)
                        log_kt_verification(potential_gradients, guidance_update, atom_coords_denoised, atom_coords_noisy, ratio_target, guidance_config.kT)
                        log_guidance_distribution(guidance_update, atom_info, step_idx)

                    if step_idx == num_sampling_steps - 2:
                        guidance_pipeline.log_summary()

                    # B2 separation: when inpainting is also active, zero the FK
                    # guidance update on matched atoms so the two features do not
                    # share an atom region. Non-matched atoms keep full FK effect.
                    # See docs/plans/template_inpainting/inpainting_fk_steering_conflict.md.
                    if enable_inpainting:
                        guidance_update[template_mask_expanded] = 0.0

                    atom_coords_denoised += guidance_update
                    scaled_guidance_update = (
                        guidance_update
                        * -1
                        * self.step_scale
                        * (sigma_t - t_hat)
                        / t_hat
                    )

                _disable_resampling = _os.environ.get("DISABLE_FK_RESAMPLING", "0") == "1"
                if steering_args["fk_steering"] and not _disable_resampling and (
                    (
                        step_idx % steering_args["fk_resampling_interval"] == 0
                        and noise_var > 0
                    )
                    or step_idx == num_sampling_steps - 1
                ):
                    resample_indices = (
                        torch.multinomial(
                            resample_weights,
                            resample_weights.shape[1]
                            if step_idx < num_sampling_steps - 1
                            else 1,
                            replacement=True,
                        )
                        + resample_weights.shape[1]
                        * torch.arange(
                            resample_weights.shape[0], device=resample_weights.device
                        ).unsqueeze(-1)
                    ).flatten()

                    atom_coords = atom_coords[resample_indices]
                    atom_coords_noisy = atom_coords_noisy[resample_indices]
                    atom_mask = atom_mask[resample_indices]
                    if atom_coords_denoised is not None:
                        atom_coords_denoised = atom_coords_denoised[resample_indices]
                    energy_traj = energy_traj[resample_indices]
                    if (
                        steering_args["physical_guidance_update"]
                        or steering_args["contact_guidance_update"]
                    ):
                        scaled_guidance_update = scaled_guidance_update[
                            resample_indices
                        ]
                    if token_repr is not None:
                        token_repr = token_repr[resample_indices]

                    # Inpainting sibling tensors live in the same particle axis
                    # (axis 0, multiplicity-expanded). FK resample re-orders this
                    # axis every interval and collapses it to num_replicas at
                    # the final step; siblings must follow or the downstream
                    # align / hard-reset see mismatched shapes (HARD CRASH) or
                    # mispaired rows (silent drift).
                    if enable_inpainting:
                        template_coords_expanded = template_coords_expanded[resample_indices]
                        template_mask_expanded = template_mask_expanded[resample_indices]
                        if init_only_expanded is not None:
                            init_only_expanded = init_only_expanded[resample_indices]
                        if enable_radial:
                            radial_partner_mask_expanded = radial_partner_mask_expanded[resample_indices]
                            radial_anchor_coord_expanded = radial_anchor_coord_expanded[resample_indices]
                            radial_length_expanded = radial_length_expanded[resample_indices]

            if trajectory_collector is not None:
                trajectory_collector.on_step_guided(step_idx, atom_coords, atom_coords_denoised)

            if self.alignment_reverse_diff:
                with torch.autocast("cuda", enabled=False):
                    if not enable_inpainting:
                        atom_coords_noisy = weighted_rigid_align(
                            atom_coords_noisy.float(),
                            atom_coords_denoised.float(),
                            atom_mask.float(),
                            atom_mask.float(),
                        )
                    else:
                        _sync_mode = os.environ.get(
                            "BOLTZ_INPAINT_SYNC_ALIGN_MASK", "matched"
                        ).strip().lower()
                        _fallback = False
                        if _sync_mode == "global":
                            align_mask = atom_mask.bool()
                        else:
                            align_mask = template_mask_expanded.bool()
                            min_anchor = int(align_mask.sum(dim=-1).min().item())
                            if min_anchor < 3:
                                align_mask = atom_mask.bool()
                                _fallback = True
                        atom_coords_noisy_aligned, rot_matrix, src_centroid, tgt_centroid = weighted_rigid_align(
                            atom_coords_noisy.float(),
                            atom_coords_denoised.float(),
                            align_mask.float(),
                            align_mask.float(),
                            return_transform=True,
                        )
                        template_coords_expanded = apply_rigid_transform(
                            template_coords_expanded.float(),
                            rot_matrix,
                            src_centroid,
                            tgt_centroid,
                        ).to(atom_coords_noisy)
                        # §10: radial anchor coords are a sibling tensor to
                        # template_coords — identical per-step rigid transport
                        # so the anchor never goes stale.
                        if enable_radial:
                            radial_anchor_coord_expanded = apply_rigid_transform(
                                radial_anchor_coord_expanded.float(),
                                rot_matrix,
                                src_centroid,
                                tgt_centroid,
                            ).to(atom_coords_noisy)
                        atom_coords_noisy = atom_coords_noisy_aligned

                atom_coords_noisy = atom_coords_noisy.to(atom_coords_denoised)

            denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
            score_update = step_scale * (sigma_t - t_hat) * denoised_over_sigma
            atom_coords_next = atom_coords_noisy + score_update

            if grad_logger is not None:
                guidance_norm = guidance_update.norm().item() if 'guidance_update' in dir() and guidance_update is not None else 0.0
                # Diagnostic: count non-zero atoms in guidance_update
                if 'guidance_update' in dir() and guidance_update is not None and step_idx % 20 == 0:
                    per_atom_norm = guidance_update.norm(dim=-1)  # (B, N)
                    nonzero_mask = per_atom_norm > 1e-8
                    n_nonzero = nonzero_mask.sum().item()
                    n_total = nonzero_mask.numel()
                    max_per_atom = per_atom_norm.max().item()
                    print(f"[DIAG step={step_idx}] guidance_update: norm={guidance_norm:.3f}, "
                          f"nonzero_atoms={n_nonzero}/{n_total}, max_per_atom={max_per_atom:.6f}")
                # Build extra fields for H6 verification
                extra = {}
                if 'sigma_result' in dir() and sigma_result is not None:
                    extra["alpha"] = sigma_result.alpha
                    extra["dx_eff"] = sigma_result.alpha / sigma_tm if sigma_tm > 1e-10 else 0.0
                    extra["clamping_ratio"] = sigma_result.clamping_ratio
                    extra["max_disp_raw"] = sigma_result.max_disp_raw
                    extra["max_disp_clamped"] = sigma_result.max_disp_clamped
                    sigma_ratio = max(1.0, sigma_tm / self.sigma_data)
                    extra["eff_max_step"] = guidance_config.max_displacement * sigma_ratio if 'guidance_config' in dir() else 0.0
                grad_logger.log_step(
                    step_idx=step_idx,
                    sigma=sigma_tm,
                    score_update_norm=score_update.norm().item(),
                    steering_gradients=steering_gradients if 'steering_gradients' in dir() else {},
                    guidance_update_norm=guidance_norm,
                    **extra,
                )

            atom_coords = atom_coords_next

            # Inpainting (PATCHR Option B ①): hard reset of the template region
            # at the end of the step. Any drift the network introduced in the
            # known atoms is overwritten; non-template atoms keep guidance
            # results. The next step's inject_template_noise() then re-noises
            # these atoms to match sigma_{t-1}.
            if enable_inpainting:
                atom_coords[template_mask_expanded] = (
                    template_coords_expanded[template_mask_expanded].to(atom_coords)
                )

                # Carry the previous Boltz-produced unmatched coordinates into
                # the next iteration. At this point `atom_coords` is already
                # in the current matched-anchor frame because:
                #   1. noisy coords were rigid-aligned using the matched mask
                #   2. score update was applied in that aligned frame
                #   3. matched atoms were hard-reset to template coords
                # Therefore the unmatched slots here are the "transported
                # previous coords" to be used as the next step's unmatched
                # mean source.
                if init_only_expanded is not None and unmatched_mode == "com_carry":
                    unmatched_source_coords = atom_coords.clone()
                # 'free' mode: no carry — unmatched_source_coords stays None.

        if grad_logger is not None:
            grad_logger.save()
            grad_logger.print_summary()

        # ===================================================================
        # Stage 2: Boundary Refinement
        # ===================================================================
        # Two modes (selected by self.boundary_refinement_target):
        #   "protein"          — PATCHR polymer-only port. ±N residues from
        #                         template/generated transitions, ligand
        #                         excluded. Original PATCHR policy.
        #   "ligand_unmatched" — ligand-aware: ligand unmatched atoms
        #                         + protein atoms within `cutoff` Å of any
        #                         unmatched ligand atom in the post-Stage1
        #                         coords. Targets the partial-anchor LP failure
        #                         mode: clash + tail geometry cleanup without
        #                         CCD ideal bias or self-reinforcement.
        # ===================================================================
        # Resolve Stage 2 config: env-var BOLTZ_INPAINT_STAGE2 overrides class
        # attribute defaults. Class default is enabled=False — so by default
        # Stage 2 only runs if either (a) the env-var sets target, or (b) the
        # caller passes boundary_refinement_enabled=True at construction time.
        _stage2_env = _read_stage2_config()
        if _stage2_env is not None:
            _stage2_active = True
            _s2_target = _stage2_env.get("target", self.boundary_refinement_target)
            _s2_window = int(_stage2_env.get("window", self.boundary_refinement_window))
            _s2_sigma_start = float(
                _stage2_env.get("sigma_start", self.boundary_refinement_sigma_start)
            )
            _s2_steps = int(_stage2_env.get("steps", self.boundary_refinement_steps))
            _s2_cutoff = float(
                _stage2_env.get("cutoff", self.boundary_refinement_ligand_cutoff)
            )
            _s2_region_mode = bool(int(_stage2_env.get(
                "region_mode", int(self.boundary_refinement_inpainting_region_mode)
            )))
        else:
            _stage2_active = self.boundary_refinement_enabled
            _s2_target = self.boundary_refinement_target
            _s2_window = self.boundary_refinement_window
            _s2_sigma_start = self.boundary_refinement_sigma_start
            _s2_steps = self.boundary_refinement_steps
            _s2_cutoff = self.boundary_refinement_ligand_cutoff
            _s2_region_mode = self.boundary_refinement_inpainting_region_mode

        # FK steering's final-step multinomial can collapse the particle axis
        # (multiplicity → num_replicas). Re-derive multiplicity AND shape here so
        # Stage 2 expansions of input-side tensors (inpainting_template_mask,
        # mol_type, modified, etc.) and the Stage 2 noise tensor
        # `torch.randn(shape, ...)` at L~1645 match current atom_coords.shape[0].
        multiplicity = atom_coords.shape[0]
        shape = (atom_coords.shape[0], atom_coords.shape[1], 3)

        if enable_inpainting and _stage2_active:
            target = _s2_target
            print(
                f"\n[Stage 2 BoundaryRefinement] target={target}, "
                f"window=±{_s2_window} res, "
                f"σ_start={_s2_sigma_start} Å, "
                f"steps={_s2_steps}, "
                f"region_mode={_s2_region_mode}"
            )

            # ---- Build refinement mask (target-dependent) -------------------
            if target == "protein":
                # PATCHR polymer-only: residue boundary ±window, intersect with
                # PROTEIN-only and exclude PTM (modified) residues.
                boundary_region_mask = get_boundary_region_mask(
                    inpainting_template_mask.repeat_interleave(multiplicity, 0),
                    feats,
                    boundary_window=_s2_window,
                )
                if "mol_type" in feats and "atom_to_token" in feats:
                    a2t = feats["atom_to_token"].float()
                    mt = feats["mol_type"].float()
                    atom_type = torch.bmm(a2t, mt.unsqueeze(-1)).squeeze(-1)
                    protein_atom_mask = atom_type == const.chain_type_ids["PROTEIN"]
                    protein_atom_mask = protein_atom_mask.repeat_interleave(multiplicity, 0)
                    boundary_region_mask = boundary_region_mask & protein_atom_mask
                if "modified" in feats and feats.get("modified") is not None:
                    a2t = feats["atom_to_token"].float()
                    mod = feats["modified"].float()
                    if mod.dim() == 1:
                        mod = mod.unsqueeze(0)
                    atom_modified = (
                        torch.bmm(a2t, mod.unsqueeze(-1)).squeeze(-1) > 0
                    ).repeat_interleave(multiplicity, 0)
                    boundary_region_mask = boundary_region_mask & (~atom_modified)
                if _s2_region_mode:
                    inpainting_region_mask = ~inpainting_template_mask.repeat_interleave(
                        multiplicity, 0
                    )
                    boundary_region_mask = boundary_region_mask & inpainting_region_mask
            elif target == "ligand_unmatched":
                # ligand-aware mask:
                #   refine_mask = ligand_unmatched_mask
                #               | (protein atoms within cutoff Å of any unmatched
                #                  ligand atom in post-Stage1 coords)
                if init_only_expanded is None or not init_only_expanded.any():
                    print(
                        "[Stage 2] target='ligand_unmatched' but no unmatched "
                        "ligand atoms — skipping refinement."
                    )
                    boundary_region_mask = torch.zeros_like(atom_mask, dtype=torch.bool)
                else:
                    if "mol_type" not in feats or "atom_to_token" not in feats:
                        raise RuntimeError(
                            "boundary_refinement_target='ligand_unmatched' requires "
                            "feats['mol_type'] and feats['atom_to_token']."
                        )
                    a2t = feats["atom_to_token"].float()
                    mt = feats["mol_type"].float()
                    atom_type = torch.bmm(a2t, mt.unsqueeze(-1)).squeeze(-1)
                    protein_atom_mask = (
                        atom_type == const.chain_type_ids["PROTEIN"]
                    ).repeat_interleave(multiplicity, 0)
                    # Distance-based close-protein mask: per-batch pairwise.
                    cutoff = float(_s2_cutoff)
                    close_protein_mask = torch.zeros_like(atom_mask, dtype=torch.bool)
                    for b in range(atom_coords.shape[0]):
                        lig_idx = torch.where(init_only_expanded[b])[0]
                        prot_idx = torch.where(protein_atom_mask[b])[0]
                        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                            continue
                        lig_xyz = atom_coords[b, lig_idx, :].float()
                        prot_xyz = atom_coords[b, prot_idx, :].float()
                        # (n_prot, n_lig)
                        diff = prot_xyz[:, None, :] - lig_xyz[None, :, :]
                        dist = diff.pow(2).sum(dim=-1).sqrt()
                        # protein atoms with ANY close ligand neighbour
                        prot_close = (dist <= cutoff).any(dim=1)
                        close_protein_mask[b, prot_idx[prot_close]] = True
                    boundary_region_mask = init_only_expanded.bool() | close_protein_mask
                    n_lig = int(init_only_expanded.sum().item())
                    n_close = int(close_protein_mask.sum().item())
                    print(
                        f"[Stage 2 ligand_unmatched] mask: ligand_unmatched={n_lig} "
                        f"+ close_protein(@{cutoff:.1f}Å)={n_close}"
                    )
            elif target == "unified":
                # PATCHR-aware ligand-extended Stage 2 (§ 12.5):
                #   refine_mask = (PATCHR protein boundary window, polymer-only,
                #                  PTM-excluded, optionally inpainting-region-only)
                #               | ligand_unmatched_mask
                #               | (protein atoms within `cutoff` Å of any unmatched
                #                  ligand atom in post-Stage1 coords)
                # Rationale: PATCHR original handles polymer boundary only; LP
                # variant requires the matched↔unmatched ligand boundary to be
                # refined together with the nearby protein. Single fused mask
                # avoids per-target sampler reruns.
                # ----- protein boundary window (same logic as target='protein')
                prot_boundary = get_boundary_region_mask(
                    inpainting_template_mask.repeat_interleave(multiplicity, 0),
                    feats,
                    boundary_window=_s2_window,
                )
                if "mol_type" in feats and "atom_to_token" in feats:
                    a2t = feats["atom_to_token"].float()
                    mt = feats["mol_type"].float()
                    atom_type = torch.bmm(a2t, mt.unsqueeze(-1)).squeeze(-1)
                    protein_atom_mask_u = (
                        atom_type == const.chain_type_ids["PROTEIN"]
                    ).repeat_interleave(multiplicity, 0)
                    prot_boundary = prot_boundary & protein_atom_mask_u
                else:
                    protein_atom_mask_u = torch.zeros_like(atom_mask, dtype=torch.bool)
                if "modified" in feats and feats.get("modified") is not None:
                    a2t = feats["atom_to_token"].float()
                    mod = feats["modified"].float()
                    if mod.dim() == 1:
                        mod = mod.unsqueeze(0)
                    atom_modified = (
                        torch.bmm(a2t, mod.unsqueeze(-1)).squeeze(-1) > 0
                    ).repeat_interleave(multiplicity, 0)
                    prot_boundary = prot_boundary & (~atom_modified)
                if _s2_region_mode:
                    inp_region = ~inpainting_template_mask.repeat_interleave(
                        multiplicity, 0
                    )
                    prot_boundary = prot_boundary & inp_region

                # ----- ligand unmatched + close protein (target='ligand_unmatched')
                lig_unm = torch.zeros_like(atom_mask, dtype=torch.bool)
                close_prot = torch.zeros_like(atom_mask, dtype=torch.bool)
                if init_only_expanded is not None and init_only_expanded.any():
                    lig_unm = init_only_expanded.bool()
                    cutoff = float(_s2_cutoff)
                    for b in range(atom_coords.shape[0]):
                        lig_idx = torch.where(init_only_expanded[b])[0]
                        prot_idx = torch.where(protein_atom_mask_u[b])[0]
                        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                            continue
                        lig_xyz = atom_coords[b, lig_idx, :].float()
                        prot_xyz = atom_coords[b, prot_idx, :].float()
                        diff = prot_xyz[:, None, :] - lig_xyz[None, :, :]
                        dist = diff.pow(2).sum(dim=-1).sqrt()
                        prot_close = (dist <= cutoff).any(dim=1)
                        close_prot[b, prot_idx[prot_close]] = True

                boundary_region_mask = prot_boundary | lig_unm | close_prot
                n_pb = int(prot_boundary.sum().item())
                n_lu = int(lig_unm.sum().item())
                n_cp = int(close_prot.sum().item())
                print(
                    f"[Stage 2 unified] mask: prot_boundary={n_pb} "
                    f"+ ligand_unmatched={n_lu} "
                    f"+ close_protein(@{_s2_cutoff:.1f}Å)={n_cp}"
                )
            else:
                raise ValueError(
                    f"boundary_refinement_target={target!r} not supported. "
                    "Valid: 'protein' | 'ligand_unmatched' | 'unified'."
                )

            boundary_region_mask = boundary_region_mask & atom_mask.bool()
            boundary_atom_count = int(boundary_region_mask[0].sum().item())
            total_atom_count = int(atom_mask[0].sum().item())
            print(
                f"[Stage 2] refine atoms: {boundary_atom_count} / {total_atom_count}"
            )

            if boundary_atom_count > 0:
                # ---- Refinement schedule ------------------------------------
                refinement_template_mask = ~boundary_region_mask
                refinement_template_coords = atom_coords.clone()  # fixed source

                refinement_sigmas = self.sample_schedule(
                    num_sampling_steps=_s2_steps,
                    sigma_max_override=_s2_sigma_start / self.sigma_data,
                )
                refinement_gammas = torch.where(
                    refinement_sigmas > self.gamma_min, self.gamma_0, 0.0
                )
                init_refinement_sigma = refinement_sigmas[0]

                # Add init noise ONLY to refinement atoms.
                boundary_noise = init_refinement_sigma * torch.randn_like(atom_coords)
                atom_coords_refinement = atom_coords.clone()
                atom_coords_refinement[boundary_region_mask] = (
                    atom_coords[boundary_region_mask]
                    + boundary_noise[boundary_region_mask]
                )

                _dbg_pre = atom_coords[0].clone()

                refinement_schedule = list(
                    zip(refinement_sigmas[:-1], refinement_sigmas[1:], refinement_gammas[1:])
                )
                atom_coords_denoised_ref = None

                for r_step, (sigma_tm_t, sigma_t_t, gamma_t) in enumerate(refinement_schedule):
                    sigma_from = float(sigma_tm_t)
                    sigma_to = float(sigma_t_t)
                    gamma_r = float(gamma_t)

                    # Match noise level on FIXED region every step (PATCHR pattern).
                    if self.template_noise_injection:
                        fixed_noise = torch.randn_like(refinement_template_coords) * sigma_from
                        atom_coords_refinement[refinement_template_mask] = (
                            refinement_template_coords[refinement_template_mask]
                            + fixed_noise[refinement_template_mask]
                        )

                    t_hat = sigma_from * (1 + gamma_r)
                    noise_var = (self.noise_scale ** 2) * (t_hat ** 2 - sigma_from ** 2)
                    eps = sqrt(max(noise_var, 0.0)) * torch.randn(shape, device=self.device)
                    atom_coords_noisy_ref = atom_coords_refinement + eps

                    with torch.no_grad():
                        # Forward pass (single chunk; multiplicity already small here)
                        atom_coords_denoised_ref = self.preconditioned_network_forward(
                            atom_coords_noisy_ref,
                            t_hat,
                            network_condition_kwargs=dict(
                                multiplicity=atom_coords_noisy_ref.shape[0],
                                **{k: v for k, v in network_condition_kwargs.items()
                                   if k != "multiplicity"},
                            ),
                        )

                        if self.alignment_reverse_diff:
                            with torch.autocast("cuda", enabled=False):
                                noisy_aligned, R_r, src_c_r, tgt_c_r = weighted_rigid_align(
                                    atom_coords_noisy_ref.float(),
                                    atom_coords_denoised_ref.float(),
                                    atom_mask.float(),
                                    atom_mask.float(),
                                    return_transform=True,
                                )
                                refinement_template_coords = apply_rigid_transform(
                                    refinement_template_coords.float(),
                                    R_r, src_c_r, tgt_c_r,
                                ).to(atom_coords_noisy_ref)
                                atom_coords_noisy_ref = noisy_aligned.to(
                                    atom_coords_denoised_ref
                                )

                        denoised_over_sigma = (
                            atom_coords_noisy_ref - atom_coords_denoised_ref
                        ) / t_hat
                        atom_coords_refinement = (
                            atom_coords_noisy_ref
                            + step_scale * (sigma_to - t_hat) * denoised_over_sigma
                        )

                # Combine: fixed atoms come from refinement_template_coords
                # (rigid-aligned); refine atoms come from refinement output.
                atom_coords_final = refinement_template_coords.clone()
                atom_coords_final[boundary_region_mask] = atom_coords_refinement[
                    boundary_region_mask
                ]

                _dbg_post = atom_coords_final[0]
                disp = (_dbg_post.float() - _dbg_pre.float()).norm(dim=-1)
                bnd_disp = disp[boundary_region_mask[0]]
                fix_disp = disp[~boundary_region_mask[0]]
                print(
                    f"[Stage 2] displacement (pre→post): "
                    f"refine mean={float(bnd_disp.mean()):.3f}Å "
                    f"max={float(bnd_disp.max()):.3f}Å, "
                    f"fixed mean={float(fix_disp.mean()):.3f}Å"
                )

                atom_coords = atom_coords_final
                template_coords_expanded = refinement_template_coords

        result = dict(sample_atom_coords=atom_coords, diff_token_repr=token_repr)
        if trajectory_collector is not None:
            result.update(trajectory_collector.get_results())
        return result

    def loss_weight(self, sigma):
        return (sigma**2 + self.sigma_data**2) / ((sigma * self.sigma_data) ** 2)

    def noise_distribution(self, batch_size):
        return (
            self.sigma_data
            * (
                self.P_mean
                + self.P_std * torch.randn((batch_size,), device=self.device)
            ).exp()
        )

    def forward(
        self,
        s_inputs,
        s_trunk,
        feats,
        diffusion_conditioning,
        multiplicity=1,
    ):
        # training diffusion step
        batch_size = feats["coords"].shape[0] // multiplicity

        if self.synchronize_sigmas:
            sigmas = self.noise_distribution(batch_size).repeat_interleave(
                multiplicity, 0
            )
        else:
            sigmas = self.noise_distribution(batch_size * multiplicity)
        padded_sigmas = rearrange(sigmas, "b -> b 1 1")

        atom_coords = feats["coords"]

        atom_mask = feats["atom_pad_mask"]
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        atom_coords = center_random_augmentation(
            atom_coords, atom_mask, augmentation=self.coordinate_augmentation
        )

        noise = torch.randn_like(atom_coords)
        noised_atom_coords = atom_coords + padded_sigmas * noise

        denoised_atom_coords = self.preconditioned_network_forward(
            noised_atom_coords,
            sigmas,
            network_condition_kwargs={
                "s_inputs": s_inputs,
                "s_trunk": s_trunk,
                "feats": feats,
                "multiplicity": multiplicity,
                "diffusion_conditioning": diffusion_conditioning,
            },
        )

        return {
            "denoised_atom_coords": denoised_atom_coords,
            "sigmas": sigmas,
            "aligned_true_atom_coords": atom_coords,
        }

    def compute_loss(
        self,
        feats,
        out_dict,
        add_smooth_lddt_loss=True,
        nucleotide_loss_weight=5.0,
        ligand_loss_weight=10.0,
        multiplicity=1,
        filter_by_plddt=0.0,
    ):
        with torch.autocast("cuda", enabled=False):
            denoised_atom_coords = out_dict["denoised_atom_coords"].float()
            sigmas = out_dict["sigmas"].float()

            resolved_atom_mask_uni = feats["atom_resolved_mask"].float()

            if filter_by_plddt > 0:
                plddt_mask = feats["plddt"] > filter_by_plddt
                resolved_atom_mask_uni = resolved_atom_mask_uni * plddt_mask.float()

            resolved_atom_mask = resolved_atom_mask_uni.repeat_interleave(
                multiplicity, 0
            )

            align_weights = denoised_atom_coords.new_ones(denoised_atom_coords.shape[:2])
            atom_type = (
                torch.bmm(
                    feats["atom_to_token"].float(),
                    feats["mol_type"].unsqueeze(-1).float(),
                )
                .squeeze(-1)
                .long()
            )
            atom_type_mult = atom_type.repeat_interleave(multiplicity, 0)

            align_weights = (
                align_weights
                * (
                    1
                    + nucleotide_loss_weight
                    * (
                        torch.eq(atom_type_mult, const.chain_type_ids["DNA"]).float()
                        + torch.eq(atom_type_mult, const.chain_type_ids["RNA"]).float()
                    )
                    + ligand_loss_weight
                    * torch.eq(
                        atom_type_mult, const.chain_type_ids["NONPOLYMER"]
                    ).float()
                ).float()
            )

            atom_coords = out_dict["aligned_true_atom_coords"].float()
            atom_coords_aligned_ground_truth = weighted_rigid_align(
                atom_coords.detach(),
                denoised_atom_coords.detach(),
                align_weights.detach(),
                mask=feats["atom_resolved_mask"]
                .float()
                .repeat_interleave(multiplicity, 0)
                .detach(),
            )

            # Cast back
            atom_coords_aligned_ground_truth = atom_coords_aligned_ground_truth.to(
                denoised_atom_coords
            )

            # weighted MSE loss of denoised atom positions
            mse_loss = (
                (denoised_atom_coords - atom_coords_aligned_ground_truth) ** 2
            ).sum(dim=-1)
            mse_loss = torch.sum(
                mse_loss * align_weights * resolved_atom_mask, dim=-1
            ) / (torch.sum(3 * align_weights * resolved_atom_mask, dim=-1) + 1e-5)

            # weight by sigma factor
            loss_weights = self.loss_weight(sigmas)
            mse_loss = (mse_loss * loss_weights).mean()

            total_loss = mse_loss

            # proposed auxiliary smooth lddt loss
            lddt_loss = self.zero
            if add_smooth_lddt_loss:
                lddt_loss = smooth_lddt_loss(
                    denoised_atom_coords,
                    feats["coords"],
                    torch.eq(atom_type, const.chain_type_ids["DNA"]).float()
                    + torch.eq(atom_type, const.chain_type_ids["RNA"]).float(),
                    coords_mask=resolved_atom_mask_uni,
                    multiplicity=multiplicity,
                )

                total_loss = total_loss + lddt_loss

            loss_breakdown = {
                "mse_loss": mse_loss,
                "smooth_lddt_loss": lddt_loss,
            }

        return {"loss": total_loss, "loss_breakdown": loss_breakdown}
