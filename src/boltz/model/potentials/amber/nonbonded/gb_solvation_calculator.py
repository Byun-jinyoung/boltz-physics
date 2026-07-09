"""
AMBER Generalized Born OBC II (igb=5) solvation energy calculator.

Implements the Still equation with HCT pairwise descreening and OBC II
rescaling for effective Born radii. Used as a classifier guidance potential
in Boltz-2 diffusion sampling.

Pair-based design: Reuses _get_base_pairs(skip_exclusions=True) from
AmberNonbondedPotential to get neighbor-list pairs within cutoff, avoiding
O(N²) full distance matrix. GB needs all pairs (no bonded exclusions)
because Born radii depend on every nearby atom including 1-2 and 1-3.

References:
    - Onufriev et al. (2004) Proteins 55:383-394 (OBC II, igb=5)
    - Still et al. (1990) JACS 112:6127-6129 (GB kernel)
    - Hawkins et al. (1996) Chem Phys Lett 246:122-129 (HCT descreening)
"""

import os
from typing import Tuple

import torch

_GB_DEBUG = os.environ.get("BOLTZ_GB_DEBUG", "0") == "1"


class GBSolvationCalculator:
    """AMBER GB OBC II (igb=5) solvation energy calculator.

    All methods are static. Coordinates are in Angstroms, energies in kcal/mol.

    Uses pair-based input (pair_i, pair_j, distances) from neighbor search
    with skip_exclusions=True, instead of building a full N×N distance matrix.
    """

    # Physical constants
    EPS_IN = 1.0        # solute dielectric
    EPS_OUT = 78.5      # water dielectric
    OFFSET = 0.09       # Å (OBC offset for adjusted radii)
    COULOMB_CONST = 332.0637  # kcal·Å/(mol·e²)

    # OBC II rescaling parameters (igb=5)
    ALPHA = 1.0
    BETA = 0.8
    GAMMA = 4.85

    # Screening factors (mbondi2 radii set)
    # Key: intrinsic radius (Å) → screening factor
    # Verified against %FLAG SCREEN in mpro chain_A.prmtop
    _RADIUS_TO_SCREEN = {
        0.80: 0.85,  # H (HO/HS types: -OH/-SH hydrogens)
        1.20: 0.85,  # H
        1.30: 0.85,  # H bonded to N
        1.50: 0.85,  # O
        1.55: 0.79,  # N
        1.70: 0.72,  # C
        1.80: 0.96,  # S
        1.85: 0.86,  # P
    }
    _DEFAULT_SCREEN = 0.80  # fallback for unknown radii
    RGBMAX = 25.0  # Å, GB radius cutoff (AMBER default)

    # Taylor expansion coefficients for Branch 2 integral (gb_ene.F90:2034-2038)
    _TA = 1.0 / 3.0
    _TB = 2.0 / 5.0
    _TC = 3.0 / 7.0
    _TD = 4.0 / 9.0
    _TDD = 5.0 / 11.0

    # Taylor expansion coefficients for Branch 2 derivative (gb_ene.F90:758-762)
    _TE = 4.0 / 3.0
    _TF = 12.0 / 5.0
    _TG = 24.0 / 7.0
    _TH = 40.0 / 9.0
    _THH = 60.0 / 11.0

    @staticmethod
    def _get_screening_factors(
        intrinsic_radii: torch.Tensor,
    ) -> torch.Tensor:
        """Map intrinsic Born radii to OBC screening factors.

        Uses radius value → element → screening factor lookup.
        mbondi2 radii are element-specific, so the mapping is unambiguous
        for standard protein atoms (H, C, N, O, S).

        Args:
            intrinsic_radii: (N,) cpptraj GBradius values [Å]

        Returns:
            (N,) screening factors
        """
        device = intrinsic_radii.device
        dtype = intrinsic_radii.dtype
        screen = torch.full_like(intrinsic_radii, GBSolvationCalculator._DEFAULT_SCREEN)

        for radius_val, s_val in GBSolvationCalculator._RADIUS_TO_SCREEN.items():
            mask = torch.abs(intrinsic_radii - radius_val) < 0.01
            screen = torch.where(mask, torch.tensor(s_val, device=device, dtype=dtype), screen)

        return screen

    @staticmethod
    def _hct_integral_pairs(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        rho: torch.Tensor,
        scaled_rho: torch.Tensor,
        n_atoms: int,
        rgbmax: float = 25.0,
    ) -> torch.Tensor:
        """Compute HCT pairwise descreening integral using AMBER branch structure.

        Implements all 6 branches per AMBER pmemd gb_ene.F90:2184-2232:
          Branch 1: rgbmax boundary smooth cutoff (dij > rgbmax - sj)
          Branch 2: Taylor expansion (dij > 4*sj, performance optimization)
          Branch 3: Standard (dij > ri + sj)
          Branch 4: Partial overlap (dij > |ri - sj|)
          Branch 5: Deep overlap (ri < sj, j engulfs i)
          Branch 6: Skip (ri >= sj, i engulfs j)

        I_i = sum_{j in pairs(i)} H(rho_i, S_j * rho_j, r_ij)

        Supports batch input: distances can be (n_pairs,) or (batch, n_pairs).
        Topology tensors (rho, scaled_rho) are (N,) and broadcast across batch.

        Args:
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            rho: (N,) adjusted radii (intrinsic - offset) for all atoms
            scaled_rho: (N,) S_j * rho_j for all atoms
            n_atoms: total number of atoms N
            rgbmax: GB radius cutoff [Å] (default 25.0, AMBER default)

        Returns:
            I_i: (N,) or (batch, N) descreening integral for each atom
        """
        device = pair_i.device
        dtype = rho.dtype
        eps = 1e-8

        rgbmax1i = 1.0 / rgbmax
        rgbmax2i = rgbmax1i * rgbmax1i

        # Normalize to batch: (n_pairs,) → (1, n_pairs)
        had_batch = distances.dim() > 1
        if not had_batch:
            distances = distances.unsqueeze(0)
        batch_size = distances.shape[0]

        r = torch.clamp(distances, min=eps)  # (batch, n_pairs)
        r2 = r * r

        I_i = torch.zeros(batch_size, n_atoms, device=device, dtype=dtype)

        for src, dst in [(pair_j, pair_i), (pair_i, pair_j)]:
            # src descreens dst: atom src descreens atom dst
            # AMBER notation: ri = rho_dst, sj = scaled_rho_src
            ri = rho[dst]              # (n_pairs,) adjusted radius of destination
            sj = scaled_rho[src]       # (n_pairs,) S_j * rho_j of source
            sj2 = sj * sj
            ri1i = 1.0 / torch.clamp(ri, min=eps)  # 1/ri
            r_inv = 1.0 / r                          # 1/dij (batch, n_pairs)
            r2_inv = r_inv * r_inv                    # 1/dij²
            U = r + sj                                # upper bound
            inv_U = 1.0 / torch.clamp(U, min=eps)

            # Branch conditions (AMBER gb_ene.F90:2184-2232)
            # Outermost: dij <= rgbmax + sj (else skip entirely)
            in_range = r <= (rgbmax + sj)

            is_b1 = in_range & (r > (rgbmax - sj))
            remaining = in_range & (~is_b1)
            is_b2 = remaining & (r > 4.0 * sj)
            remaining2 = remaining & (~is_b2)
            is_standard = remaining2 & (r > (ri + sj))
            remaining3 = remaining2 & (~is_standard)
            is_partial = remaining3 & (r > torch.abs(ri - sj))
            remaining4 = remaining3 & (~is_partial)
            is_deep = remaining4 & (ri < sj)
            # is_skip (branch 6): everything else → H = 0

            # Initialize H to zero (branch 6 / out-of-range default)
            H = torch.zeros_like(r)

            # --- Branch 1: rgbmax boundary (rgbmax-sj < dij <= rgbmax+sj) ---
            # AMBER gb_ene.F90:2188-2191
            # H = 0.125/dij * (1 + 2*dij*uij + (1/rgbmax²)*(r²-4*rgbmax*dij-sj²)
            #                   + 2*log((dij-sj)/rgbmax))
            # where uij = 1/(dij-sj)
            L_b1 = (r - sj).clamp(min=eps)
            uij = 1.0 / L_b1  # 1/(dij - sj)
            H_b1 = 0.125 * r_inv * (
                1.0 + 2.0 * r * uij
                + rgbmax2i * (r2 - 4.0 * rgbmax * r - sj2)
                + 2.0 * torch.log(torch.clamp(L_b1 * rgbmax1i, min=eps))
            )
            H = torch.where(is_b1, H_b1, H)

            # --- Branch 2: Taylor expansion (4*sj < dij <= rgbmax-sj) ---
            # AMBER gb_ene.F90:2196-2199
            # tmpsd = sj²/dij², dumbo = ta + tmpsd*(tb + tmpsd*(tc + tmpsd*(td + tmpsd*tdd)))
            # H = tmpsd * sj / dij² * dumbo
            ta = GBSolvationCalculator._TA
            tb = GBSolvationCalculator._TB
            tc = GBSolvationCalculator._TC
            td = GBSolvationCalculator._TD
            tdd = GBSolvationCalculator._TDD
            tmpsd = sj2 * r2_inv  # sj²/dij²
            dumbo = ta + tmpsd * (tb + tmpsd * (tc + tmpsd * (td + tmpsd * tdd)))
            H_b2 = tmpsd * sj * r2_inv * dumbo
            H = torch.where(is_b2, H_b2, H)

            # --- Branch 3: Standard (dij > ri + sj) ---
            # AMBER gb_ene.F90:2207-2208
            L_std = (r - sj).clamp(min=eps)
            log_LU_std = torch.log(torch.clamp(L_std / U, min=eps))
            r2_minus_sj2_std = (r2 - sj2).clamp(min=eps)
            H_std = 0.5 * (sj / r2_minus_sj2_std + 0.5 * r_inv * log_LU_std)
            H = torch.where(is_standard, H_std, H)

            # --- Branch 4: Partial overlap (dij > |ri - sj|, dij <= ri + sj) ---
            # AMBER gb_ene.F90:2215-2217
            log_ri_over_U = torch.log(torch.clamp(ri / U, min=eps))
            theta = 0.5 * ri1i * r_inv * (r2 + ri * ri - sj2)
            H_part = 0.25 * (ri1i * (2.0 - theta) - inv_U + r_inv * log_ri_over_U)
            H = torch.where(is_partial, H_part, H)

            # --- Branch 5: Deep overlap (ri < sj, dij <= sj - ri) ---
            # AMBER gb_ene.F90:2223-2225
            L_deep = (sj - r).clamp(min=eps)
            log_LU_deep = torch.log(torch.clamp(L_deep / U, min=eps))
            r2_minus_sj2_deep = torch.where(
                torch.abs(r2 - sj2) < eps,
                torch.full_like(r2, -eps),
                r2 - sj2,
            )
            H_deep = 0.5 * (sj / r2_minus_sj2_deep + 2.0 * ri1i + 0.5 * r_inv * log_LU_deep)
            H = torch.where(is_deep, H_deep, H)

            # Clamp to non-negative (unphysical negative descreening)
            H = torch.clamp(H, min=0.0)

            # Accumulate: I_dst += H via functional scatter_add (autograd-compatible).
            dst_expanded = dst.unsqueeze(0).expand(batch_size, -1)  # (batch, n_pairs)
            I_i = I_i + torch.zeros(batch_size, n_atoms, device=device, dtype=dtype).scatter_add(1, dst_expanded, H)

        if not had_batch:
            I_i = I_i.squeeze(0)

        return I_i

    @staticmethod
    def _obc2_rescale(
        rho_i: torch.Tensor,
        I_i: torch.Tensor,
        intrinsic_radii: torch.Tensor,
    ) -> torch.Tensor:
        """OBC II rescaling: convert HCT integral to effective Born radii.

        R_i^{-1} = ρ̃_i^{-1} - r_i^{-1} * tanh(α*ψ - β*ψ² + γ*ψ³)

        where ρ̃_i = adjusted radius, r_i = intrinsic radius.
        Note: the first term uses adjusted (ρ̃), the second uses intrinsic (r).
        Ref: Onufriev 2004 Eq.6, AMBER gb_ene.F90:2756-2757.

        Args:
            rho_i: (N,) adjusted radii (intrinsic - offset)
            I_i: (N,) HCT descreening integrals
            intrinsic_radii: (N,) original Born radii before offset

        Returns:
            R_i: (N,) effective Born radii
        """
        psi = rho_i * I_i
        psi = torch.clamp(psi, min=-10.0, max=10.0)

        tanh_arg = (
            GBSolvationCalculator.ALPHA * psi
            - GBSolvationCalculator.BETA * psi ** 2
            + GBSolvationCalculator.GAMMA * psi ** 3
        )
        tanh_val = torch.tanh(tanh_arg)

        inv_rho = 1.0 / torch.clamp(rho_i, min=0.01)
        inv_intrinsic = 1.0 / torch.clamp(intrinsic_radii, min=0.01)
        inv_R = inv_rho - inv_intrinsic * tanh_val

        R_i = 1.0 / torch.clamp(inv_R, min=0.01)
        R_i = torch.clamp(R_i, min=0.1)

        return R_i

    @staticmethod
    def compute_born_radii(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        intrinsic_radii: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """Compute effective Born radii using HCT + OBC II with pair-based input.

        Supports batch input: distances can be (n_pairs,) or (batch, n_pairs).
        Returns (N,) or (batch, N) accordingly.

        Args:
            pair_i: (n_pairs,) first atom indices (from neighbor search, no exclusions)
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            intrinsic_radii: (N,) cpptraj GBradius values [Å]
            n_atoms: total number of atoms N

        Returns:
            R_i: (N,) or (batch, N) effective Born radii [Å]
        """
        rho = intrinsic_radii - GBSolvationCalculator.OFFSET
        screen_factors = GBSolvationCalculator._get_screening_factors(intrinsic_radii)
        scaled_rho = screen_factors * rho

        I_i = GBSolvationCalculator._hct_integral_pairs(
            pair_i, pair_j, distances, rho, scaled_rho, n_atoms,
            rgbmax=GBSolvationCalculator.RGBMAX,
        )

        R_i = GBSolvationCalculator._obc2_rescale(rho, I_i, intrinsic_radii)

        return R_i

    @staticmethod
    def compute_gb_energy(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        born_radii: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        """Compute GB electrostatic solvation energy via Still equation.

        E_GB = -0.5 * (1/eps_in - 1/eps_out) * sum_{pairs} q_i*q_j / f_GB
        Plus self-energy terms for each atom.

        Supports batch input: distances (batch, n_pairs) and born_radii (batch, N).
        Topology tensor charges is (N,) and broadcasts across batch.

        Args:
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            born_radii: (N,) or (batch, N) effective Born radii [Å]
            charges: (N,) partial charges [e]

        Returns:
            Scalar or (batch,) GB energy [kcal/mol]
        """
        eps = 1e-8
        dielectric_factor = -0.5 * (
            1.0 / GBSolvationCalculator.EPS_IN - 1.0 / GBSolvationCalculator.EPS_OUT
        )

        # Normalize to batch
        had_batch = distances.dim() > 1
        if not had_batch:
            distances = distances.unsqueeze(0)    # (1, n_pairs)
            born_radii = born_radii.unsqueeze(0)  # (1, N)

        # --- Self-energy: E_self = prefactor * sum_i q_i² / R_i ---
        # charges: (N,), born_radii: (batch, N) → broadcasting → (batch, N)
        self_energy = GBSolvationCalculator.COULOMB_CONST * dielectric_factor * (
            charges ** 2 / torch.clamp(born_radii, min=eps)
        ).sum(dim=-1)  # (batch,)

        # --- Pairwise energy (off-diagonal, upper triangle) ---
        if pair_i.numel() == 0:
            if not had_batch:
                self_energy = self_energy.squeeze(0)
            return self_energy

        r = distances  # (batch, n_pairs)
        r_sq = r ** 2

        R_i = born_radii[:, pair_i]  # (batch, n_pairs)
        R_j = born_radii[:, pair_j]  # (batch, n_pairs)
        R_ij = R_i * R_j

        # GB kernel: f_GB = sqrt(r² + R_i*R_j*exp(-r²/(4*R_i*R_j)))
        exp_arg = -r_sq / (4.0 * torch.clamp(R_ij, min=eps))
        f_GB = torch.sqrt(torch.clamp(r_sq + R_ij * torch.exp(exp_arg), min=eps))

        q_ij = charges[pair_i] * charges[pair_j]  # (n_pairs,) — topology

        # Each upper-triangle pair counted once → multiply by 2 for full sum
        # (dielectric_factor already has the 0.5)
        pair_energy = GBSolvationCalculator.COULOMB_CONST * dielectric_factor * q_ij / f_GB
        off_diag_energy = pair_energy.sum(dim=-1) * 2.0  # (batch,)

        # Total: -0.5 * (1/ein - 1/eout) is already in dielectric_factor,
        # and we multiply off-diagonal by 2 to account for both (i,j) and (j,i)
        # This is equivalent to: -0.5 * sum_{all i,j} = -0.5 * (diag + 2*upper_tri)
        total_energy = self_energy + off_diag_energy  # (batch,)

        if not had_batch:
            total_energy = total_energy.squeeze(0)

        return total_energy

    # ==================================================================
    # Analytical gradient methods (Tasks 2-5)
    # ==================================================================

    @staticmethod
    def _compute_born_forces(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        born_radii: torch.Tensor,
        charges: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """Compute dE/dR_i (derivative of GB energy w.r.t. each Born radius).

        This is the "bornForces" accumulator in AMBER terminology:
        bornForces[k] = dE_self/dR_k + Σ_{pairs involving k} dE_pair/dR_k

        Supports batch: distances (batch, n_pairs), born_radii (batch, N).
        Topology: charges (N,) broadcasts across batch.

        Args:
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            born_radii: (N,) or (batch, N) effective Born radii [Å]
            charges: (N,) partial charges [e]
            n_atoms: total number of atoms N

        Returns:
            bornForces: (N,) or (batch, N) dE/dR_i [kcal/mol/Å]
        """
        eps = 1e-8
        C = GBSolvationCalculator.COULOMB_CONST
        df = -0.5 * (
            1.0 / GBSolvationCalculator.EPS_IN
            - 1.0 / GBSolvationCalculator.EPS_OUT
        )

        # Normalize to batch
        had_batch = distances.dim() > 1
        if not had_batch:
            distances = distances.unsqueeze(0)      # (1, n_pairs)
            born_radii = born_radii.unsqueeze(0)    # (1, N)
        batch_size = distances.shape[0]

        # --- Self-energy contribution: dE_self/dR_k = -C×df×q_k²/R_k² ---
        born_forces = -C * df * (charges ** 2) / torch.clamp(born_radii ** 2, min=eps)
        # (batch, N) via broadcasting: charges (N,), born_radii (batch, N)

        # --- Pair energy contribution ---
        if pair_i.numel() > 0:
            R_i_pair = born_radii[:, pair_i]    # (batch, n_pairs)
            R_j_pair = born_radii[:, pair_j]    # (batch, n_pairs)
            R_ij = R_i_pair * R_j_pair          # (batch, n_pairs)

            r = distances                        # (batch, n_pairs)
            r_sq = r ** 2
            D = r_sq / (4.0 * torch.clamp(R_ij, min=eps))
            exp_D = torch.exp(-D)

            f_GB_sq = r_sq + R_ij * exp_D
            f_GB = torch.sqrt(torch.clamp(f_GB_sq, min=eps))
            f_GB_cubed = f_GB * f_GB_sq         # f_GB³ = f_GB × f_GB²

            q_ij = charges[pair_i] * charges[pair_j]  # (n_pairs,) topology

            # Common factor: -C×df×q_ij×exp(-D)×(1+D)/f_GB³
            common = -C * df * q_ij * exp_D * (1.0 + D) / torch.clamp(f_GB_cubed, min=eps)
            # (batch, n_pairs) via broadcasting

            # dE/dR_i for pair: common × R_j
            dE_dR_i = common * R_j_pair  # (batch, n_pairs)
            # dE/dR_j for pair: common × R_i
            dE_dR_j = common * R_i_pair  # (batch, n_pairs)

            # Accumulate via scatter_add_
            idx_i = pair_i.unsqueeze(0).expand(batch_size, -1)  # (batch, n_pairs)
            idx_j = pair_j.unsqueeze(0).expand(batch_size, -1)  # (batch, n_pairs)
            born_forces.scatter_add_(1, idx_i, dE_dR_i)
            born_forces.scatter_add_(1, idx_j, dE_dR_j)

        if not had_batch:
            born_forces = born_forces.squeeze(0)

        return born_forces

    @staticmethod
    def _compute_obc_chain_factor(
        rho_i: torch.Tensor,
        I_i: torch.Tensor,
        intrinsic_radii: torch.Tensor,
        born_radii: torch.Tensor,
    ) -> torch.Tensor:
        """Compute OBC II chain rule factor: dR_i/dI_i.

        obcChain_i = R_i² × ρ_i × sech²(arg_i) × (α - 2β×ψ_i + 3γ×ψ_i²) / r_intrinsic_i

        Converts bornForces (dE/dR) to effective force acting through the
        HCT descreening integral.

        Supports batch: I_i (batch, N), born_radii (batch, N).
        Topology: rho_i (N,), intrinsic_radii (N,) broadcast.

        Args:
            rho_i: (N,) adjusted radii (intrinsic - offset)
            I_i: (N,) or (batch, N) HCT descreening integrals
            intrinsic_radii: (N,) original Born radii
            born_radii: (N,) or (batch, N) effective Born radii from OBC II

        Returns:
            obcChain: (N,) or (batch, N) chain rule factor dR/dI
        """
        alpha = GBSolvationCalculator.ALPHA
        beta = GBSolvationCalculator.BETA
        gamma = GBSolvationCalculator.GAMMA

        psi = rho_i * I_i  # broadcasting: (N,) × (batch, N) → (batch, N)
        psi = torch.clamp(psi, min=-10.0, max=10.0)

        arg = alpha * psi - beta * psi ** 2 + gamma * psi ** 3
        tanh_val = torch.tanh(arg)
        sech2 = 1.0 - tanh_val ** 2  # sech²(arg)

        d_arg_d_psi = alpha - 2.0 * beta * psi + 3.0 * gamma * psi ** 2

        inv_intrinsic = 1.0 / torch.clamp(intrinsic_radii, min=0.01)

        obc_chain = born_radii ** 2 * rho_i * sech2 * d_arg_d_psi * inv_intrinsic
        # (batch, N) × (N,) × (batch, N) × (batch, N) × (N,) → (batch, N)

        return obc_chain

    @staticmethod
    def _hct_derivative_pairs(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        rho: torch.Tensor,
        scaled_rho: torch.Tensor,
        rgbmax: float = 25.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute dH/dr for HCT descreening integral (all 6 branches).

        For each pair (a,b), computes two derivatives:
        - dH_fwd: dH(ρ_a, S_b×ρ_b, r)/dr  (b descreens a, pair_j descreens pair_i)
        - dH_rev: dH(ρ_b, S_a×ρ_a, r)/dr  (a descreens b, pair_i descreens pair_j)

        All 6 branches matching _hct_integral_pairs (AMBER pmemd gb_ene.F90:1268-1313):
          Branch 1: rgbmax boundary smooth cutoff
          Branch 2: Taylor expansion
          Branch 3: Standard (r > ri + sj)
          Branch 4: Partial overlap (r > |ri - sj|)
          Branch 5: Deep overlap (ri < sj)
          Branch 6: Skip (ri >= sj) → dH/dr = 0

        AMBER convention: datmp = (1/r) * (dH/dr), so dH/dr = r * datmp.

        Supports batch: distances (n_pairs,) or (batch, n_pairs).
        Topology: rho (N,), scaled_rho (N,) broadcast.

        Args:
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            rho: (N,) adjusted radii (intrinsic - offset)
            scaled_rho: (N,) S_j × rho_j for all atoms
            rgbmax: GB radius cutoff [Å] (default 25.0, AMBER default)

        Returns:
            dH_dr_fwd: (n_pairs,) or (batch, n_pairs) — b descreens a
            dH_dr_rev: (n_pairs,) or (batch, n_pairs) — a descreens b
        """
        eps = 1e-8

        rgbmax1i = 1.0 / rgbmax
        rgbmax2i = rgbmax1i * rgbmax1i

        # Normalize to batch
        had_batch = distances.dim() > 1
        if not had_batch:
            distances = distances.unsqueeze(0)  # (1, n_pairs)
        batch_size = distances.shape[0]

        r = torch.clamp(distances, min=eps)  # (batch, n_pairs)
        r2 = r * r

        results = []
        for src, dst in [(pair_j, pair_i), (pair_i, pair_j)]:
            # src descreens dst: ri = rho[dst], sj = scaled_rho[src]
            ri = rho[dst]              # (n_pairs,) adjusted radius of destination
            sj = scaled_rho[src]       # (n_pairs,) S_j × rho_j of source
            sj2 = sj * sj
            ri1i = 1.0 / torch.clamp(ri, min=eps)
            r_inv = 1.0 / r           # (batch, n_pairs)
            r2_inv = r_inv * r_inv     # 1/r²
            r3_inv = r2_inv * r_inv    # 1/r³
            U = r + sj                 # upper bound
            inv_U = 1.0 / torch.clamp(U, min=eps)
            inv_U2 = inv_U * inv_U     # 1/U²

            # Branch conditions (same as _hct_integral_pairs)
            in_range = r <= (rgbmax + sj)
            is_b1 = in_range & (r > (rgbmax - sj))
            remaining = in_range & (~is_b1)
            is_b2 = remaining & (r > 4.0 * sj)
            remaining2 = remaining & (~is_b2)
            is_standard = remaining2 & (r > (ri + sj))
            remaining3 = remaining2 & (~is_standard)
            is_partial = remaining3 & (r > torch.abs(ri - sj))
            remaining4 = remaining3 & (~is_partial)
            is_deep = remaining4 & (ri < sj)
            # is_skip: default (dH/dr = 0)

            dH_dr = torch.zeros_like(r)

            # --- Branch 1: rgbmax boundary derivative ---
            # AMBER gb_ene.F90:1278-1280
            # datmp_amber = 0.125/r³ * ((r²+sj²)*(temp1²-rgbmax2i) - 2*log(rgbmax*temp1))
            # AMBER convention: datmp = -(1/r)*dH/dr → dH/dr = -r*datmp_amber
            L_b1 = (r - sj).clamp(min=eps)
            temp1 = 1.0 / L_b1  # 1/(dij - sj)
            temp1_sq = temp1 * temp1
            datmp_b1 = 0.125 * r3_inv * (
                (r2 + sj2) * (temp1_sq - rgbmax2i)
                - 2.0 * torch.log(torch.clamp(rgbmax * temp1, min=eps))
            )
            dH_b1 = -r * datmp_b1  # sign: AMBER datmp = -(1/r)*dH/dr
            dH_dr = torch.where(is_b1, dH_b1, dH_dr)

            # --- Branch 2: Taylor expansion derivative ---
            # AMBER gb_ene.F90:1284-1286
            # datmp_amber = tmpsd * sj / r⁴ * dumbo (AMBER convention: datmp = -(1/r)*dH/dr)
            # dH/dr = -r * datmp_amber
            te = GBSolvationCalculator._TE
            tf = GBSolvationCalculator._TF
            tg = GBSolvationCalculator._TG
            th = GBSolvationCalculator._TH
            thh = GBSolvationCalculator._THH
            tmpsd = sj2 * r2_inv
            dumbo_d = te + tmpsd * (tf + tmpsd * (tg + tmpsd * (th + tmpsd * thh)))
            r4_inv = r2_inv * r2_inv
            datmp_b2 = tmpsd * sj * r4_inv * dumbo_d
            dH_b2 = -r * datmp_b2  # sign: AMBER datmp = -(1/r)*dH/dr
            dH_dr = torch.where(is_b2, dH_b2, dH_dr)

            # --- Branch 3: Standard (r > ri + sj) ---
            L_std = torch.clamp(r - sj, min=eps)
            r2_minus_sj2_std = torch.where(
                torch.abs(r2 - sj2) < eps,
                torch.full_like(r2, eps),
                r2 - sj2,
            )
            inv_r2msj2_std = 1.0 / r2_minus_sj2_std
            log_L_U_std = torch.log(torch.clamp(L_std * inv_U, min=eps))

            dH_std = 0.5 * (
                -2.0 * r * sj * inv_r2msj2_std * inv_r2msj2_std
                - 0.5 * log_L_U_std * r2_inv
                + sj * r_inv * inv_r2msj2_std
            )
            dH_dr = torch.where(is_standard, dH_std, dH_dr)

            # --- Branch 4: Partial overlap (|ri-sj| < r ≤ ri+sj) ---
            log_ri_U = torch.log(torch.clamp(ri * inv_U, min=eps))
            d_theta = 0.5 * ri1i * r2_inv * (r2 - ri * ri + sj2)

            dH_part = 0.25 * (
                -ri1i * d_theta
                + inv_U2
                - log_ri_U * r2_inv
                - r_inv * inv_U
            )
            dH_dr = torch.where(is_partial, dH_part, dH_dr)

            # --- Branch 5: Deep overlap (ri < sj, r ≤ sj-ri) ---
            L_deep = torch.clamp(sj - r, min=eps)
            log_L_U_deep = torch.log(torch.clamp(L_deep * inv_U, min=eps))

            r2_minus_sj2_deep = torch.where(
                torch.abs(r2 - sj2) < eps,
                torch.full_like(r2, -eps),
                r2 - sj2,
            )
            inv_r2msj2_deep = 1.0 / r2_minus_sj2_deep

            dH_deep = 0.5 * (
                -2.0 * r * sj * inv_r2msj2_deep * inv_r2msj2_deep
                - 0.5 * log_L_U_deep * r2_inv
                + sj * r_inv * inv_r2msj2_deep
            )
            dH_dr = torch.where(is_deep, dH_deep, dH_dr)

            # H clamp consistency: where H < 0, dH/dr = 0
            # Recompute H values to check clamp (Branches 1/2 always have H >= 0)
            H_std = 0.5 * (sj / r2_minus_sj2_std + 0.5 * r_inv * log_L_U_std)
            H_part = 0.25 * (ri1i * (2.0 - 0.5 * ri1i * r_inv * (r2 + ri * ri - sj2))
                             - inv_U + r_inv * log_ri_U)
            H_deep = 0.5 * (sj / r2_minus_sj2_deep + 2.0 * ri1i + 0.5 * r_inv * log_L_U_deep)
            H_check = torch.zeros_like(r)
            H_check = torch.where(is_standard, H_std, H_check)
            H_check = torch.where(is_partial, H_part, H_check)
            H_check = torch.where(is_deep, H_deep, H_check)
            # Branch 1/2: H is always non-negative, so set H_check > 0 for them
            H_check = torch.where(is_b1 | is_b2, torch.ones_like(H_check), H_check)
            # Zero out derivative where H was clamped to 0
            dH_dr = torch.where(H_check < 0, torch.zeros_like(dH_dr), dH_dr)

            results.append(dH_dr)

        dH_dr_fwd = results[0]  # pair_j descreens pair_i
        dH_dr_rev = results[1]  # pair_i descreens pair_j

        if not had_batch:
            dH_dr_fwd = dH_dr_fwd.squeeze(0)
            dH_dr_rev = dH_dr_rev.squeeze(0)

        return dH_dr_fwd, dH_dr_rev

    @staticmethod
    def compute_gb_gradient(
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        distances: torch.Tensor,
        r_ij: torch.Tensor,
        intrinsic_radii: torch.Tensor,
        charges: torch.Tensor,
        n_atoms: int,
        n_heavy: int,
    ):
        """Compute GB energy gradient analytically (no autograd).

        Implements AMBER's 2-loop analytical gradient structure:
        1. Direct pairwise forces from Still equation
        2. Chain rule forces through Born radii (HCT integral derivatives)

        All force contributions from pair (a,b) are along r_hat_ab,
        so they sum into a single scalar per pair → Newton's 3rd Law guaranteed.

        Supports batch: distances (batch, n_pairs), r_ij (batch, n_pairs, 3).
        Topology: intrinsic_radii (N,), charges (N,) broadcast.

        Args:
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            distances: (n_pairs,) or (batch, n_pairs) pairwise distances [Å]
            r_ij: (n_pairs, 3) or (batch, n_pairs, 3) distance vectors
            intrinsic_radii: (N,) cpptraj GBradius [Å]
            charges: (N,) partial charges [e]
            n_atoms: total number of atoms N (heavy + hydrogen)
            n_heavy: number of heavy atoms

        Returns:
            RawPairGradient with:
              grad_pair_i: (batch, n_pairs, 3) gradient on atom i
              grad_pair_j: (batch, n_pairs, 3) = -grad_pair_i
              pair_i, pair_j, n_total, n_heavy, batch_size, had_batch_dim
        """
        from boltz.model.potentials.amber.nonbonded.nonbonded_pots import RawPairGradient

        eps = 1e-8
        C = GBSolvationCalculator.COULOMB_CONST
        df = -0.5 * (
            1.0 / GBSolvationCalculator.EPS_IN
            - 1.0 / GBSolvationCalculator.EPS_OUT
        )

        # --- Batch normalization ---
        had_batch_dim = distances.dim() > 1
        if not had_batch_dim:
            distances = distances.unsqueeze(0)  # (1, n_pairs)
            r_ij = r_ij.unsqueeze(0)            # (1, n_pairs, 3)
        batch_size = distances.shape[0]

        # Handle empty pairs
        if pair_i.numel() == 0:
            device = intrinsic_radii.device
            dtype = intrinsic_radii.dtype
            return RawPairGradient(
                grad_pair_i=torch.zeros(batch_size, 0, 3, device=device, dtype=dtype),
                grad_pair_j=torch.zeros(batch_size, 0, 3, device=device, dtype=dtype),
                pair_i=pair_i,
                pair_j=pair_j,
                n_total=n_atoms,
                n_heavy=n_heavy,
                batch_size=batch_size,
                had_batch_dim=had_batch_dim,
            )

        # Use float64 for analytical precision
        distances = distances.to(torch.float64)
        r_ij = r_ij.to(torch.float64)
        intrinsic_radii = intrinsic_radii.to(torch.float64)
        charges = charges.to(torch.float64)

        # === STEP 1: Compute Born radii (existing, batched) ===
        rho = intrinsic_radii - GBSolvationCalculator.OFFSET
        screen_factors = GBSolvationCalculator._get_screening_factors(intrinsic_radii)
        scaled_rho = screen_factors * rho

        I_i = GBSolvationCalculator._hct_integral_pairs(
            pair_i, pair_j, distances, rho, scaled_rho, n_atoms,
            rgbmax=GBSolvationCalculator.RGBMAX,
        )  # (batch, n_atoms)
        R_i = GBSolvationCalculator._obc2_rescale(rho, I_i, intrinsic_radii)
        # (batch, n_atoms)

        # === STEP 2: Compute bornForces (dE/dR_k) ===
        born_forces = GBSolvationCalculator._compute_born_forces(
            pair_i, pair_j, distances, R_i, charges, n_atoms
        )  # (batch, n_atoms)

        # === STEP 3: Apply OBC chain rule ===
        obc_chain = GBSolvationCalculator._compute_obc_chain_factor(
            rho, I_i, intrinsic_radii, R_i
        )  # (batch, n_atoms)
        born_forces_eff = born_forces * obc_chain  # (batch, n_atoms)

        # === STEP 4: Compute HCT derivatives ===
        dH_dr_fwd, dH_dr_rev = GBSolvationCalculator._hct_derivative_pairs(
            pair_i, pair_j, distances, rho, scaled_rho,
            rgbmax=GBSolvationCalculator.RGBMAX,
        )  # each: (batch, n_pairs)

        # === STEP 5: Compute direct dE/dr per pair ===
        r = torch.clamp(distances, min=eps)          # (batch, n_pairs)
        r_sq = r ** 2
        R_i_pair = R_i[:, pair_i]                     # (batch, n_pairs)
        R_j_pair = R_i[:, pair_j]                     # (batch, n_pairs)
        R_ij = R_i_pair * R_j_pair
        D = r_sq / (4.0 * torch.clamp(R_ij, min=eps))
        exp_D = torch.exp(-D)

        f_GB_sq = r_sq + R_ij * exp_D
        f_GB = torch.sqrt(torch.clamp(f_GB_sq, min=eps))
        f_GB_cubed = f_GB * f_GB_sq

        q_ij = charges[pair_i] * charges[pair_j]      # (n_pairs,)

        direct_dE_dr = (
            -2.0 * C * df * q_ij * r * (1.0 - exp_D / 4.0)
            / torch.clamp(f_GB_cubed, min=eps)
        )  # (batch, n_pairs)

        # === STEP 6: Sum chain rule contributions ===
        bfe_i = born_forces_eff[:, pair_i]  # (batch, n_pairs)
        bfe_j = born_forces_eff[:, pair_j]  # (batch, n_pairs)

        chain_dE_dr = bfe_i * dH_dr_fwd + bfe_j * dH_dr_rev  # (batch, n_pairs)

        # === STEP 7: Total per-pair dE/dr ===
        total_dE_dr = direct_dE_dr + chain_dE_dr  # (batch, n_pairs)

        # === STEP 8: Convert to per-pair gradient vectors ===
        distances_safe = torch.clamp(distances, min=0.1).unsqueeze(-1)  # (batch, n_pairs, 1)
        r_hat = r_ij / distances_safe                                    # (batch, n_pairs, 3)

        grad_pair_i = total_dE_dr.unsqueeze(-1) * r_hat   # (batch, n_pairs, 3)
        grad_pair_j = -grad_pair_i                          # (batch, n_pairs, 3)

        # NaN/Inf protection
        grad_pair_i = torch.nan_to_num(grad_pair_i, nan=0.0, posinf=0.0, neginf=0.0)
        grad_pair_j = torch.nan_to_num(grad_pair_j, nan=0.0, posinf=0.0, neginf=0.0)

        return RawPairGradient(
            grad_pair_i=grad_pair_i.to(torch.float32),
            grad_pair_j=grad_pair_j.to(torch.float32),
            pair_i=pair_i,
            pair_j=pair_j,
            n_total=n_atoms,
            n_heavy=n_heavy,
            batch_size=batch_size,
            had_batch_dim=had_batch_dim,
        )

    @staticmethod
    def _compute_gb_gradient_autograd(
        coords: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        intrinsic_radii: torch.Tensor,
        charges: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        """Legacy: compute GB gradient via autograd (replaced by compute_gb_gradient).

        WARNING: Requires inference_mode=False on the Lightning Trainer.
        torch.enable_grad() inside torch.inference_mode() does NOT work —
        autograd.grad() fails silently. Only use this in test contexts or
        when Trainer(inference_mode=False) is set explicitly.

        Not called from production code. Retained for cross-validation tests.

        Args:
            coords: (N, 3) atom coordinates [Å]
            pair_i: (n_pairs,) first atom indices
            pair_j: (n_pairs,) second atom indices
            intrinsic_radii: (N,) cpptraj GBradius [Å]
            charges: (N,) partial charges [e]
            n_atoms: total number of atoms N

        Returns:
            (N, 3) per-atom gradient [kcal/mol/Å]
        """
        # Edge case: no pairs → self-energy only, no pairwise gradient
        if pair_i.numel() == 0:
            return torch.zeros(n_atoms, 3, device=coords.device, dtype=torch.float32)

        # Re-enable grad inside torch.no_grad() context (diffusion sampling loop)
        with torch.enable_grad():
            coords_grad = coords.detach().to(torch.float32).requires_grad_(True)

            # Ensure topology tensors are float32 for autograd compatibility
            intrinsic_radii = intrinsic_radii.to(torch.float32)
            charges = charges.to(torch.float32)

            # Recompute distances from coords (for autograd graph)
            diff = coords_grad[pair_i] - coords_grad[pair_j]  # (n_pairs, 3)
            distances = torch.norm(diff, dim=-1)               # (n_pairs,)

            # Forward: Born radii → energy
            R_i = GBSolvationCalculator.compute_born_radii(
                pair_i, pair_j, distances, intrinsic_radii, n_atoms
            )
            energy = GBSolvationCalculator.compute_gb_energy(
                pair_i, pair_j, distances, R_i, charges
            )

            if _GB_DEBUG:
                # Diagnostic: decompose energy into self vs pair (outside autograd graph)
                with torch.no_grad():
                    _df = -0.5 * (1.0 / GBSolvationCalculator.EPS_IN - 1.0 / GBSolvationCalculator.EPS_OUT)
                    _self_e = (GBSolvationCalculator.COULOMB_CONST * _df * (charges**2 / R_i.clamp(min=1e-8))).sum()
                    _r_sq = distances**2
                    _R_ij = R_i[pair_i] * R_i[pair_j]
                    _f_GB = torch.sqrt((_r_sq + _R_ij * torch.exp(-_r_sq / (4.0 * _R_ij.clamp(min=1e-8)))).clamp(min=1e-8))
                    _q_ij = charges[pair_i] * charges[pair_j]
                    _pair_e = (GBSolvationCalculator.COULOMB_CONST * _df * _q_ij / _f_GB).sum() * 2.0
                    # Born radii stats for charged atoms (physically meaningful subset)
                    _charged_mask = charges.abs() > 1e-6
                    _br_charged = R_i[_charged_mask]
                    _br_min = _br_charged.min().item() if _br_charged.numel() > 0 else float('nan')
                    _br_max = _br_charged.max().item() if _br_charged.numel() > 0 else float('nan')
                    _br_mean = _br_charged.mean().item() if _br_charged.numel() > 0 else float('nan')
                    print(f"  [GB-DIAG] energy={energy.item():.1f} self={_self_e.item():.1f} "
                          f"pair={_pair_e.item():.1f} pairs={pair_i.numel()} "
                          f"R_born(charged) min={_br_min:.3f} mean={_br_mean:.3f} max={_br_max:.3f} "
                          f"n_charged={_charged_mask.sum().item()} "
                          f"q_sum={charges.sum().item():.2f}")

            # Backward
            gradient = torch.autograd.grad(
                energy, coords_grad, create_graph=False, retain_graph=False
            )[0]

        gradient = torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)

        return gradient
