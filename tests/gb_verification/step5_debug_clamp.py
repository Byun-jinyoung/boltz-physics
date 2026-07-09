"""
Step 5: Debug the 0.05x compact case.
Check if H clamp(min=0) is removing valid contributions.
Also compare Born radii directly.
"""

import sys
import os
import re

import torch
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from boltz.model.potentials.amber.nonbonded.gb_solvation_calculator import GBSolvationCalculator


def parse_inpcrd(filename):
    with open(filename) as f:
        lines = f.readlines()
    n_atoms = int(lines[1].split()[0])
    coords = []
    for line in lines[2:]:
        for i in range(0, len(line.rstrip()), 12):
            val = line[i:i+12].strip()
            if val:
                coords.append(float(val))
    return np.array(coords[:n_atoms * 3]).reshape(n_atoms, 3), n_atoms


def parse_prmtop_section(content, flag):
    pattern = rf'%FLAG {flag}\s*\n%FORMAT\(([^)]+)\)\s*\n(.*?)(?=%FLAG|\Z)'
    m = re.search(pattern, content, re.DOTALL)
    if not m:
        return []
    fmt_str = m.group(1)
    data_str = m.group(2)
    fmt_match = re.match(r'(\d+)[EeFf](\d+)', fmt_str)
    if fmt_match:
        width = int(fmt_match.group(2))
        values = []
        for line in data_str.split('\n'):
            if not line.strip():
                continue
            for i in range(0, len(line), width):
                val = line[i:i+width].strip()
                if val:
                    values.append(val)
        return values
    return data_str.split()


def hct_with_debug(pair_i, pair_j, distances, rho, scaled_rho, n_atoms, clamp_h=True):
    """HCT integral with debug counters."""
    device = pair_i.device
    dtype = rho.dtype
    eps = 1e-8

    r = torch.clamp(distances, min=eps)
    r2 = r * r

    I_i = torch.zeros(n_atoms, device=device, dtype=dtype)

    stats = {"standard": 0, "partial": 0, "deep": 0, "skip": 0,
             "h_negative_count": 0, "h_negative_sum": 0.0}

    for src, dst in [(pair_j, pair_i), (pair_i, pair_j)]:
        ri = rho[dst]
        sj = scaled_rho[src]
        sj2 = sj * sj
        ri1i = 1.0 / torch.clamp(ri, min=eps)
        r_inv = 1.0 / r
        U = r + sj
        inv_U = 1.0 / torch.clamp(U, min=eps)

        is_standard = r > (ri + sj)
        is_partial = (~is_standard) & (r > torch.abs(ri - sj))
        is_deep = (~is_standard) & (~is_partial) & (ri < sj)
        is_skip = (~is_standard) & (~is_partial) & (~is_deep)

        stats["standard"] += is_standard.sum().item()
        stats["partial"] += is_partial.sum().item()
        stats["deep"] += is_deep.sum().item()
        stats["skip"] += is_skip.sum().item()

        H = torch.zeros_like(r)

        # Branch 3: Standard
        L_std = (r - sj).clamp(min=eps)
        log_LU_std = torch.log(torch.clamp(L_std / U, min=eps))
        r2_minus_sj2_std = (r2 - sj2).clamp(min=eps)
        H_std = 0.5 * (sj / r2_minus_sj2_std + 0.5 * r_inv * log_LU_std)
        H = torch.where(is_standard, H_std, H)

        # Branch 4: Partial overlap
        log_ri_over_U = torch.log(torch.clamp(ri / U, min=eps))
        theta = 0.5 * ri1i * r_inv * (r2 + ri * ri - sj2)
        H_part = 0.25 * (ri1i * (2.0 - theta) - inv_U + r_inv * log_ri_over_U)
        H = torch.where(is_partial, H_part, H)

        # Branch 5: Deep overlap
        L_deep = (sj - r).clamp(min=eps)
        log_LU_deep = torch.log(torch.clamp(L_deep / U, min=eps))
        r2_minus_sj2_deep = torch.where(
            torch.abs(r2 - sj2) < eps,
            torch.full_like(r2, -eps),
            r2 - sj2,
        )
        H_deep = 0.5 * (sj / r2_minus_sj2_deep + 2.0 * ri1i + 0.5 * r_inv * log_LU_deep)
        H = torch.where(is_deep, H_deep, H)

        # Count negatives before clamping
        neg_mask = H < 0
        stats["h_negative_count"] += neg_mask.sum().item()
        stats["h_negative_sum"] += H[neg_mask].sum().item()

        if clamp_h:
            H = torch.clamp(H, min=0.0)

        I_i = I_i.scatter_add(0, dst, H)

    return I_i, stats


def main():
    workdir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(workdir, "trp_cage.prmtop")) as f:
        prmtop_content = f.read()

    radii = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "RADII")])
    charges_amber = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "CHARGE")])
    charges = charges_amber / 18.2223
    n_atoms = len(radii)

    coords_orig, _ = parse_inpcrd(os.path.join(workdir, "trp_cage.inpcrd"))

    device = torch.device("cpu")
    dtype = torch.float64

    # Generate pairs
    pi_list, pj_list = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pi_list.append(i)
            pj_list.append(j)
    pi = torch.tensor(pi_list, dtype=torch.long, device=device)
    pj = torch.tensor(pj_list, dtype=torch.long, device=device)

    ir = torch.tensor(radii, dtype=dtype, device=device)
    ch = torch.tensor(charges, dtype=dtype, device=device)
    rho = ir - 0.09
    screen = torch.zeros_like(ir)
    for rv, sv in GBSolvationCalculator._RADIUS_TO_SCREEN.items():
        mask = torch.abs(ir - rv) < 0.01
        screen = torch.where(mask, torch.tensor(sv, device=device, dtype=dtype), screen)
    screen = torch.where(screen == 0, torch.tensor(0.80, device=device, dtype=dtype), screen)
    scaled_rho = screen * rho

    AMBER_EGB = {
        "original": -386.2765,
        "0.3x": -72.0025,
        "0.1x": -115.0127,
        "0.05x": -558.0286,
    }

    for label, scale in [("original", 1.0), ("0.3x", 0.3), ("0.1x", 0.1), ("0.05x", 0.05)]:
        print(f"\n{'='*60}")
        print(f"  {label} (scale={scale})")
        print(f"{'='*60}")

        centroid = coords_orig.mean(axis=0)
        if scale == 1.0:
            coords_np = coords_orig
        else:
            coords_np = centroid + (coords_orig - centroid) * scale

        coords = torch.tensor(coords_np, dtype=dtype, device=device)
        diff = coords[pi] - coords[pj]
        dist = torch.norm(diff, dim=-1)

        print(f"  Distance range: {dist.min():.4f} - {dist.max():.4f} Å")

        # With clamp
        I_i_clamped, stats_c = hct_with_debug(pi, pj, dist, rho, scaled_rho, n_atoms, clamp_h=True)
        R_i_clamped = GBSolvationCalculator._obc2_rescale(rho.float(), I_i_clamped.float(), ir.float()).double()
        E_clamped = GBSolvationCalculator.compute_gb_energy(pi, pj, dist.float(), R_i_clamped.float(), ch.float()).item()

        # Without clamp
        I_i_unclamped, stats_u = hct_with_debug(pi, pj, dist, rho, scaled_rho, n_atoms, clamp_h=False)
        R_i_unclamped = GBSolvationCalculator._obc2_rescale(rho.float(), I_i_unclamped.float(), ir.float()).double()
        E_unclamped = GBSolvationCalculator.compute_gb_energy(pi, pj, dist.float(), R_i_unclamped.float(), ch.float()).item()

        amber = AMBER_EGB[label]

        print(f"\n  Branch counts: std={stats_c['standard']} partial={stats_c['partial']} "
              f"deep={stats_c['deep']} skip={stats_c['skip']}")
        print(f"  H negative: count={stats_c['h_negative_count']} sum={stats_c['h_negative_sum']:.4f}")

        print(f"\n  {'':>25} {'Clamped':>12} {'Unclamped':>12} {'AMBER':>12}")
        print(f"  {'I_i mean':>25} {I_i_clamped.mean():.6f} {I_i_unclamped.mean():>12.6f}")
        print(f"  {'I_i max':>25} {I_i_clamped.max():.6f} {I_i_unclamped.max():>12.6f}")
        print(f"  {'Born radii min':>25} {R_i_clamped.min():.6f} {R_i_unclamped.min():>12.6f}")
        print(f"  {'Born radii mean':>25} {R_i_clamped.mean():.6f} {R_i_unclamped.mean():>12.6f}")
        print(f"  {'Born radii max':>25} {R_i_clamped.max():.6f} {R_i_unclamped.max():>12.6f}")
        print(f"  {'Energy':>25} {E_clamped:>12.4f} {E_unclamped:>12.4f} {amber:>12.4f}")
        print(f"  {'Diff from AMBER':>25} {E_clamped-amber:>12.4f} {E_unclamped-amber:>12.4f}")


if __name__ == "__main__":
    main()
