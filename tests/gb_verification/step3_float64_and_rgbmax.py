"""
Step 3: Isolate the 0.046 kcal/mol difference.
Test two hypotheses:
  A) float32 vs float64 precision
  B) rgbmax=25.0 cutoff (AMBER skips pairs > rgbmax + sj)

Uses the same coordinates/parameters as step2.
"""

import json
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
    # Parse fixed-width format (e.g., "5E16.8" → width=16, count=5)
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


def compute_gb_energy_manual(coords, intrinsic_radii, charges, pair_i, pair_j, distances, dtype):
    """Manually compute GB energy to control dtype throughout."""
    device = coords.device
    n_atoms = coords.shape[0]
    eps = 1e-8

    # HCT descreening
    rho = intrinsic_radii - 0.09
    screen = torch.zeros_like(intrinsic_radii)
    for rv, sv in GBSolvationCalculator._RADIUS_TO_SCREEN.items():
        mask = torch.abs(intrinsic_radii - rv) < 0.01
        screen = torch.where(mask, torch.tensor(sv, device=device, dtype=dtype), screen)
    # Fallback
    screen = torch.where(screen == 0, torch.tensor(0.80, device=device, dtype=dtype), screen)
    scaled_rho = screen * rho

    I_i = GBSolvationCalculator._hct_integral_pairs(
        pair_i, pair_j, distances, rho, scaled_rho, n_atoms
    )
    R_i = GBSolvationCalculator._obc2_rescale(rho, I_i, intrinsic_radii)
    energy = GBSolvationCalculator.compute_gb_energy(
        pair_i, pair_j, distances, R_i, charges
    )
    return energy.item(), R_i


def main():
    workdir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(workdir, "trp_cage.prmtop")) as f:
        prmtop_content = f.read()

    radii = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "RADII")])
    screen_amber = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "SCREEN")])
    charges_amber = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "CHARGE")])
    charges = charges_amber / 18.2223
    n_atoms = len(radii)

    coords_np, _ = parse_inpcrd(os.path.join(workdir, "trp_cage.inpcrd"))

    AMBER_EGB = -386.2765

    # Generate all pairs
    pair_i_list, pair_j_list = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pair_i_list.append(i)
            pair_j_list.append(j)

    device = torch.device("cpu")

    print("=" * 60)
    print("  Hypothesis A: float32 vs float64")
    print("=" * 60)

    for dtype_name, dtype in [("float32", torch.float32), ("float64", torch.float64)]:
        coords = torch.tensor(coords_np, dtype=dtype, device=device)
        ir = torch.tensor(radii, dtype=dtype, device=device)
        ch = torch.tensor(charges, dtype=dtype, device=device)
        pi = torch.tensor(pair_i_list, dtype=torch.long, device=device)
        pj = torch.tensor(pair_j_list, dtype=torch.long, device=device)
        diff = coords[pi] - coords[pj]
        dist = torch.norm(diff, dim=-1)

        energy, born_r = compute_gb_energy_manual(coords, ir, ch, pi, pj, dist, dtype)
        print(f"  {dtype_name}: EGB = {energy:.4f}  diff = {energy - AMBER_EGB:.4f} ({abs(energy-AMBER_EGB)/abs(AMBER_EGB)*100:.4f}%)")
        print(f"    Born radii: min={born_r.min():.6f} max={born_r.max():.6f} mean={born_r.mean():.6f}")

    print()
    print("=" * 60)
    print("  Hypothesis B: rgbmax=25.0 cutoff")
    print("=" * 60)

    for rgbmax in [None, 25.0, 50.0]:
        dtype = torch.float64
        coords = torch.tensor(coords_np, dtype=dtype, device=device)
        ir = torch.tensor(radii, dtype=dtype, device=device)
        ch = torch.tensor(charges, dtype=dtype, device=device)

        diff_all = coords.unsqueeze(0) - coords.unsqueeze(1)  # (N, N, 3)
        dist_all = torch.norm(diff_all, dim=-1)  # (N, N)

        pi_list, pj_list = [], []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                d = dist_all[i, j].item()
                if rgbmax is not None:
                    # AMBER: skip if dij > rgbmax + max(sj, si)
                    # For descreening integral: each atom has its own scaled radius
                    # Simplification: use rgbmax as hard cutoff
                    si = screen_amber[i] * (radii[i] - 0.09)
                    sj = screen_amber[j] * (radii[j] - 0.09)
                    max_s = max(si, sj)
                    if d > rgbmax + max_s:
                        continue
                pi_list.append(i)
                pj_list.append(j)

        pi = torch.tensor(pi_list, dtype=torch.long, device=device)
        pj = torch.tensor(pj_list, dtype=torch.long, device=device)
        diff = coords[pi] - coords[pj]
        dist = torch.norm(diff, dim=-1)

        label = f"rgbmax={rgbmax}" if rgbmax else "no cutoff"
        energy, born_r = compute_gb_energy_manual(coords, ir, ch, pi, pj, dist, dtype)
        print(f"  {label:>20}: EGB = {energy:.4f}  diff = {energy - AMBER_EGB:.4f}  pairs={pi.numel()}")

    print()
    print("=" * 60)
    print("  Deep overlap statistics")
    print("=" * 60)

    dtype = torch.float64
    coords = torch.tensor(coords_np, dtype=dtype, device=device)
    ir = torch.tensor(radii, dtype=dtype, device=device)
    pi = torch.tensor(pair_i_list, dtype=torch.long, device=device)
    pj = torch.tensor(pair_j_list, dtype=torch.long, device=device)
    diff = coords[pi] - coords[pj]
    dist = torch.norm(diff, dim=-1)

    rho = ir - 0.09
    screen_t = torch.zeros_like(ir)
    for rv, sv in GBSolvationCalculator._RADIUS_TO_SCREEN.items():
        mask = torch.abs(ir - rv) < 0.01
        screen_t = torch.where(mask, torch.tensor(sv, device=device, dtype=dtype), screen_t)
    screen_t = torch.where(screen_t == 0, torch.tensor(0.80, device=device, dtype=dtype), screen_t)
    scaled_rho = screen_t * rho

    # Check for each direction (j→i and i→j)
    for label, src, dst in [("j→i", pj, pi), ("i→j", pi, pj)]:
        rho_dst = rho[dst]
        sr_src = scaled_rho[src]
        r = dist

        # Case A: j engulfs i
        engulfs = sr_src >= (r + rho_dst)
        n_engulfs = engulfs.sum().item()

        # Case B: i engulfs j
        i_engulfs = rho_dst >= (r + sr_src)
        n_i_engulfs = i_engulfs.sum().item()

        print(f"  {label}: engulfs={n_engulfs}, i_engulfs_j={n_i_engulfs} (out of {dist.numel()} pairs)")

    print(f"\n  AMBER sander EGB: {AMBER_EGB:.4f}")


if __name__ == "__main__":
    main()
