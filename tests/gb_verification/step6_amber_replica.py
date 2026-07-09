"""
Step 6: Replicate AMBER's calc_born_radii algorithm EXACTLY in Python.

Compare per-atom Born radii between AMBER's algorithm and our code
to find exactly where the discrepancy lies at 0.05x scale.

AMBER pmemd gb_ene.F90 calc_born_radii logic:
  1. reff(i) = 0 for all atoms
  2. For each pair (i,j):
     Branch 1: rgbmax boundary → smooth cutoff
     Branch 2: dij > 4*sj → Taylor expansion
     Branch 3: dij > ri + sj → standard
     Branch 4: dij > |ri - sj| → partial overlap
     Branch 5: ri < sj → deep overlap (j engulfs i)
     Branch 6: else → skip
     reff(i) -= H_ij
  3. psi(i) = -ri * reff(i)  [makes psi positive]
  4. reff(i) = 1/ri - tanh(alpha*psi - beta*psi^2 + gamma*psi^3) / rborn(i)
  5. if reff(i) < 0: reff(i) = 1/30
  6. reff(i) = 1/reff(i)  → Born radius
"""

import math
import sys
import os
import re

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))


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


def amber_calc_born_radii(coords, rborn, fs, n_atoms, rgbmax=25.0):
    """Replicate AMBER pmemd calc_born_radii for igb=5 EXACTLY.

    Args:
        coords: (n_atoms, 3) coordinates
        rborn: (n_atoms,) intrinsic radii
        fs: (n_atoms,) scaled screening radii = S_i * (rborn_i - 0.09)
        rgbmax: GB radius cutoff (default 25.0)

    Returns:
        born_radii: (n_atoms,) effective Born radii
        reff_integral: (n_atoms,) accumulated integral (before OBC II)
        psi_arr: (n_atoms,) psi values
    """
    offset = 0.09
    alpha, beta, gamma = 1.0, 0.8, 4.85

    # Taylor coefficients (gb_ene.F90:2034-2038)
    ta, tb, tc, td, tdd = 1/3, 2/5, 3/7, 4/9, 5/11

    rgbmax1i = 1.0 / rgbmax
    rgbmax2i = rgbmax1i * rgbmax1i
    gb_fs_max = np.max(fs)
    rgbmaxpsmax2 = (rgbmax + gb_fs_max) ** 2

    reff = np.zeros(n_atoms, dtype=np.float64)

    branch_counts = {"b1": 0, "b2": 0, "b3": 0, "b4": 0, "b5": 0, "b6": 0, "skip_rgbmax": 0}

    for i in range(n_atoms):
        xi, yi, zi = coords[i]
        ri = rborn[i] - offset
        ri1i = 1.0 / ri
        si = fs[i]
        si2 = si * si

        for j in range(i + 1, n_atoms):
            xij = xi - coords[j, 0]
            yij = yi - coords[j, 1]
            zij = zi - coords[j, 2]
            r2 = xij*xij + yij*yij + zij*zij

            if r2 > rgbmaxpsmax2:
                branch_counts["skip_rgbmax"] += 1
                continue

            dij = math.sqrt(r2)
            dij1i = 1.0 / dij if dij > 1e-10 else 1e10

            sj = fs[j]
            sj2 = sj * sj
            rj = rborn[j] - offset
            rj1i = 1.0 / rj

            # === j descreens i ===
            if dij <= rgbmax + sj:
                if dij > rgbmax - sj:
                    # Branch 1: rgbmax boundary
                    uij = 1.0 / (dij - sj)
                    H = 0.125 * dij1i * (1.0 + 2.0 * dij * uij +
                        rgbmax2i * (r2 - 4.0 * rgbmax * dij - sj2) +
                        2.0 * math.log((dij - sj) * rgbmax1i))
                    reff[i] -= H
                    branch_counts["b1"] += 1

                elif dij > 4.0 * sj:
                    # Branch 2: Taylor expansion
                    dij2i = dij1i * dij1i
                    tmpsd = sj2 * dij2i
                    dumbo = ta + tmpsd * (tb + tmpsd * (tc + tmpsd * (td + tmpsd * tdd)))
                    H = tmpsd * sj * dij2i * dumbo
                    reff[i] -= H
                    branch_counts["b2"] += 1

                elif dij > ri + sj:
                    # Branch 3: Standard
                    L = dij - sj
                    U = dij + sj
                    H = 0.5 * (sj / (r2 - sj2) + 0.5 * dij1i * math.log(L / U))
                    reff[i] -= H
                    branch_counts["b3"] += 1

                elif dij > abs(ri - sj):
                    # Branch 4: Partial overlap
                    U = dij + sj
                    theta = 0.5 * ri1i * dij1i * (r2 + ri * ri - sj2)
                    H = 0.25 * (ri1i * (2.0 - theta) - 1.0 / U + dij1i * math.log(ri / U))
                    reff[i] -= H
                    branch_counts["b4"] += 1

                elif ri < sj:
                    # Branch 5: Deep overlap (j engulfs i)
                    L = sj - dij
                    U = dij + sj
                    H = 0.5 * (sj / (r2 - sj2) + 2.0 * ri1i + 0.5 * dij1i * math.log(L / U))
                    reff[i] -= H
                    branch_counts["b5"] += 1

                else:
                    # Branch 6: Skip (i engulfs j)
                    branch_counts["b6"] += 1

            # === i descreens j ===
            if dij <= rgbmax + si:
                if dij > rgbmax - si:
                    # Branch 1
                    uij = 1.0 / (dij - si)
                    H = 0.125 * dij1i * (1.0 + 2.0 * dij * uij +
                        rgbmax2i * (r2 - 4.0 * rgbmax * dij - si2) +
                        2.0 * math.log((dij - si) * rgbmax1i))
                    reff[j] -= H

                elif dij > 4.0 * si:
                    # Branch 2: Taylor
                    dij2i = dij1i * dij1i
                    tmpsd = si2 * dij2i
                    dumbo = ta + tmpsd * (tb + tmpsd * (tc + tmpsd * (td + tmpsd * tdd)))
                    H = tmpsd * si * dij2i * dumbo
                    reff[j] -= H

                elif dij > rj + si:
                    # Branch 3: Standard
                    L = dij - si
                    U = dij + si
                    H = 0.5 * (si / (r2 - si2) + 0.5 * dij1i * math.log(L / U))
                    reff[j] -= H

                elif dij > abs(rj - si):
                    # Branch 4: Partial overlap
                    U = dij + si
                    theta = 0.5 * rj1i * dij1i * (r2 + rj * rj - si2)
                    H = 0.25 * (rj1i * (2.0 - theta) - 1.0 / U + dij1i * math.log(rj / U))
                    reff[j] -= H

                elif rj < si:
                    # Branch 5: Deep overlap
                    L = si - dij
                    U = dij + si
                    H = 0.5 * (si / (r2 - si2) + 2.0 * rj1i + 0.5 * dij1i * math.log(L / U))
                    reff[j] -= H

                # else: Branch 6 (skip)

    # OBC II rescaling (gb_ene.F90:2344-2352)
    psi_arr = np.zeros(n_atoms, dtype=np.float64)
    born_radii = np.zeros(n_atoms, dtype=np.float64)
    reff_integral = reff.copy()  # save pre-OBC reff

    for i in range(n_atoms):
        ri = rborn[i] - offset
        ri1i = 1.0 / ri
        psi_arr[i] = -ri * reff[i]  # gb_ene.F90:2346

        # gb_ene.F90:2347-2348
        tanh_arg = (alpha + gamma * psi_arr[i]**2 - beta * psi_arr[i]) * psi_arr[i]
        # = alpha*psi - beta*psi^2 + gamma*psi^3
        tanh_val = math.tanh(tanh_arg)
        inv_R = ri1i - tanh_val / rborn[i]

        # gb_ene.F90:2350
        if inv_R < 0.0:
            inv_R = 1.0 / 30.0

        born_radii[i] = 1.0 / inv_R

    return born_radii, reff_integral, psi_arr, branch_counts


def our_calc_born_radii(coords, rborn, fs, n_atoms):
    """Our code's algorithm (from GBSolvationCalculator)."""
    import torch
    from boltz.model.potentials.amber.nonbonded.gb_solvation_calculator import GBSolvationCalculator

    device = torch.device("cpu")
    dtype = torch.float64

    coords_t = torch.tensor(coords, dtype=dtype, device=device)
    ir = torch.tensor(rborn, dtype=dtype, device=device)

    # Generate pairs
    pi_list, pj_list = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pi_list.append(i)
            pj_list.append(j)
    pi = torch.tensor(pi_list, dtype=torch.long, device=device)
    pj = torch.tensor(pj_list, dtype=torch.long, device=device)

    diff = coords_t[pi] - coords_t[pj]
    dist = torch.norm(diff, dim=-1)

    rho = ir - 0.09
    screen_t = torch.tensor(fs, dtype=dtype, device=device)  # use AMBER's exact fs values

    I_i = GBSolvationCalculator._hct_integral_pairs(pi, pj, dist, rho, screen_t, n_atoms)
    R_i = GBSolvationCalculator._obc2_rescale(rho, I_i, ir)

    return R_i.numpy(), I_i.numpy()


def compute_energy(coords, rborn, charges, born_radii, n_atoms):
    """Compute Still energy given Born radii."""
    eps_in, eps_out = 1.0, 78.5
    coulomb = 332.0637
    df = -0.5 * (1.0/eps_in - 1.0/eps_out)

    # Self energy
    self_e = coulomb * df * np.sum(charges**2 / born_radii)

    # Pair energy
    pair_e = 0.0
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dx = coords[i] - coords[j]
            r2 = np.sum(dx**2)
            r = math.sqrt(r2)

            Ri, Rj = born_radii[i], born_radii[j]
            Rij = Ri * Rj
            exp_arg = -r2 / (4.0 * Rij)
            fgb = math.sqrt(r2 + Rij * math.exp(exp_arg))

            pair_e += charges[i] * charges[j] / fgb

    pair_e *= coulomb * df * 2.0  # factor of 2 for full sum

    return self_e + pair_e, self_e, pair_e


def main():
    workdir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(workdir, "trp_cage.prmtop")) as f:
        prmtop_content = f.read()

    radii = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "RADII")])
    screen = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "SCREEN")])
    charges_amber = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "CHARGE")])
    charges = charges_amber / 18.2223
    n_atoms = len(radii)

    coords_orig, _ = parse_inpcrd(os.path.join(workdir, "trp_cage.inpcrd"))

    # Compute fs = S * rho (AMBER's pre-computed scaled radii)
    fs = screen * (radii - 0.09)

    AMBER_EGB = {
        "original": -386.2765,
        "0.3x": -72.0025,
        "0.1x": -115.0127,
        "0.05x": -558.0286,
    }

    for label, scale in [("original", 1.0), ("0.3x", 0.3), ("0.1x", 0.1), ("0.05x", 0.05)]:
        print(f"\n{'='*70}")
        print(f"  {label} (scale={scale})")
        print(f"{'='*70}")

        centroid = coords_orig.mean(axis=0)
        if scale == 1.0:
            coords = coords_orig
        else:
            coords = centroid + (coords_orig - centroid) * scale

        # AMBER replica
        amber_born, amber_reff, amber_psi, branch_counts = amber_calc_born_radii(
            coords, radii, fs, n_atoms, rgbmax=25.0
        )

        # Our code
        our_born, our_I_i = our_calc_born_radii(coords, radii, fs, n_atoms)

        # Compare integrals: AMBER reff = -sum(H), our I_i = sum(H)
        # So AMBER reff should be -our_I_i
        amber_I_i = -amber_reff  # convert to positive integral

        print(f"\n  Branch counts: {branch_counts}")

        print(f"\n  {'':>30} {'AMBER replica':>15} {'Our code':>15} {'Diff':>12}")
        print(f"  {'I_i mean':>30} {amber_I_i.mean():>15.6f} {our_I_i.mean():>15.6f} {(amber_I_i - our_I_i).mean():>12.2e}")
        print(f"  {'I_i max':>30} {amber_I_i.max():>15.6f} {our_I_i.max():>15.6f} {(amber_I_i.max() - our_I_i.max()):>12.2e}")
        print(f"  {'psi mean':>30} {amber_psi.mean():>15.6f} {(our_I_i * (radii - 0.09)).mean():>15.6f}")
        print(f"  {'psi max':>30} {amber_psi.max():>15.6f} {(our_I_i * (radii - 0.09)).max():>15.6f}")
        print(f"  {'Born radii min':>30} {amber_born.min():>15.6f} {our_born.min():>15.6f} {(amber_born.min() - our_born.min()):>12.2e}")
        print(f"  {'Born radii mean':>30} {amber_born.mean():>15.6f} {our_born.mean():>15.6f} {(amber_born.mean() - our_born.mean()):>12.2e}")
        print(f"  {'Born radii max':>30} {amber_born.max():>15.6f} {our_born.max():>15.6f} {(amber_born.max() - our_born.max()):>12.2e}")

        # Per-atom comparison: find largest Born radii differences
        br_diff = amber_born - our_born
        worst_idx = np.argsort(np.abs(br_diff))[::-1][:5]
        if np.abs(br_diff).max() > 0.01:
            print(f"\n  Worst Born radii mismatches:")
            for idx in worst_idx:
                print(f"    atom {idx}: AMBER={amber_born[idx]:.6f} ours={our_born[idx]:.6f} "
                      f"diff={br_diff[idx]:.6f} rborn={radii[idx]:.2f} "
                      f"psi_amber={amber_psi[idx]:.4f} I_i_ours={our_I_i[idx]:.4f}")

        # Energy comparison
        amber_e, amber_self, amber_pair = compute_energy(coords, radii, charges, amber_born, n_atoms)
        our_e, our_self, our_pair = compute_energy(coords, radii, charges, our_born, n_atoms)

        ref = AMBER_EGB[label]
        print(f"\n  {'':>30} {'AMBER replica':>15} {'Our code':>15} {'sander ref':>12}")
        print(f"  {'Self energy':>30} {amber_self:>15.4f} {our_self:>15.4f}")
        print(f"  {'Pair energy':>30} {amber_pair:>15.4f} {our_pair:>15.4f}")
        print(f"  {'Total energy':>30} {amber_e:>15.4f} {our_e:>15.4f} {ref:>12.4f}")
        print(f"  {'Diff from sander':>30} {amber_e - ref:>15.4f} {our_e - ref:>15.4f}")


if __name__ == "__main__":
    main()
