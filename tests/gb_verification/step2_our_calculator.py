"""
Step 2: Compute GB energy with our GBSolvationCalculator using the same
coordinates and parameters as AMBER sander igb=5.

Reads trp_cage.prmtop (radii, screen, charges) and trp_cage.inpcrd (coords),
then calls our calculator with NO cutoff (all pairs) to match sander's cut=9999.

Outputs:
  - Total GB energy (should match sander EGB = -386.2765)
  - Born radii statistics
  - Per-atom Born radii for detailed comparison
"""

import json
import sys
import os
import re

import torch
import numpy as np

# Add project to path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from boltz.model.potentials.amber.nonbonded.gb_solvation_calculator import GBSolvationCalculator


def parse_inpcrd(filename):
    """Parse AMBER inpcrd (rst7) file to get coordinates."""
    with open(filename) as f:
        lines = f.readlines()

    title = lines[0].strip()
    n_atoms = int(lines[1].split()[0])

    coords = []
    for line in lines[2:]:
        # Each line has up to 6 values, each 12.7f format
        for i in range(0, len(line.rstrip()), 12):
            val = line[i:i+12].strip()
            if val:
                coords.append(float(val))

    coords = np.array(coords[:n_atoms * 3]).reshape(n_atoms, 3)
    return coords, n_atoms


def parse_prmtop_section(content, flag):
    """Extract a section from AMBER prmtop file."""
    pattern = rf'%FLAG {flag}\s*\n%FORMAT\(([^)]+)\)\s*\n(.*?)(?=%FLAG|\Z)'
    m = re.search(pattern, content, re.DOTALL)
    if not m:
        return [], ""
    fmt = m.group(1)
    data = m.group(2)
    return data.split(), fmt


def main():
    workdir = os.path.dirname(os.path.abspath(__file__))

    # --- Load AMBER parameters ---
    with open(os.path.join(workdir, "trp_cage.prmtop")) as f:
        prmtop_content = f.read()

    radii_str, _ = parse_prmtop_section(prmtop_content, "RADII")
    screen_str, _ = parse_prmtop_section(prmtop_content, "SCREEN")
    charge_str, _ = parse_prmtop_section(prmtop_content, "CHARGE")
    names_str, _ = parse_prmtop_section(prmtop_content, "ATOM_NAME")

    radii = np.array([float(x) for x in radii_str])
    screen = np.array([float(x) for x in screen_str])
    # AMBER charges are in internal units (e * 18.2223)
    charges_amber = np.array([float(x) for x in charge_str])
    charges = charges_amber / 18.2223
    names = names_str[:len(radii)]

    n_atoms = len(radii)
    print(f"N_atoms = {n_atoms}")
    print(f"Radii unique = {sorted(set(f'{r:.2f}' for r in radii))}")
    print(f"Screen unique = {sorted(set(f'{s:.2f}' for s in screen))}")

    # --- Load coordinates ---
    coords_np, n_atoms_inpcrd = parse_inpcrd(os.path.join(workdir, "trp_cage.inpcrd"))
    assert n_atoms == n_atoms_inpcrd, f"Atom count mismatch: prmtop={n_atoms} inpcrd={n_atoms_inpcrd}"
    print(f"Coords shape = {coords_np.shape}")

    # --- Convert to torch (float32 — our calculator uses float32 internally) ---
    device = torch.device("cpu")
    coords = torch.tensor(coords_np, dtype=torch.float32, device=device)
    intrinsic_radii = torch.tensor(radii, dtype=torch.float32, device=device)
    charges_t = torch.tensor(charges, dtype=torch.float32, device=device)
    screen_amber = torch.tensor(screen, dtype=torch.float32, device=device)

    # --- Generate ALL pairs (no cutoff, matching sander cut=9999) ---
    pair_i_list = []
    pair_j_list = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pair_i_list.append(i)
            pair_j_list.append(j)

    pair_i = torch.tensor(pair_i_list, dtype=torch.long, device=device)
    pair_j = torch.tensor(pair_j_list, dtype=torch.long, device=device)

    # Compute distances
    diff = coords[pair_i] - coords[pair_j]
    distances = torch.norm(diff, dim=-1)

    n_pairs = pair_i.numel()
    print(f"N_pairs = {n_pairs} (expected {n_atoms*(n_atoms-1)//2})")

    # --- Check screening factor mapping ---
    print("\n=== Screening Factor Comparison ===")
    our_screen = GBSolvationCalculator._get_screening_factors(intrinsic_radii.float()).float()

    mismatches = 0
    for i in range(n_atoms):
        if abs(our_screen[i].item() - screen[i]) > 0.001:
            mismatches += 1
            if mismatches <= 10:
                print(f"  MISMATCH atom {i} ({names[i]}): "
                      f"our={our_screen[i].item():.4f} amber={screen[i]:.4f} "
                      f"radius={radii[i]:.4f}")

    if mismatches == 0:
        print("  All screening factors match!")
    else:
        print(f"  {mismatches}/{n_atoms} mismatches")

    # --- Compute Born radii with OUR code ---
    print("\n=== Born Radii (Our Calculator) ===")
    born_radii = GBSolvationCalculator.compute_born_radii(
        pair_i, pair_j, distances, intrinsic_radii.float(), n_atoms
    ).float()

    print(f"  min={born_radii.min():.4f} max={born_radii.max():.4f} "
          f"mean={born_radii.mean():.4f}")

    # --- Compute Born radii with AMBER's exact screening factors ---
    # Override our screening factors with AMBER's exact values
    print("\n=== Born Radii (AMBER screening factors) ===")
    rho = intrinsic_radii - GBSolvationCalculator.OFFSET
    scaled_rho_amber = screen_amber * rho

    I_i = GBSolvationCalculator._hct_integral_pairs(
        pair_i, pair_j, distances.float(), rho.float(), scaled_rho_amber.float(), n_atoms
    ).float()

    born_radii_amber_screen = GBSolvationCalculator._obc2_rescale(
        rho.float(), I_i.float(), intrinsic_radii.float()
    ).float()

    print(f"  min={born_radii_amber_screen.min():.4f} max={born_radii_amber_screen.max():.4f} "
          f"mean={born_radii_amber_screen.mean():.4f}")

    # --- Compute GB energy with our code (our screening) ---
    print("\n=== GB Energy Comparison ===")
    energy_ours = GBSolvationCalculator.compute_gb_energy(
        pair_i, pair_j, distances.float(), born_radii.float(), charges_t.float()
    ).item()
    print(f"  Our code (our screening):   {energy_ours:.4f} kcal/mol")

    # --- Compute GB energy with AMBER screening factors ---
    energy_amber_screen = GBSolvationCalculator.compute_gb_energy(
        pair_i, pair_j, distances.float(), born_radii_amber_screen.float(), charges_t.float()
    ).item()
    print(f"  Our code (AMBER screening): {energy_amber_screen:.4f} kcal/mol")

    # --- AMBER sander reference ---
    amber_egb = -386.2765
    print(f"  AMBER sander igb=5:         {amber_egb:.4f} kcal/mol")

    print(f"\n  Diff (our screening):   {energy_ours - amber_egb:.4f} ({abs(energy_ours - amber_egb)/abs(amber_egb)*100:.2f}%)")
    print(f"  Diff (AMBER screening): {energy_amber_screen - amber_egb:.4f} ({abs(energy_amber_screen - amber_egb)/abs(amber_egb)*100:.2f}%)")

    # --- Per-atom Born radii dump for detailed comparison ---
    print("\n=== Per-atom Born Radii (first 20) ===")
    print(f"{'idx':>4} {'name':>5} {'intrinsic':>10} {'screen':>8} "
          f"{'born_ours':>10} {'born_amb_s':>10} {'charge':>8}")
    for i in range(min(20, n_atoms)):
        print(f"{i:4d} {names[i]:>5} {radii[i]:10.4f} {screen[i]:8.4f} "
              f"{born_radii[i].item():10.4f} {born_radii_amber_screen[i].item():10.4f} "
              f"{charges[i]:8.4f}")

    # --- Save all Born radii for external comparison ---
    result = {
        "n_atoms": n_atoms,
        "n_pairs": n_pairs,
        "energy_ours": energy_ours,
        "energy_amber_screen": energy_amber_screen,
        "amber_egb": amber_egb,
        "born_radii_ours": born_radii.tolist(),
        "born_radii_amber_screen": born_radii_amber_screen.tolist(),
        "intrinsic_radii": radii.tolist(),
        "charges": charges.tolist(),
        "screen_amber": screen.tolist(),
        "screen_ours": our_screen.tolist(),
        "names": names,
    }
    with open(os.path.join(workdir, "comparison_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nFull results saved to comparison_result.json")


if __name__ == "__main__":
    main()
