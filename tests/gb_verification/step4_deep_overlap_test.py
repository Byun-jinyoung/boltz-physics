"""
Step 4: Test deep overlap correction by comparing AMBER sander vs our code
on a structure where atoms are forced close together.

Strategy:
  - Load trp_cage.prmtop (304 atoms)
  - Modify inpcrd: move a few atoms very close to create deep overlap
  - Run sander igb=5 on modified coords
  - Run our calculator on same coords
  - Compare
"""

import subprocess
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


def write_inpcrd(filename, coords, title="modified"):
    n_atoms = coords.shape[0]
    with open(filename, "w") as f:
        f.write(f"{title}\n")
        f.write(f"{n_atoms:6d}\n")
        flat = coords.flatten()
        for i in range(0, len(flat), 6):
            vals = flat[i:i+6]
            line = "".join(f"{v:12.7f}" for v in vals)
            f.write(line + "\n")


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


def run_sander(workdir, prmtop, inpcrd):
    """Run sander igb=5 single-point and return EGB."""
    mdin = os.path.join(workdir, "sander_test.in")
    mdout = os.path.join(workdir, "sander_test.out")
    rst = os.path.join(workdir, "sander_test.rst7")

    with open(mdin, "w") as f:
        f.write("""single point igb=5
 &cntrl
   imin=1, maxcyc=0,
   igb=5, ntb=0,
   cut=9999.0,
   ntp=0, ntc=1, ntf=1,
 /
""")

    env = os.environ.copy()
    env["AMBERHOME"] = "/home/byun/apps/AMBER/amber18"
    env["PATH"] = env["AMBERHOME"] + "/bin:" + env.get("PATH", "")

    result = subprocess.run(
        ["sander", "-O", "-i", mdin, "-o", mdout, "-p", prmtop, "-c", inpcrd, "-r", rst],
        capture_output=True, text=True, cwd=workdir, env=env
    )

    if result.returncode != 0:
        print(f"  sander FAILED: {result.stderr[:200]}")
        return None

    with open(mdout) as f:
        for line in f:
            if "EGB" in line:
                m = re.search(r'EGB\s*=\s*([\-\d.E+]+)', line)
                if m:
                    return float(m.group(1))
    return None


def compute_our_gb(coords_np, radii, charges, rgbmax=None):
    """Compute GB energy with our calculator."""
    device = torch.device("cpu")
    dtype = torch.float64
    n_atoms = len(radii)

    coords = torch.tensor(coords_np, dtype=dtype, device=device)
    ir = torch.tensor(radii, dtype=dtype, device=device)
    ch = torch.tensor(charges, dtype=dtype, device=device)

    # Generate pairs
    pi_list, pj_list = [], []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            pi_list.append(i)
            pj_list.append(j)

    pi = torch.tensor(pi_list, dtype=torch.long, device=device)
    pj = torch.tensor(pj_list, dtype=torch.long, device=device)
    diff = coords[pi] - coords[pj]
    dist = torch.norm(diff, dim=-1)

    # Compute Born radii + energy
    rho = ir - 0.09
    screen = torch.zeros_like(ir)
    for rv, sv in GBSolvationCalculator._RADIUS_TO_SCREEN.items():
        mask = torch.abs(ir - rv) < 0.01
        screen = torch.where(mask, torch.tensor(sv, device=device, dtype=dtype), screen)
    screen = torch.where(screen == 0, torch.tensor(0.80, device=device, dtype=dtype), screen)
    scaled_rho = screen * rho

    I_i = GBSolvationCalculator._hct_integral_pairs(pi, pj, dist, rho, scaled_rho, n_atoms)
    R_i = GBSolvationCalculator._obc2_rescale(rho, I_i, ir)
    energy = GBSolvationCalculator.compute_gb_energy(pi, pj, dist, R_i, ch)

    # Count deep overlaps
    n_engulfs = 0
    for src, dst in [(pj, pi), (pi, pj)]:
        rho_dst = rho[dst]
        sr_src = scaled_rho[src]
        engulfs = sr_src >= (dist + rho_dst)
        n_engulfs += engulfs.sum().item()

    return energy.item(), R_i, n_engulfs


def main():
    workdir = os.path.dirname(os.path.abspath(__file__))
    prmtop = os.path.join(workdir, "trp_cage.prmtop")

    with open(prmtop) as f:
        prmtop_content = f.read()

    radii = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "RADII")])
    charges_amber = np.array([float(x) for x in parse_prmtop_section(prmtop_content, "CHARGE")])
    charges = charges_amber / 18.2223
    names = parse_prmtop_section(prmtop_content, "ATOM_NAME")
    n_atoms = len(radii)

    coords_orig, _ = parse_inpcrd(os.path.join(workdir, "trp_cage.inpcrd"))

    print("=" * 70)
    print("  Deep Overlap Test: AMBER sander vs Our Calculator")
    print("=" * 70)

    # Test 1: Original coordinates (baseline)
    print("\n--- Test 1: Original coordinates (baseline) ---")
    egb_sander = run_sander(workdir, prmtop, os.path.join(workdir, "trp_cage.inpcrd"))
    egb_ours, _, n_overlap = compute_our_gb(coords_orig, radii, charges)
    print(f"  Sander:  {egb_sander:.4f}")
    print(f"  Ours:    {egb_ours:.4f}")
    print(f"  Diff:    {egb_ours - egb_sander:.4f} ({abs(egb_ours - egb_sander)/abs(egb_sander)*100:.4f}%)")
    print(f"  Deep overlaps: {n_overlap}")

    # Test 2: Compact structure - move all atoms closer together
    print("\n--- Test 2: Compact (scaled 0.3x from centroid) ---")
    centroid = coords_orig.mean(axis=0)
    coords_compact = centroid + (coords_orig - centroid) * 0.3
    inpcrd_compact = os.path.join(workdir, "trp_cage_compact.inpcrd")
    write_inpcrd(inpcrd_compact, coords_compact, "compact 0.3x")

    egb_sander2 = run_sander(workdir, prmtop, inpcrd_compact)
    egb_ours2, _, n_overlap2 = compute_our_gb(coords_compact, radii, charges)
    print(f"  Sander:  {egb_sander2:.4f}")
    print(f"  Ours:    {egb_ours2:.4f}")
    print(f"  Diff:    {egb_ours2 - egb_sander2:.4f} ({abs(egb_ours2 - egb_sander2)/abs(egb_sander2)*100:.4f}%)")
    print(f"  Deep overlaps: {n_overlap2}")

    # Test 3: Ultra-compact (0.1x)
    print("\n--- Test 3: Ultra-compact (scaled 0.1x from centroid) ---")
    coords_ultra = centroid + (coords_orig - centroid) * 0.1
    inpcrd_ultra = os.path.join(workdir, "trp_cage_ultra.inpcrd")
    write_inpcrd(inpcrd_ultra, coords_ultra, "ultra-compact 0.1x")

    egb_sander3 = run_sander(workdir, prmtop, inpcrd_ultra)
    egb_ours3, _, n_overlap3 = compute_our_gb(coords_ultra, radii, charges)
    print(f"  Sander:  {egb_sander3:.4f}")
    print(f"  Ours:    {egb_ours3:.4f}")
    print(f"  Diff:    {egb_ours3 - egb_sander3:.4f} ({abs(egb_ours3 - egb_sander3)/abs(egb_sander3)*100:.4f}%)")
    print(f"  Deep overlaps: {n_overlap3}")

    # Test 4: Very tight cluster (0.05x)
    print("\n--- Test 4: Extremely compact (scaled 0.05x from centroid) ---")
    coords_tight = centroid + (coords_orig - centroid) * 0.05
    inpcrd_tight = os.path.join(workdir, "trp_cage_tight.inpcrd")
    write_inpcrd(inpcrd_tight, coords_tight, "tight 0.05x")

    egb_sander4 = run_sander(workdir, prmtop, inpcrd_tight)
    egb_ours4, _, n_overlap4 = compute_our_gb(coords_tight, radii, charges)
    print(f"  Sander:  {egb_sander4:.4f}")
    print(f"  Ours:    {egb_ours4:.4f}")
    print(f"  Diff:    {egb_ours4 - egb_sander4:.4f} ({abs(egb_ours4 - egb_sander4)/abs(egb_sander4)*100:.4f}%)")
    print(f"  Deep overlaps: {n_overlap4}")

    # Summary
    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print(f"{'Test':>25} {'Sander':>12} {'Ours':>12} {'Diff':>10} {'%Diff':>8} {'Overlaps':>10}")
    for label, s, o, nov in [
        ("Original", egb_sander, egb_ours, n_overlap),
        ("0.3x compact", egb_sander2, egb_ours2, n_overlap2),
        ("0.1x ultra", egb_sander3, egb_ours3, n_overlap3),
        ("0.05x tight", egb_sander4, egb_ours4, n_overlap4),
    ]:
        d = o - s if s else float('nan')
        p = abs(d)/abs(s)*100 if s else float('nan')
        print(f"{label:>25} {s:>12.4f} {o:>12.4f} {d:>10.4f} {p:>7.4f}% {nov:>10}")


if __name__ == "__main__":
    main()
