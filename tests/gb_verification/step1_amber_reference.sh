#!/bin/bash
# Step 1: Generate AMBER reference GB energy and Born radii for trp-cage
# Uses tleap → sander igb=5 single-point calculation
set -euo pipefail

export AMBERHOME=/home/byun/apps/AMBER/amber18
export PATH=$AMBERHOME/bin:$PATH

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKDIR"

echo "=== Step 1a: Generate trp-cage topology with tleap ==="

cat > tleap.in << 'EOF'
source leaprc.protein.ff14SB
source leaprc.water.tip3p
mol = sequence { NASN LEU TYR ILE GLN TRP LEU LYS ASP GLY GLY PRO SER SER GLY ARG PRO PRO PRO CSER }
saveamberparm mol trp_cage.prmtop trp_cage.inpcrd
quit
EOF

tleap -f tleap.in > tleap.log 2>&1
echo "  prmtop: $(ls -la trp_cage.prmtop)"
echo "  inpcrd: $(ls -la trp_cage.inpcrd)"

echo ""
echo "=== Step 1b: Sander single-point igb=5 ==="

cat > sander_gb.in << 'EOF'
Single point GB energy (igb=5, OBC II)
 &cntrl
   imin=1, maxcyc=0,
   igb=5, ntb=0,
   cut=9999.0,
   rbornstat=1,
   ntp=0, ntc=1, ntf=1,
 /
EOF

sander -O \
    -i sander_gb.in \
    -o sander_gb.out \
    -p trp_cage.prmtop \
    -c trp_cage.inpcrd \
    -r sander_gb.rst7 \
    2>&1

echo "  sander exit code: $?"
echo ""

echo "=== Step 1c: Extract GB energy ==="
grep "EGB" sander_gb.out || echo "  (no EGB line found)"
grep "EELEC\|EGB\|ESURF\|1-4 EEL\|VDWAALS" sander_gb.out | head -10

echo ""
echo "=== Step 1d: Extract Born radii (rbornstat=1) ==="
grep -A5 "Born radii" sander_gb.out | head -20 || echo "  (no Born radii output found)"

echo ""
echo "=== Step 1e: Dump Born radii via cpptraj ==="
cat > cpptraj_born.in << 'EOF'
parm trp_cage.prmtop
trajin trp_cage.inpcrd
gbnativeradii out gb_native_radii.dat igb 5
EOF

cpptraj -i cpptraj_born.in > cpptraj_born.log 2>&1 || echo "  cpptraj gbnativeradii failed (may not be supported)"

# Alternative: extract intrinsic radii and screening factors from prmtop
echo ""
echo "=== Step 1f: Extract GB radii and screen from prmtop ==="
python3 << 'PYEOF'
import re

with open("trp_cage.prmtop") as f:
    content = f.read()

def extract_section(content, flag):
    pattern = rf'%FLAG {flag}\s*\n%FORMAT\([^)]+\)\s*\n(.*?)(?=%FLAG|\Z)'
    m = re.search(pattern, content, re.DOTALL)
    if m:
        return m.group(1).split()
    return []

radii = [float(x) for x in extract_section(content, "RADII")]
screen = [float(x) for x in extract_section(content, "SCREEN")]
charges = [float(x) for x in extract_section(content, "CHARGE")]
names = extract_section(content, "ATOM_NAME")

print(f"N_atoms = {len(radii)}")
print(f"Radii unique = {sorted(set(f'{r:.2f}' for r in radii))}")
print(f"Screen unique = {sorted(set(f'{s:.2f}' for s in screen))}")
print()
print("First 20 atoms:")
print(f"{'idx':>4} {'name':>5} {'radius':>8} {'screen':>8} {'charge':>10}")
for i in range(min(20, len(radii))):
    # AMBER charges are in units of electron_charge * 18.2223
    q = charges[i] / 18.2223 if i < len(charges) else 0.0
    print(f"{i:4d} {names[i] if i<len(names) else '?':>5} {radii[i]:8.4f} {screen[i]:8.4f} {q:10.4f}")

# Save full data for Python comparison
import json
data = {
    "radii": radii,
    "screen": screen,
    "charges_amber_units": charges,
    "charges_electron": [c/18.2223 for c in charges],
    "names": names[:len(radii)],
    "n_atoms": len(radii),
}
with open("amber_params.json", "w") as f:
    json.dump(data, f, indent=2)
print(f"\nSaved to amber_params.json ({len(radii)} atoms)")
PYEOF

echo ""
echo "Done. Key files:"
echo "  trp_cage.prmtop  - topology"
echo "  trp_cage.inpcrd  - coordinates"
echo "  sander_gb.out    - sander output (EGB, Born radii stats)"
echo "  amber_params.json - parsed radii/screen/charges"
