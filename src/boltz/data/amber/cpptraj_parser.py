"""
Parser for Amber cpptraj output to extract topology information.
"""

import os
import re
import subprocess
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np

from .types import (
    AmberAtom,
    AmberBond,
    AmberAngle,
    AmberDihedral,
    AmberTopology
)


class CpptrajParser:
    """
    Parser for extracting topology information using cpptraj.
    
    This class provides methods to:
    - Extract atom information (atominfo)
    - Extract bond parameters (bondinfo)
    - Extract angle parameters (angleinfo)
    - Extract dihedral parameters (dihedralinfo)
    - Extract improper parameters (improperinfo)
    """
    
    def __init__(self, amber_home: Optional[str] = None, working_dir: Optional[Path] = None):
        """
        Initialize cpptraj parser.
        
        Parameters
        ----------
        amber_home : Optional[str]
            Path to Amber installation. If None, uses AMBERHOME environment variable
        working_dir : Optional[Path]
            Directory to save cpptraj output files. If None, output is not saved to files
        """
        self.amber_home = amber_home or os.environ.get("AMBERHOME")
        if not self.amber_home:
            raise ValueError("AMBERHOME not set")
        
        self.cpptraj_path = Path(self.amber_home) / "bin" / "cpptraj"
        if not self.cpptraj_path.exists():
            raise FileNotFoundError(f"cpptraj not found at {self.cpptraj_path}")
        
        self.working_dir = Path(working_dir) if working_dir else None
        if self.working_dir:
            self.working_dir.mkdir(parents=True, exist_ok=True)
    
    def parse_topology(self, prmtop_path: Path) -> AmberTopology:
        """
        Parse Amber topology file to extract all parameters.
        
        Parameters
        ----------
        prmtop_path : Path
            Path to Amber topology file (.prmtop)
            
        Returns
        -------
        AmberTopology
            Complete topology information
        """
        # Extract different components
        atoms = self._extract_atoms(prmtop_path)
        bonds = self._extract_bonds(prmtop_path, atoms)
        angles = self._extract_angles(prmtop_path, atoms)
        dihedrals = self._extract_dihedrals(prmtop_path, atoms)
        box_dims = self._extract_box_dimensions(prmtop_path)
        
        return AmberTopology(
            atoms=atoms,
            bonds=bonds,
            angles=angles,
            dihedrals=dihedrals,
            box_dimensions=box_dims
        )
    
    def _run_cpptraj_command(self, prmtop_path: Path, commands: List[str], output_prefix: str = "cpptraj") -> str:
        """
        Run cpptraj with given commands and return output.
        
        Parameters
        ----------
        prmtop_path : Path
            Path to topology file
        commands : List[str]
            List of cpptraj commands
        output_prefix : str
            Prefix for output file name when saving to disk
            
        Returns
        -------
        str
            cpptraj output
        """
        # Create cpptraj input
        cpptraj_input = f"parm {prmtop_path}\n"
        cpptraj_input += "\n".join(commands)
        cpptraj_input += "\nquit\n"
        
        # Run cpptraj
        result = subprocess.run(
            [str(self.cpptraj_path)],
            input=cpptraj_input,
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"cpptraj failed: {result.stderr}")
        
        # Save output to file if working_dir is specified
        if self.working_dir:
            # Determine command type from first command for filename
            command_type = "general"
            if commands:
                first_cmd = commands[0].strip().lower()
                if "atominfo" in first_cmd:
                    command_type = "atominfo"
                elif "bondinfo" in first_cmd:
                    command_type = "bondinfo"
                elif "angleinfo" in first_cmd:
                    command_type = "angleinfo"
                elif "dihedralinfo" in first_cmd:
                    command_type = "dihedralinfo"
                elif "box" in first_cmd:
                    command_type = "box"
            
            # Create output filename
            output_filename = f"{output_prefix}_{command_type}.out"
            output_path = self.working_dir / output_filename
            
            try:
                with open(output_path, 'w') as f:
                    f.write("# Cpptraj input commands:\n")
                    f.write(f"# parm {prmtop_path}\n")
                    # for cmd in commands:
                    #     f.write(f"# {cmd}\n")
                    [f.write(f"# {cmd}\n") for cmd in commands]                        
                    f.write("# quit\n")
                    f.write("\n# Cpptraj output:\n")

                    f.write(result.stdout)
                
                print(f"  INFO: Cpptraj {command_type} output saved to {output_path}")
            except Exception as e:
                print(f"  WARNING: Failed to save cpptraj output to file: {e}")
        
        return result.stdout
    
    def _extract_atoms(self, prmtop_path: Path) -> List[AmberAtom]:
        """Extract atom information from topology."""
        # Use atominfo command to get detailed atom information
        commands = ["atominfo @*"]
        # Extract prefix from topology filename (e.g., "chain_A" from "chain_A.prmtop")
        output_prefix = prmtop_path.stem
        output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)
        
        atoms = []
        lines = output.split('\n')
        
        # Look for atom information in output
        in_atom_section = False
        atom_idx = 0
        
        for line in lines:
            # Check for various header patterns
            if any(header in line for header in ["#Atom", "Atom #", "ATOM"]):
                in_atom_section = True
                continue
            elif in_atom_section and (line.strip() == "" or "TIME:" in line or "quit" in line):
                break
            elif in_atom_section and line.strip() and not line.startswith('#'):
                # Parse atom info line
                # Typical format: AtomNum AtomName ResNum ResName MolNum AtomType Charge Mass
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        # Extract fields based on typical cpptraj atominfo output
                        atom_num = int(parts[0]) - 1  # Convert to 0-based
                        atom_name = parts[1]
                        res_num = int(parts[2]) - 1  # Convert to 0-based
                        res_name = parts[3]
                        atom_type = parts[5] if len(parts) > 5 else "UNK"
                        charge = float(parts[6]) if len(parts) > 6 else 0.0
                        mass = float(parts[7]) if len(parts) > 7 else 1.0
                        gb_radius = float(parts[8]) if len(parts) > 8 else 0.0
                        r_vdw = float(parts[10]) if len(parts) > 10 else 0.0
                        epsilon = float(parts[11]) if len(parts) > 11 else 0.0

                        atom = AmberAtom(
                            index=atom_idx,
                            name=atom_name,
                            type=atom_type,
                            charge=charge,
                            mass=mass,
                            residue_index=res_num,
                            residue_name=res_name,
                            gb_radius=gb_radius,
                            r_vdw=r_vdw,
                            epsilon=epsilon,
                        )
                        atoms.append(atom)
                        atom_idx += 1
                    except (ValueError, IndexError) as e:
                        raise ValueError(
                            f"Failed to parse atom line: '{line.strip()}': {e}"
                        ) from e
        
        # If no atoms found, try alternative command
        if not atoms:
            # Try with resinfo for basic structure info
            commands = ["resinfo", "print atoms"]
            output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)
            
            # Extract basic counts and create placeholder atoms
            n_atoms = 0
            for line in output.split('\n'):
                if "atoms" in line.lower():
                    numbers = re.findall(r'\d+', line)
                    if numbers:
                        n_atoms = int(numbers[0])
                        break
            
            # Create basic atom placeholders
            for i in range(n_atoms):
                atom = AmberAtom(
                    index=i,
                    name=f"AT{i+1}",
                    type="UNK",
                    charge=0.0,
                    mass=1.0,
                    residue_index=i // 20,  # Rough estimate: 20 atoms per residue
                    residue_name="UNK"
                )
                atoms.append(atom)
        
        return atoms
    
    def _extract_bonds(self, prmtop_path: Path, atoms: List[AmberAtom]) -> List[AmberBond]:
        """Extract bond information from topology."""
        bonds = []
        
        # Use bondinfo command to get bond parameters
        commands = ["bondinfo"]
        # Extract prefix from topology filename
        output_prefix = prmtop_path.stem
        output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)

        lines = output.split('\n')
        in_bond_section = False

        for line in lines:
            # Look for bond information section header
            if "#Bnd" in line and "RK" in line and "REQ" in line:
                in_bond_section = True
                continue
            elif in_bond_section and (line.strip() == "" or "TIME:" in line or "quit" in line):
                break
            elif in_bond_section and line.strip() and not line.startswith('#'):
                # Parse bond line
                # Format: BondNum RK REQ Atom1 Atom2 A1 A2 T1 T2
                # Example:    1 340.00  1.090 :1@CB   :1@HB1   5  6 CT HC
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        # Extract force constant and equilibrium distance
                        force_constant = float(parts[1])  # RK
                        equilibrium_distance = float(parts[2])  # REQ

                        # Extract atom indices from A1 A2 columns (convert to 0-based)
                        atom1_idx = int(parts[5]) - 1  # A1
                        atom2_idx = int(parts[6]) - 1  # A2

                        # Validate atom indices
                        if 0 <= atom1_idx < len(atoms) and 0 <= atom2_idx < len(atoms):
                            bond = AmberBond(
                                atom1_idx=atom1_idx,
                                atom2_idx=atom2_idx,
                                force_constant=force_constant,
                                equilibrium_distance=equilibrium_distance
                            )
                            bonds.append(bond)
                    except (ValueError, IndexError):
                        continue

        if not bonds:
            raise ValueError(
                f"cpptraj bondinfo parsing failed: 0 bonds extracted from {prmtop_path}. "
                f"Check that cpptraj is installed and the prmtop file is valid."
            )

        return bonds
    
    def _extract_angles(self, prmtop_path: Path, atoms: List[AmberAtom]) -> List[AmberAngle]:
        """Extract angle information from topology."""
        angles = []
        
        # Use angleinfo command to get angle parameters
        commands = ["angleinfo"]
        # Extract prefix from topology filename
        output_prefix = prmtop_path.stem
        output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)

        lines = output.split('\n')
        in_angle_section = False

        for line in lines:
            # Look for angle information section header
            if "#Ang" in line and "TK" in line and "TEQ" in line:
                in_angle_section = True
                continue
            elif in_angle_section and (line.strip() == "" or "TIME:" in line or "quit" in line):
                break
            elif in_angle_section and line.strip() and not line.startswith('#'):
                # Parse angle line
                # Format: AngNum TK TEQ Atom1 Atom2 Atom3 A1 A2 A3 T1 T2 T3
                # Example:    1 50.000 120.00 :1@C    :2@N    :2@H     9 11 12  C  N  H
                parts = line.split()
                if len(parts) >= 9:
                    try:
                        # Extract force constant and equilibrium angle
                        force_constant = float(parts[1])  # TK
                        equilibrium_angle = float(parts[2])  # TEQ

                        # Extract atom indices from A1 A2 A3 columns (convert to 0-based)
                        atom1_idx = int(parts[6]) - 1  # A1
                        atom2_idx = int(parts[7]) - 1  # A2
                        atom3_idx = int(parts[8]) - 1  # A3

                        # cpptraj angleinfo always outputs TEQ in degrees
                        equilibrium_angle = np.radians(equilibrium_angle)

                        # Validate atom indices
                        if (0 <= atom1_idx < len(atoms) and
                            0 <= atom2_idx < len(atoms) and
                            0 <= atom3_idx < len(atoms)):

                            angle = AmberAngle(
                                atom1_idx=atom1_idx,
                                atom2_idx=atom2_idx,
                                atom3_idx=atom3_idx,
                                force_constant=force_constant,
                                equilibrium_angle=equilibrium_angle
                            )
                            angles.append(angle)
                    except (ValueError, IndexError):
                        continue

        if not angles:
            raise ValueError(
                f"cpptraj angleinfo parsing failed: 0 angles extracted from {prmtop_path}. "
                f"Check that cpptraj is installed and the prmtop file is valid."
            )

        return angles
    
    def _extract_dihedrals(self, prmtop_path: Path, atoms: List[AmberAtom]) -> List[AmberDihedral]:
        """Extract dihedral information from topology."""
        dihedrals = []
        
        # Use dihedralinfo command to get dihedral parameters
        commands = ["dihedralinfo"]
        # Extract prefix from topology filename
        output_prefix = prmtop_path.stem
        output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)

        lines = output.split('\n')
        in_dihedral_section = False

        for line in lines:
            # Look for dihedral information section header
            if "Dih" in line and "PK" in line and "Phase" in line and "PN" in line:
                in_dihedral_section = True
                continue
            elif in_dihedral_section and (line.strip() == "" or "TIME:" in line or "quit" in line):
                break
            elif in_dihedral_section and line.strip() and not line.startswith('#'):
                # Parse dihedral line
                # Format: [prefix] DihedralNum PK Phase PN Atom1 Atom2 Atom3 Atom4 A1 A2 A3 A4 T1 T2 T3 T4
                # Prefix: E=end (additional Fourier term, no 1-4 NB),
                #         I=improper, B=both (improper+end), none=proper
                # All prefixed entries use the same energy formula: E = V_n/2 * [1 + cos(n*φ - γ)]

                # Remove single-char prefix (E/I/B) if present
                if line[0] in ('E', 'I', 'B'):
                    clean_line = line[1:].strip()
                else:
                    clean_line = line.strip()
                parts = clean_line.split()

                if len(parts) >= 12:
                    try:
                        # Extract force constant, phase, and periodicity
                        force_constant = float(parts[1])  # PK

                        # Skip zero force constant entries (no energy contribution)
                        if force_constant == 0.0:
                            continue

                        phase = float(parts[2])  # Phase
                        periodicity = int(float(parts[3]))  # PN (convert to int)

                        # Extract atom indices from A1 A2 A3 A4 columns (convert to 0-based)
                        atom1_idx = int(parts[8]) - 1   # A1
                        atom2_idx = int(parts[9]) - 1   # A2
                        atom3_idx = int(parts[10]) - 1  # A3
                        atom4_idx = int(parts[11]) - 1  # A4

                        # Convert phase to radians if in degrees
                        if abs(phase) > 6.28:  # Likely in degrees
                            phase = np.radians(phase)

                        # Validate atom indices
                        if (0 <= atom1_idx < len(atoms) and
                            0 <= atom2_idx < len(atoms) and
                            0 <= atom3_idx < len(atoms) and
                            0 <= atom4_idx < len(atoms)):

                            dihedral = AmberDihedral(
                                atom1_idx=atom1_idx,
                                atom2_idx=atom2_idx,
                                atom3_idx=atom3_idx,
                                atom4_idx=atom4_idx,
                                force_constant=force_constant,
                                phase=phase,
                                periodicity=periodicity
                            )
                            dihedrals.append(dihedral)
                    except (ValueError, IndexError):
                        continue

        if not dihedrals:
            raise ValueError(
                f"cpptraj dihedralinfo parsing failed: 0 dihedrals extracted from {prmtop_path}. "
                f"Check that cpptraj is installed and the prmtop file is valid."
            )

        return dihedrals

    # NOTE: Fallback methods (_generate_fallback_bonds/angles/dihedrals and helpers)
    # were removed. cpptraj parsing failures now raise ValueError explicitly.
    # See commit history for the removed code.
    # Removed: _get_default_bond_params, _get_sidechain_bonds, _is_hydrogen_atom,
    #          _filter_hydrogen_bonds/angles/dihedrals, _generate_fallback_bonds/angles/dihedrals,
    #          _get_sidechain_angles, _get_sidechain_dihedrals (567 lines total)

    def _extract_box_dimensions(self, prmtop_path: Path) -> Optional[Tuple[float, float, float]]:
        """Extract box dimensions if present."""
        commands = ["box"]
        # Extract prefix from topology filename
        output_prefix = prmtop_path.stem
        try:
            output = self._run_cpptraj_command(prmtop_path, commands, output_prefix)
            
            for line in output.split('\n'):
                if "Box:" in line or "box" in line.lower():
                    # Try to extract box dimensions
                    numbers = re.findall(r'[\d.]+', line)
                    if len(numbers) >= 3:
                        return (
                            float(numbers[0]),
                            float(numbers[1]),
                            float(numbers[2])
                        )
        except (RuntimeError, OSError, ValueError) as e:
            print(f"[WARN ] Could not extract box dimensions from {prmtop_path.name}: {e}")

        return None
