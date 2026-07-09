# Boltz + Physics-Based Constraints

A fork of [Boltz-2](https://github.com/jwohlwend/boltz) that adds **physics-based
constraints** to the diffusion sampler for biomolecular structure prediction.
The additions steer structure generation with molecular-mechanics force-field
terms (AMBER) and geometric/covalent constraints, aiming to improve local
geometry and interface quality over the base model.

> This repository contains only the source code, minimal usage examples, and
> documentation. Large experiment outputs, benchmark datasets, and planning
> notes are intentionally excluded.

## What this fork adds

| Feature | What it does | How it is enabled |
|---|---|---|
| **AMBER force field** | Bond / angle / dihedral / VdW / electrostatic constraints from an AMBER topology, applied as classifier guidance during diffusion | `amber:` block in the input YAML + `--use_potentials` |
| **GB solvation** | Generalized-Born (OBC II, `igb=5`) implicit-solvent guidance | `gb_solvation` in `constraint_types` + `--use_potentials` |
| **FK-steering** | Adaptive, per-atom guidance weighting that scales force-field gradients into the diffusion score (kT normalization, per-pair capping) | Active whenever potentials run (`--use_potentials`) |
| **Covalent ligand** | Warhead detection → covalent bond token between a protein residue atom and a ligand warhead atom | `constraints: - bond: { warhead: ... }` (no `--use_potentials` needed) |
| **NMR / distance restraint** | Lower/upper-bound distance restraint between two atoms | `constraints: - nmr_distance: {...}` + `--use_potentials` |

Source of the additions (relative to base Boltz):

- `src/boltz/model/potentials/` — potential manager, FK-steering weighting,
  AMBER bonded/nonbonded/GB potentials
- `src/boltz/data/amber/` — AMBER topology / charge / hydrogen generation
- `src/boltz/data/parse/covalent/` — warhead catalog, detector, SMILES transformer

## Installation

Requires Python `>=3.10,<3.13`.

```bash
git clone https://github.com/Byun-jinyoung/boltz-physics.git
cd boltz-physics
pip install -e .
```

The AMBER / GB features additionally rely on `AmberTools` (`cpptraj`, `tleap`)
and, for ligand GAFF parameters, `OpenMM` / `OpenFF`. Install these into the same
environment (e.g. via conda) when using force-field constraints.

## Basic usage

```bash
# Plain Boltz-2 prediction (no physics constraints)
boltz predict examples/prot.yaml --use_msa_server

# With physics-based potentials enabled
boltz predict examples/mpro-ff.yaml \
    --use_msa_server \
    --use_potentials \
    --sampling_steps 50 \
    --out_dir output/mpro_ff
```

Key flags:

| Flag | Meaning |
|---|---|
| `--use_msa_server` | Fetch MSAs from the public server (needed when the input has no MSA) |
| `--use_potentials` | Enable FK-steering + force-field / distance guidance |
| `--sampling_steps N` | Number of diffusion sampling steps |
| `--diffusion_samples N` | Number of samples to generate |
| `--out_dir PATH` | Output directory |

Run `boltz predict --help` for the full list.

## Configuring constraints in the input YAML

### AMBER force field (per sequence)

```yaml
version: 1
sequences:
  - protein:
      id: A
      sequence: NLYIQWLKDGGPSSGRPPPS
      amber:
        force_field: "ff14SB"
        constraint_types: ["bonds", "angles", "dihedrals", "vdw", "electrostatic", "gb_solvation"]
```

Run with `--use_potentials`. See `examples/mpro-ff.yaml`,
`examples/trp-cage-gb.yaml`, `examples/measurements/6lr7-bonded.yaml`.

### Covalent ligand (warhead → covalent bond)

```yaml
version: 1
sequences:
  - protein: { id: A, sequence: "...KVLGSG..." }
  - ligand:  { id: B, smiles: "O=S(=O)(c1ccc(...)cc1)F" }
constraints:
  - bond:
      atom1: [A, 52, NZ]
      warhead: sulfonyl_fluoride
```

The covalent bond is handled as a bond token, so `--use_potentials` is **not**
required for the bond itself. See `examples/6lu7/`, `examples/5u8l/`.

### Distance restraint (FK-steering)

```yaml
constraints:
  - nmr_distance:
      atom1: [A, 52, NZ]
      atom2: [B, 1, S65]
      lower_bound: 1.60
      upper_bound: 1.70
      weight: 1.0
```

Run with `--use_potentials`. See `examples/5u8l/5u8l-covalent-fk.yaml`.

## Examples

`examples/` contains a curated set demonstrating each feature:

| File | Feature |
|---|---|
| `prot.yaml`, `multimer.yaml`, `pocket.yaml` | Base prediction |
| `mpro-ff.yaml`, `mpro-vdw.yaml`, `mpro-nonbonded.yaml` | AMBER force field |
| `trp-cage-gb.yaml` | GB solvation |
| `measurements/6lr7-bonded.yaml`, `6lr7-vdw.yaml`, `6lr7-all.yaml` | Bonded / VdW terms |
| `6lu7/6lu7-covalent.yaml` (+ `-nocovalent`) | Covalent ligand |
| `5u8l/5u8l-covalent-fk.yaml` (+ `-amber`, `-nocovalent`) | Covalent + FK-steering |

## Tests

```bash
pip install -e ".[test]"
pytest tests/
```

## Documentation

- `docs/prediction.md` — prediction input format and options
- `docs/training.md` — training
- `docs/potentials_system_comprehensive_analysis.md` — potential system internals

## License & attribution

This project is licensed under the **Apache License 2.0** (see `LICENSE`).

It is a derivative work of **Boltz** (Boltz-1 / Boltz-2), which is distributed
under the MIT License. The original Boltz MIT license and copyright notice are
retained in `LICENSE.Boltz`, and third-party attribution is recorded in
`NOTICE`. Please cite the upstream Boltz-1 / Boltz-2 papers in addition to this
fork when using it.

Upstream: https://github.com/jwohlwend/boltz
