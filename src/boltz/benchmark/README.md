# `boltz benchmark` — FoldBench Ab-Ag Benchmark Pipeline

Unified CLI for evaluating Boltz-FF conditions (baseline, FF, DFIRE, etc.) on the FoldBench framework.

## Prerequisites

### 1. Download Ground Truths

Download ground truth CIF files from FoldBench:
- Google Drive: https://drive.google.com/file/d/17KdWDXKATaeHF6inPxhPHIRuIzeqiJxS/view
- Place CIF files in `{work_dir}/ground_truths/`

### 2. Clone FoldBench

```bash
git clone https://github.com/FoldBench/FoldBench.git /path/to/FoldBench
```

### 3. Evaluation Environment (eval step only)

FoldBench evaluation requires **OpenStructure (OST)**. Set up a separate conda environment:

```bash
# Create conda env
conda create -n foldbench python=3.10
conda activate foldbench

# Install OpenStructure
conda install -c conda-forge openstructure

# Install other FoldBench dependencies
pip install pandas numpy biopython
```

If `conda install openstructure` fails, build from source:
```bash
# See: https://openstructure.org/docs/install/
# Or use the docker image: registry.scicore.unibas.ch/schwede/openstructure
```

Verify installation:
```bash
conda activate foldbench
python -c "import ost; print('OST version:', ost.__version__)"
```

## Quick Start

```bash
# Full pipeline: 4 pilot targets, baseline + ff conditions
boltz benchmark \
    --work_dir ./foldbench_abag \
    --step all \
    --foldbench_root /path/to/FoldBench \
    --ground_truth_dir ./foldbench_abag/ground_truths \
    --conditions baseline,ff \
    --pdb_ids 9g2g,9jbq,9en2,9fww \
    --gpu 0
```

## Step-by-Step Execution

### Step 1: Generate YAMLs (`--step yaml`)

Fetches release dates from RCSB, extracts sequences from ground truth CIFs, generates Boltz YAMLs.

```bash
boltz benchmark \
    --work_dir ./foldbench_abag \
    --step yaml \
    --foldbench_root /path/to/FoldBench \
    --ground_truth_dir ./foldbench_abag/ground_truths
```

Output:
- `yamls/{pdb}/{pdb}.yaml` — Baseline (no amber block)
- `yamls/{pdb}/{pdb}-ff.yaml` — FF (with amber force field block)
- `configs/pdb_metadata.json` — PDB metadata cache

### Step 2: Run Predictions (`--step predict`)

Runs `boltz predict` for each target x condition combination via subprocess.

```bash
boltz benchmark \
    --work_dir ./foldbench_abag \
    --step predict \
    --conditions baseline,ff \
    --sampling_steps 200 \
    --diffusion_samples 5 \
    --gpu 0
```

- Already-completed predictions are automatically skipped.
- Per-run logs saved to `outputs/{condition}/{pdb}/run.log`.

### Step 3: Postprocess (`--step postprocess`)

Converts Boltz outputs to FoldBench `prediction_reference.csv` format.

```bash
boltz benchmark \
    --work_dir ./foldbench_abag \
    --step postprocess \
    --conditions baseline,ff
```

Output: `evaluation/BoltzFF_{condition}/prediction_reference.csv`

### Step 4: Evaluate (`--step eval`)

Calls FoldBench `evaluate.py` to compute DockQ, iRMSD, lRMSD, lDDT.

**Requires `foldbench` conda environment with OpenStructure.**

```bash
conda activate foldbench
boltz benchmark \
    --work_dir ./foldbench_abag \
    --step eval \
    --foldbench_root /path/to/FoldBench \
    --ground_truth_dir ./foldbench_abag/ground_truths \
    --conditions baseline,ff
```

## Conditions

| Condition | YAML | Potentials | DFIRE | Amber Force Field |
|-----------|------|-----------|-------|-------------------|
| `baseline` | baseline | None | None | None |
| `ff` | ff | FK + Contact + VdW | None | bonds, angles, dihedrals, vdw, charges |
| `ff_dfire_total` | baseline | FK + Contact + VdW | total | None |
| `ff_dfire_intf` | baseline | FK + Contact + VdW | interface | None |
| `ff_amber_dfire` | ff | FK + Contact + VdW | total | bonds, angles, dihedrals, vdw, charges |
| `ff_amber_dfire_intf` | ff | FK + Contact + VdW | interface | bonds, angles, dihedrals, vdw, charges |

## Exclude Amber Constraints (`--exclude_constraints`)

Exclude specific amber constraint types from FF YAML:

```bash
# Exclude VdW and electrostatics (keep bonds, angles, dihedrals only)
boltz benchmark --step yaml --exclude_constraints vdw,atom_charges ...

# Exclude dihedrals only
boltz benchmark --step yaml --exclude_constraints dihedrals ...
```

Available: `bonds`, `angles`, `dihedrals`, `vdw`, `atom_charges`

## DFIRE Conditions

DFIRE conditions require `--dfire_lib`:

```bash
boltz benchmark \
    --step predict \
    --conditions ff_dfire_total,ff_dfire_intf \
    --dfire_lib /path/to/2A10dfire40_gaussian.pt \
    --dfire_weight 0.15 \
    --dfire_threshold 0.4 \
    ...
```

## Post-2024 Targets

Evaluate only targets released after 2024-01-01 (FoldBench post-training cutoff):

```bash
boltz benchmark --step all --post2024 ...
```

## GPU Selection

```bash
# Use specific GPU
boltz benchmark --step predict --gpu 0 ...

# Default: uses all visible GPUs (CUDA_VISIBLE_DEVICES from environment)
```

## Directory Structure

```
{work_dir}/
├── configs/
│   ├── interface_antibody_antigen.csv       # FoldBench target CSV
│   ├── interface_antibody_antigen_post2024.csv
│   └── pdb_metadata.json                   # Release dates + sequences
├── yamls/{pdb}/
│   ├── {pdb}.yaml                          # Baseline YAML
│   └── {pdb}-ff.yaml                       # FF YAML (with amber block)
├── outputs/{condition}/{pdb}/
│   ├── boltz_results_*/predictions/        # Boltz output CIFs
│   └── run.log                             # Prediction log
├── evaluation/BoltzFF_{condition}/
│   ├── prediction_reference.csv            # FoldBench format
│   └── raw/                                # Evaluation results
└── ground_truths/                          # Ground truth CIF files
```

## All Options

```
boltz benchmark --help
```

| Option | Description | Default |
|--------|-------------|---------|
| `--work_dir` | Working directory (required) | - |
| `--step` | Pipeline step: yaml, predict, postprocess, eval, all (required) | - |
| `--foldbench_root` | FoldBench repo path | None |
| `--ground_truth_dir` | Ground truth CIF directory | None |
| `--conditions` | Comma-separated conditions | All 6 |
| `--pdb_ids` | Comma-separated PDB codes | All targets |
| `--post2024` | Post-2024 targets only | False |
| `--sampling_steps` | Diffusion sampling steps | 200 |
| `--diffusion_samples` | Samples per target | 5 |
| `--use_msa_server / --no_msa_server` | Use MSA server | True |
| `--dfire_lib` | DFIRE library .pt path | None |
| `--dfire_weight` | DFIRE weight | 0.15 |
| `--dfire_threshold` | DFIRE sigma threshold | 0.4 |
| `--ratio_target` | FK RATIO_TARGET | 10 |
| `--exclude_constraints` | Amber constraint types to exclude (comma-separated) | None |
| `--gpu` | GPU index (CUDA_VISIBLE_DEVICES) | None (all visible) |
| `--predict_timeout` | Timeout per prediction in seconds | 7200 (2h) |
