"""Step 1+2: Fetch PDB metadata and generate Boltz YAML files.

Merges the functionality of:
  - 01_fetch_pdb_metadata.py (RCSB date fetch + gemmi sequence extraction)
  - 02_generate_yamls.py (baseline/FK YAML generation)
"""

import json
import re
import time
from pathlib import Path

import click
import gemmi
import pandas as pd
import requests
import yaml

from boltz.benchmark.config import BenchmarkConfig


class _CustomDumper(yaml.SafeDumper):
    pass


def _represent_list(dumper, data):
    if all(isinstance(item, (str, int, float)) for item in data):
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=False)


_CustomDumper.add_representer(list, _represent_list)


def _fetch_release_dates(pdb_codes: list, delay: float = 0.2) -> dict:
    """Query RCSB API for release dates."""
    dates = {}
    for i, code in enumerate(pdb_codes):
        url = f"https://data.rcsb.org/rest/v1/core/entry/{code}"
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                date = data["rcsb_accession_info"]["initial_release_date"]
                dates[code] = date[:10]
                click.echo(f"  [{i+1}/{len(pdb_codes)}] {code}: {dates[code]}")
            else:
                click.echo(f"  [{i+1}/{len(pdb_codes)}] {code}: HTTP {resp.status_code}")
                dates[code] = "unknown"
        except Exception as e:
            click.echo(f"  [{i+1}/{len(pdb_codes)}] {code}: ERROR {e}")
            dates[code] = "unknown"
        time.sleep(delay)
    return dates


def _extract_sequences_from_cif(cif_path: str) -> dict:
    """Extract chain sequences from a ground truth CIF using gemmi.

    Uses label_asym_id (FoldBench convention).
    Returns: {label_chain_id: sequence_string}
    """
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()

    # entity_id -> sequence
    entity_seqs = {}
    entity_poly = block.find(
        ["_entity_poly.entity_id", "_entity_poly.pdbx_seq_one_letter_code"]
    )
    if entity_poly and len(entity_poly) > 0:
        for row in entity_poly:
            entity_id = row[0].strip()
            seq = row[1].strip().replace("\n", "").replace(";", "").replace(" ", "")
            seq = re.sub(r"\([A-Z0-9]+\)", "", seq)
            entity_seqs[entity_id] = seq

    # label_asym_id -> entity_id
    label_to_entity = {}
    struct_asym = block.find(["_struct_asym.id", "_struct_asym.entity_id"])
    if struct_asym and len(struct_asym) > 0:
        for row in struct_asym:
            label_to_entity[row[0].strip()] = row[1].strip()

    # Combine
    chains = {}
    if entity_seqs and label_to_entity:
        for label_id, entity_id in label_to_entity.items():
            if entity_id in entity_seqs:
                chains[label_id] = entity_seqs[entity_id]
        if chains:
            return chains

    # Fallback: _entity_poly.pdbx_strand_id (auth_asym_id)
    entity_poly2 = block.find(
        [
            "_entity_poly.entity_id",
            "_entity_poly.pdbx_strand_id",
            "_entity_poly.pdbx_seq_one_letter_code",
        ]
    )
    if entity_poly2 and len(entity_poly2) > 0:
        for row in entity_poly2:
            strand_ids = row[1].strip()
            seq = row[2].strip().replace("\n", "").replace(";", "").replace(" ", "")
            seq = re.sub(r"\([A-Z0-9]+\)", "", seq)
            for chain_id in strand_ids.split(","):
                chain_id = chain_id.strip()
                if chain_id:
                    chains[chain_id] = seq
        if chains:
            return chains

    # Fallback: parse _atom_site
    st = gemmi.read_structure(str(cif_path))
    for model in st:
        for chain in model:
            if chain.name in chains:
                continue
            residues = []
            for res in chain:
                if res.entity_type == gemmi.EntityType.Polymer:
                    one_letter = gemmi.find_tabulated_residue(res.name).one_letter_code
                    if one_letter != "?":
                        residues.append(one_letter)
            if residues:
                chains[chain.name] = "".join(residues)
    return chains


def _generate_baseline_yaml(chains: dict) -> dict:
    """Generate baseline YAML (no amber section)."""
    result = {"version": 1, "sequences": []}
    for chain_id, seq in chains.items():
        result["sequences"].append({"protein": {"id": chain_id, "sequence": seq}})
    return result


def _generate_ff_yaml(chains: dict, constraint_types: list) -> dict:
    """Generate FF YAML (with amber force field section)."""
    result = {"version": 1, "sequences": []}
    for chain_id, seq in chains.items():
        result["sequences"].append(
            {
                "protein": {
                    "id": chain_id,
                    "sequence": seq,
                    "amber": {
                        "force_field": "ff14SB",
                        "constraint_types": constraint_types,
                    },
                }
            }
        )
    return result


def run_generate_yamls(cfg: BenchmarkConfig) -> None:
    """Fetch metadata + generate YAMLs for all targets."""
    cfg.configs_dir.mkdir(parents=True, exist_ok=True)
    cfg.yamls_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load FoldBench targets ---
    if not cfg.targets_csv.exists():
        # Need FoldBench root to copy target CSV
        if cfg.foldbench_root is None:
            raise click.UsageError(
                f"Target CSV not found at {cfg.targets_csv}. "
                "Provide --foldbench_root to auto-copy from FoldBench."
            )
        src_csv = cfg.foldbench_root / "targets" / f"{cfg.target_type}.csv"
        if not src_csv.exists():
            raise FileNotFoundError(f"FoldBench target CSV not found: {src_csv}")
        import shutil

        shutil.copy2(src_csv, cfg.targets_csv)
        click.echo(f"Copied target CSV from {src_csv}")

    targets_df = pd.read_csv(cfg.targets_csv)
    pdb_ids = targets_df["pdb_id"].unique().tolist()
    pdb_codes = sorted(set(pid.replace("-assembly1", "") for pid in pdb_ids))

    if cfg.pdb_ids:
        pdb_codes = [c for c in pdb_codes if c in cfg.pdb_ids]

    click.echo(f"Targets: {len(pdb_codes)} PDB codes")

    # --- Step 2: Fetch release dates ---
    metadata = {}
    if cfg.metadata_path.exists():
        with open(cfg.metadata_path) as f:
            metadata = json.load(f)
        missing = [c for c in pdb_codes if c not in metadata]
        if missing:
            click.echo(f"Fetching {len(missing)} missing release dates...")
            new_dates = _fetch_release_dates(missing)
            metadata.update(new_dates)
    else:
        click.echo("Fetching release dates from RCSB...")
        dates = _fetch_release_dates(pdb_codes)
        metadata.update(dates)

    # --- Step 3: Extract sequences from ground truth CIFs ---
    gt_dir = cfg.ground_truth_dir
    if gt_dir and gt_dir.exists():
        click.echo("Extracting sequences from ground truth CIFs...")
        for cif_path in sorted(gt_dir.glob("*.cif")):
            pdb_code = cif_path.stem.replace("-assembly1", "")
            matched_code = None
            if pdb_code in pdb_codes:
                matched_code = pdb_code
            else:
                for code in pdb_codes:
                    if pdb_code.startswith(code):
                        matched_code = code
                        break
            if not matched_code:
                continue

            try:
                chains = _extract_sequences_from_cif(str(cif_path))
                if chains:
                    if matched_code not in metadata:
                        metadata[matched_code] = {}
                    if isinstance(metadata[matched_code], str):
                        metadata[matched_code] = {
                            "release_date": metadata[matched_code]
                        }
                    metadata[matched_code]["chains"] = chains
                    metadata[matched_code]["cif_file"] = cif_path.name
                    chain_info = ", ".join(
                        f"{k}({len(v)}aa)" for k, v in chains.items()
                    )
                    click.echo(f"  {matched_code}: {chain_info}")
            except Exception as e:
                click.echo(f"  {matched_code}: ERROR - {e}")
    else:
        click.echo("WARNING: No ground truth directory found, skipping sequence extraction.")

    # Save metadata
    with open(cfg.metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Step 4: Create post-2024 CSV if needed ---
    if cfg.post2024:
        post2024_ids = set()
        for code, meta in metadata.items():
            date = meta if isinstance(meta, str) else meta.get("release_date", "unknown")
            if date != "unknown" and date >= cfg.date_cutoff:
                post2024_ids.add(f"{code}-assembly1")
        post2024_df = targets_df[targets_df["pdb_id"].isin(post2024_ids)]
        post2024_csv = cfg.configs_dir / f"{cfg.target_type}_post2024.csv"
        post2024_df.to_csv(post2024_csv, index=False)
        click.echo(f"Post-2024: {len(post2024_df)} interfaces")

    # --- Step 5: Generate YAMLs ---
    click.echo("Generating Boltz YAMLs...")
    success = 0
    for code in pdb_codes:
        meta = metadata.get(code, {})
        if isinstance(meta, str):
            meta = {"release_date": meta}
        chains = meta.get("chains")
        if not chains:
            click.echo(f"  SKIP {code}: no chain sequences")
            continue

        yaml_dir = cfg.yamls_dir / code
        yaml_dir.mkdir(parents=True, exist_ok=True)

        # Baseline YAML
        baseline = _generate_baseline_yaml(chains)
        with open(yaml_dir / f"{code}.yaml", "w") as f:
            f.write(
                yaml.dump(
                    baseline,
                    Dumper=_CustomDumper,
                    default_flow_style=False,
                    sort_keys=False,
                )
            )

        # FF YAML (with amber force field)
        ff = _generate_ff_yaml(chains, cfg.amber_constraint_types)
        with open(yaml_dir / f"{code}-ff.yaml", "w") as f:
            f.write(
                yaml.dump(
                    ff,
                    Dumper=_CustomDumper,
                    default_flow_style=False,
                    sort_keys=False,
                )
            )

        chain_info = ", ".join(f"{k}({len(v)})" for k, v in chains.items())
        click.echo(f"  {code}: {chain_info}")
        success += 1

    click.echo(f"Generated: {success} targets ({success * 2} YAML files)")
