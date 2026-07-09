"""Step 4: Convert Boltz outputs to FoldBench prediction_reference.csv format."""

import json
from pathlib import Path

import click
import pandas as pd

from boltz.benchmark.config import BenchmarkConfig


def _find_boltz_outputs(output_dir: Path) -> list:
    """Find all Boltz prediction CIFs and confidence JSONs for a target.

    Returns list of dicts with: model_rank, cif_path, confidence_score
    """
    results = []
    boltz_dirs = list(output_dir.glob("boltz_results_*"))
    if not boltz_dirs:
        return results

    pred_dir = boltz_dirs[0] / "predictions"
    if not pred_dir.exists():
        return results

    for record_dir in pred_dir.iterdir():
        if not record_dir.is_dir():
            continue
        record_id = record_dir.name

        for cif_file in sorted(record_dir.glob(f"{record_id}_model_*.cif")):
            stem = cif_file.stem
            try:
                rank = int(stem.split("_model_")[-1])
            except ValueError:
                continue

            conf_path = record_dir / f"confidence_{record_id}_model_{rank}.json"
            confidence_score = 0.0
            if conf_path.exists():
                try:
                    with open(conf_path) as f:
                        conf = json.load(f)
                    confidence_score = conf.get("confidence_score", 0.0)
                except (json.JSONDecodeError, KeyError):
                    pass

            results.append({
                "model_rank": rank,
                "cif_path": str(cif_file.resolve()),
                "confidence_score": confidence_score,
            })

    return results


def run_postprocess(cfg: BenchmarkConfig) -> None:
    """Convert Boltz outputs to FoldBench prediction_reference.csv."""
    output_base = cfg.outputs_dir
    eval_base = cfg.evaluation_dir

    total_entries = 0
    skipped = []

    for condition in cfg.conditions:
        algo_name = cfg.algo_name(condition)
        eval_algo_dir = eval_base / algo_name
        eval_algo_dir.mkdir(parents=True, exist_ok=True)
        (eval_algo_dir / "raw").mkdir(exist_ok=True)

        cond_dir = output_base / condition
        if not cond_dir.exists():
            click.echo(f"  SKIP {condition}: no predictions found at {cond_dir}")
            skipped.append(condition)
            continue

        rows = []
        for pdb_dir in sorted(cond_dir.iterdir()):
            if not pdb_dir.is_dir():
                continue

            pdb_code = pdb_dir.name
            foldbench_pdb_id = f"{pdb_code}-assembly1"

            outputs = _find_boltz_outputs(pdb_dir)
            if not outputs:
                click.echo(f"    {pdb_code}: no outputs found")
                continue

            for out in outputs:
                rows.append({
                    "pdb_id": foldbench_pdb_id,
                    "seed": 42,
                    "sample": out["model_rank"],
                    "ranking_score": out["confidence_score"],
                    "prediction_path": out["cif_path"],
                })

            click.echo(f"    {pdb_code}: {len(outputs)} models")

        if not rows:
            click.echo(f"  No predictions for {condition}")
            continue

        df = pd.DataFrame(rows)
        csv_path = eval_algo_dir / "prediction_reference.csv"
        df.to_csv(csv_path, index=False)
        click.echo(f"  {algo_name}: {len(rows)} entries -> {csv_path}")
        total_entries += len(rows)

    click.echo(f"\nTotal prediction entries: {total_entries}")
    if skipped:
        click.echo(
            f"Skipped {len(skipped)} condition(s) with no predictions: "
            f"{', '.join(skipped)}\n"
            f"  -> Run 'predict' step first for these conditions."
        )
