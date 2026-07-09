"""CLI for `boltz benchmark` subcommand."""

from pathlib import Path
from typing import Optional

import click

from boltz.benchmark.config import AMBER_CONSTRAINT_TYPES, CONDITIONS, BenchmarkConfig


@click.command()
@click.option(
    "--work_dir",
    type=click.Path(),
    required=True,
    help="Working directory for benchmark files (yamls, outputs, evaluation).",
)
@click.option(
    "--step",
    type=click.Choice(["yaml", "predict", "postprocess", "eval", "all"]),
    required=True,
    help="Pipeline step to run.",
)
@click.option(
    "--foldbench_root",
    type=click.Path(exists=True),
    default=None,
    help="Path to FoldBench repository (required for 'yaml' and 'eval' steps).",
)
@click.option(
    "--ground_truth_dir",
    type=click.Path(exists=True),
    default=None,
    help="Directory with ground truth CIF files.",
)
@click.option(
    "--conditions",
    type=str,
    default=None,
    help=f"Comma-separated conditions. Available: {','.join(CONDITIONS.keys())}",
)
@click.option(
    "--pdb_ids",
    type=str,
    default=None,
    help="Comma-separated PDB codes to process (default: all targets).",
)
@click.option(
    "--post2024",
    is_flag=True,
    help="Filter to post-2024 targets only.",
)
@click.option(
    "--sampling_steps",
    type=int,
    default=200,
    help="Number of diffusion sampling steps. Default: 200.",
)
@click.option(
    "--diffusion_samples",
    type=int,
    default=5,
    help="Number of diffusion samples per target. Default: 5.",
)
@click.option(
    "--use_msa_server / --no_msa_server",
    default=True,
    help="Whether to use MSA server. Default: True.",
)
@click.option(
    "--dfire_lib",
    type=click.Path(exists=True),
    default=None,
    help="Path to DFIRE library .pt file (required for DFIRE conditions).",
)
@click.option(
    "--dfire_weight",
    type=float,
    default=0.15,
    help="DFIRE potential weight. Default: 0.15.",
)
@click.option(
    "--dfire_threshold",
    type=float,
    default=0.4,
    help="DFIRE sigma threshold. Default: 0.4.",
)
@click.option(
    "--ratio_target",
    type=int,
    default=10,
    help="FK-steering RATIO_TARGET. Default: 10.",
)
@click.option(
    "--exclude_constraints",
    type=str,
    default=None,
    help=(
        f"Comma-separated amber constraint types to exclude from FK YAML. "
        f"Available: {','.join(AMBER_CONSTRAINT_TYPES)}"
    ),
)
@click.option(
    "--gpu",
    type=int,
    default=None,
    help="GPU index (CUDA_VISIBLE_DEVICES). Default: use all visible GPUs.",
)
@click.option(
    "--predict_timeout",
    type=int,
    default=7200,
    help="Timeout per prediction in seconds. Default: 7200 (2h).",
)
def benchmark(
    work_dir: str,
    step: str,
    foldbench_root: Optional[str],
    ground_truth_dir: Optional[str],
    conditions: Optional[str],
    pdb_ids: Optional[str],
    post2024: bool,
    sampling_steps: int,
    diffusion_samples: int,
    use_msa_server: bool,
    dfire_lib: Optional[str],
    dfire_weight: float,
    dfire_threshold: float,
    ratio_target: int,
    exclude_constraints: Optional[str],
    gpu: Optional[int],
    predict_timeout: int,
) -> None:
    """Run FoldBench Ab-Ag benchmark pipeline.

    Steps:
      yaml        - Fetch metadata + generate Boltz YAMLs
      predict     - Run Boltz predictions for all targets × conditions
      postprocess - Convert outputs to FoldBench format
      eval        - Run FoldBench evaluation (requires foldbench conda env)
      all         - Run all steps sequentially

    Example:
      boltz benchmark --work_dir ./foldbench_abag --step all \\
        --foldbench_root /path/to/FoldBench \\
        --ground_truth_dir ./foldbench_abag/ground_truths \\
        --conditions baseline,ff --pdb_ids 9g2g,9jbq
    """
    # Parse comma-separated lists
    cond_list = conditions.split(",") if conditions else list(CONDITIONS.keys())
    pdb_list = pdb_ids.split(",") if pdb_ids else None

    # Validate conditions
    for c in cond_list:
        if c not in CONDITIONS:
            raise click.BadParameter(
                f"Unknown condition '{c}'. Available: {','.join(CONDITIONS.keys())}",
                param_hint="--conditions",
            )

    exclude_list = exclude_constraints.split(",") if exclude_constraints else None

    # Validate exclude_constraints early
    if exclude_list:
        from boltz.benchmark.config import AMBER_CONSTRAINT_TYPES as _ACT
        invalid = set(exclude_list) - set(_ACT)
        if invalid:
            raise click.BadParameter(
                f"Unknown constraint type(s): {invalid}. "
                f"Available: {','.join(_ACT)}",
                param_hint="--exclude_constraints",
            )

    cfg = BenchmarkConfig(
        work_dir=Path(work_dir),
        foldbench_root=Path(foldbench_root) if foldbench_root else None,
        ground_truth_dir=Path(ground_truth_dir) if ground_truth_dir else None,
        pdb_ids=pdb_list,
        post2024=post2024,
        conditions=cond_list,
        sampling_steps=sampling_steps,
        diffusion_samples=diffusion_samples,
        use_msa_server=use_msa_server,
        dfire_lib=dfire_lib,
        dfire_weight=dfire_weight,
        dfire_threshold=dfire_threshold,
        ratio_target=ratio_target,
        exclude_constraints=exclude_list,
        gpu=gpu,
        predict_timeout=predict_timeout,
    )
    cfg.validate()

    click.echo("=" * 60)
    click.echo("Boltz-FF FoldBench Benchmark")
    click.echo("=" * 60)
    click.echo(f"Work dir:    {cfg.work_dir}")
    click.echo(f"Step:        {step}")
    click.echo(f"Conditions:  {', '.join(cfg.conditions)}")
    if cfg.pdb_ids:
        click.echo(f"Targets:     {', '.join(cfg.pdb_ids)}")
    if cfg.gpu is not None:
        click.echo(f"GPU:         {cfg.gpu}")
    if cfg.exclude_constraints:
        click.echo(f"Excluded:    {', '.join(cfg.exclude_constraints)}")
        click.echo(f"Amber types: {cfg.amber_constraint_types}")
    click.echo("=" * 60)

    if step in ("yaml", "all"):
        click.echo("\n--- Step: Generate YAMLs ---")
        from boltz.benchmark.steps.generate_yamls import run_generate_yamls

        run_generate_yamls(cfg)

    if step in ("predict", "all"):
        click.echo("\n--- Step: Predict ---")
        from boltz.benchmark.steps.predict import run_predict

        run_predict(cfg)

    if step in ("postprocess", "all"):
        click.echo("\n--- Step: Postprocess ---")
        from boltz.benchmark.steps.postprocess import run_postprocess

        run_postprocess(cfg)

    if step in ("eval", "all"):
        click.echo("\n--- Step: Evaluate ---")
        from boltz.benchmark.steps.evaluate import run_evaluate

        run_evaluate(cfg)

    click.echo("\nDone.")
