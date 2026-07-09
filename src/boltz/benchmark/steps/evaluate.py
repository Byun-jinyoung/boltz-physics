"""Step 5: Run FoldBench evaluation.

NOTE: This step requires the 'foldbench' conda environment with OpenStructure.
It calls FoldBench's evaluate.py and task_score_summary.py via subprocess.
"""

import subprocess
from pathlib import Path

import click

from boltz.benchmark.config import BenchmarkConfig


def _check_openstructure() -> bool:
    """Check if OpenStructure is available in current environment."""
    try:
        subprocess.run(
            ["python", "-c", "import ost"],
            capture_output=True, timeout=10,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_evaluate(cfg: BenchmarkConfig) -> None:
    """Run FoldBench evaluation for all conditions."""
    if not _check_openstructure():
        raise click.UsageError(
            "OpenStructure (ost) not found in current Python environment.\n"
            "The 'eval' step requires the foldbench conda environment:\n"
            "  conda activate foldbench\n"
            "  # Then re-run: boltz benchmark --step eval ..."
        )

    if cfg.foldbench_root is None:
        raise click.UsageError(
            "--foldbench_root is required for the 'eval' step. "
            "Point it to the FoldBench repository root."
        )

    foldbench_root = cfg.foldbench_root
    evaluate_py = foldbench_root / "evaluate.py"
    summary_py = foldbench_root / "task_score_summary.py"

    if not evaluate_py.exists():
        raise FileNotFoundError(f"FoldBench evaluate.py not found: {evaluate_py}")

    # Determine targets dir (handle post-2024 workaround)
    targets_dir = cfg.configs_dir
    if cfg.post2024:
        # FoldBench only recognizes specific target type names.
        # Copy post2024 CSV as the standard target type name.
        post2024_src = cfg.configs_dir / f"{cfg.target_type}_post2024.csv"
        if post2024_src.exists():
            import shutil

            targets_dir = cfg.work_dir / "configs_post2024"
            targets_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                post2024_src, targets_dir / f"{cfg.target_type}.csv"
            )
            click.echo(f"Using post-2024 targets ({targets_dir})")
        else:
            click.echo("WARNING: post2024 CSV not found, using all targets.")

    gt_dir = cfg.ground_truth_dir
    if gt_dir is None or not gt_dir.exists():
        raise click.UsageError(
            "--ground_truth_dir is required for the 'eval' step."
        )

    # Run evaluation for each algorithm
    evaluated_algos = []
    for condition in cfg.conditions:
        algo_name = cfg.algo_name(condition)
        pred_ref = cfg.evaluation_dir / algo_name / "prediction_reference.csv"

        if not pred_ref.exists():
            click.echo(f"  SKIP {algo_name}: prediction_reference.csv not found")
            continue

        click.echo(f"\nEvaluating: {algo_name}")
        cmd = [
            "python", str(evaluate_py),
            "--targets_dir", str(targets_dir),
            "--evaluation_dir", str(cfg.evaluation_dir),
            "--algorithm_name", algo_name,
            "--ground_truth_dir", str(gt_dir),
            "--targets", cfg.target_type,
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(foldbench_root),
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if result.returncode != 0:
                click.echo(f"  ERROR: {result.stderr[-500:]}")
            else:
                click.echo(f"  Done: {algo_name}")
                evaluated_algos.append(algo_name)
                if result.stdout:
                    # Print last few lines of output
                    lines = result.stdout.strip().split("\n")
                    for line in lines[-5:]:
                        click.echo(f"    {line}")
        except subprocess.TimeoutExpired:
            click.echo(f"  TIMEOUT")
        except Exception as e:
            click.echo(f"  EXCEPTION: {e}")

    # Run summary
    if evaluated_algos and summary_py.exists():
        click.echo("\nComputing summary scores...")
        cmd = [
            "python", str(summary_py),
            "--evaluation_dir", str(cfg.evaluation_dir),
            "--target_dir", str(targets_dir),
            "--algorithm_names", *evaluated_algos,
            "--targets", cfg.target_type,
            "--metric_type", "rank",
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(foldbench_root),
                capture_output=True,
                text=True,
                timeout=600,
            )
            if result.returncode == 0 and result.stdout:
                click.echo(result.stdout)
            elif result.returncode != 0:
                click.echo(f"Summary error: {result.stderr[-300:]}")
        except Exception as e:
            click.echo(f"Summary exception: {e}")

    click.echo(f"\nEvaluation complete. Results in: {cfg.evaluation_dir}")
