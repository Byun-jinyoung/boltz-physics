"""Step 3: Run Boltz predictions for each target × condition."""

import os
import subprocess
import sys
from pathlib import Path

import click

from boltz.benchmark.config import CONDITIONS, BenchmarkConfig


def _build_boltz_cmd(
    yaml_path: Path,
    out_dir: Path,
    cfg: BenchmarkConfig,
    condition: str,
) -> list:
    """Build the boltz predict command for a given condition."""
    cond_def = CONDITIONS[condition]
    flags = cond_def["flags"]

    cmd = [
        sys.executable, "-m", "boltz", "predict",
        str(yaml_path),
        "--out_dir", str(out_dir),
        "--sampling_steps", str(cfg.sampling_steps),
        "--diffusion_samples", str(cfg.diffusion_samples),
    ]

    if cfg.use_msa_server:
        cmd.append("--use_msa_server")

    if flags.get("use_potentials"):
        cmd.append("--use_potentials")

    if flags.get("use_dfire"):
        cmd.extend([
            "--use_dfire",
            "--dfire_lib", cfg.dfire_lib,
            "--dfire_variant", cfg.dfire_variant,
            "--dfire_threshold", str(cfg.dfire_threshold),
            "--dfire_weight", str(cfg.dfire_weight),
            "--dfire_mode", flags["dfire_mode"],
        ])

    return cmd


def _is_completed(out_dir: Path, expected_samples: int) -> bool:
    """Check if predictions already exist."""
    boltz_dirs = list(out_dir.glob("boltz_results_*"))
    if not boltz_dirs:
        return False
    for bd in boltz_dirs:
        pred_dir = bd / "predictions"
        if not pred_dir.exists():
            continue
        for record_dir in pred_dir.iterdir():
            if record_dir.is_dir():
                cifs = list(record_dir.glob("*.cif"))
                if len(cifs) >= expected_samples:
                    return True
    return False


def run_predict(cfg: BenchmarkConfig) -> None:
    """Run Boltz predictions for all targets × conditions."""
    yaml_base = cfg.yamls_dir
    output_base = cfg.outputs_dir

    # Collect targets
    if cfg.pdb_ids:
        targets = cfg.pdb_ids
    else:
        targets = sorted(
            d.name for d in yaml_base.iterdir() if d.is_dir()
        )

    if not targets:
        click.echo("No targets found. Run 'yaml' step first.")
        return

    total = len(targets) * len(cfg.conditions)
    count = 0

    for pdb in targets:
        for cond in cfg.conditions:
            count += 1
            cond_def = CONDITIONS.get(cond)
            if cond_def is None:
                click.echo(f"[{count}/{total}] Unknown condition: {cond}")
                continue

            out_dir = output_base / cond / pdb

            # Skip if done
            if _is_completed(out_dir, cfg.diffusion_samples):
                click.echo(f"[{count}/{total}] SKIP {pdb} / {cond} (already done)")
                continue

            # Select YAML type
            yaml_type = cond_def["yaml_type"]
            if yaml_type == "ff":
                yaml_path = yaml_base / pdb / f"{pdb}-ff.yaml"
            else:
                yaml_path = yaml_base / pdb / f"{pdb}.yaml"

            if not yaml_path.exists():
                click.echo(f"[{count}/{total}] SKIP {pdb} / {cond} (YAML not found)")
                continue

            click.echo(f"\n[{count}/{total}] Running {pdb} / {cond}")
            out_dir.mkdir(parents=True, exist_ok=True)

            cmd = _build_boltz_cmd(yaml_path, out_dir, cfg, cond)

            # Set environment variables
            env = os.environ.copy()
            if cond_def["flags"].get("use_potentials"):
                env["RATIO_TARGET"] = str(cfg.ratio_target)
            if cfg.gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)

            timeout = cfg.predict_timeout
            try:
                log_path = out_dir / "run.log"
                click.echo(f"  Log: {log_path}")
                with open(log_path, "w") as log_f:
                    result = subprocess.run(
                        cmd,
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                    )
                if result.returncode != 0:
                    click.echo(f"  FAILED (exit code {result.returncode}). Check: {log_path}")
                else:
                    click.echo(f"  OK")
            except subprocess.TimeoutExpired:
                click.echo(
                    f"  TIMEOUT after {timeout}s. "
                    f"Increase with --predict_timeout. Check: {log_path}"
                )
            except Exception as e:
                click.echo(f"  EXCEPTION: {e}")

    click.echo(f"\nPredictions complete: {count}/{total}")
