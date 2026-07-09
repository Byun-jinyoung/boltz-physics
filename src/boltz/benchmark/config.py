"""Benchmark configuration: conditions, defaults, and paths."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# Condition definitions: name -> {yaml_type, cli_flags}
# yaml_type: "baseline" (no amber) or "ff" (with amber force field block)
CONDITIONS = {
    "baseline": {
        "yaml_type": "baseline",
        "flags": {
            "use_potentials": False,
        },
    },
    "ff": {
        "yaml_type": "ff",
        "flags": {
            "use_potentials": True,
        },
    },
    "ff_dfire_total": {
        "yaml_type": "baseline",
        "flags": {
            "use_potentials": True,
            "use_dfire": True,
            "dfire_mode": "total",
        },
    },
    "ff_dfire_intf": {
        "yaml_type": "baseline",
        "flags": {
            "use_potentials": True,
            "use_dfire": True,
            "dfire_mode": "interface",
        },
    },
    "ff_amber_dfire": {
        "yaml_type": "ff",
        "flags": {
            "use_potentials": True,
            "use_dfire": True,
            "dfire_mode": "total",
        },
    },
    "ff_amber_dfire_intf": {
        "yaml_type": "ff",
        "flags": {
            "use_potentials": True,
            "use_dfire": True,
            "dfire_mode": "interface",
        },
    },
}

# FoldBench algorithm name prefix
ALGO_PREFIX = "BoltzFF"

# Default DFIRE parameters
DEFAULT_DFIRE_PARAMS = {
    "dfire_variant": "gaussian",
    "dfire_threshold": 0.4,
    "dfire_weight": 0.15,
}

# Amber constraint types for FK YAML
AMBER_CONSTRAINT_TYPES = ["bonds", "angles", "dihedrals", "vdw", "atom_charges"]


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    # Paths
    work_dir: Path
    foldbench_root: Optional[Path] = None
    ground_truth_dir: Optional[Path] = None
    dfire_lib: Optional[str] = None

    # Target selection
    target_type: str = "interface_antibody_antigen"
    pdb_ids: Optional[list] = None
    post2024: bool = False
    date_cutoff: str = "2024-01-01"

    # Prediction parameters
    conditions: list = field(default_factory=lambda: list(CONDITIONS.keys()))
    sampling_steps: int = 200
    diffusion_samples: int = 5
    use_msa_server: bool = True
    ratio_target: int = 10
    gpu: Optional[int] = None
    predict_timeout: int = 7200

    # DFIRE parameters
    dfire_variant: str = "gaussian"
    dfire_threshold: float = 0.4
    dfire_weight: float = 0.15

    # Amber constraint exclusion (e.g., ["vdw", "atom_charges"])
    exclude_constraints: Optional[list] = None

    @property
    def amber_constraint_types(self) -> list:
        """Return amber constraint types after applying exclusions."""
        if not self.exclude_constraints:
            return AMBER_CONSTRAINT_TYPES
        excluded = set(self.exclude_constraints)
        invalid = excluded - set(AMBER_CONSTRAINT_TYPES)
        if invalid:
            raise ValueError(
                f"Unknown constraint types to exclude: {invalid}. "
                f"Available: {AMBER_CONSTRAINT_TYPES}"
            )
        return [t for t in AMBER_CONSTRAINT_TYPES if t not in excluded]

    @property
    def configs_dir(self) -> Path:
        return self.work_dir / "configs"

    @property
    def yamls_dir(self) -> Path:
        return self.work_dir / "yamls"

    @property
    def outputs_dir(self) -> Path:
        return self.work_dir / "outputs"

    @property
    def evaluation_dir(self) -> Path:
        return self.work_dir / "evaluation"

    @property
    def metadata_path(self) -> Path:
        return self.configs_dir / "pdb_metadata.json"

    @property
    def targets_csv(self) -> Path:
        return self.configs_dir / f"{self.target_type}.csv"

    def algo_name(self, condition: str) -> str:
        return f"{ALGO_PREFIX}_{condition}"

    def validate(self) -> None:
        """Check that required paths exist."""
        if not self.work_dir.exists():
            self.work_dir.mkdir(parents=True, exist_ok=True)

        # Validate DFIRE lib if DFIRE conditions are requested
        dfire_conditions = [c for c in self.conditions if "dfire" in c]
        if dfire_conditions and not self.dfire_lib:
            raise ValueError(
                f"--dfire_lib is required for conditions: {dfire_conditions}\n"
                f"  Provide the DFIRE gaussian spline library (.pt file) via:\n"
                f"    --dfire_lib /path/to/2A10dfire40_gaussian.pt"
            )
        if self.dfire_lib and not Path(self.dfire_lib).exists():
            raise FileNotFoundError(f"DFIRE library not found: {self.dfire_lib}")
