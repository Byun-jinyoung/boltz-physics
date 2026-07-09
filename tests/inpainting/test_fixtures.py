"""Smoke test for `examples/inpainting/` YAML fixtures.

Verifies (without running inference):
- every fixture is valid YAML (`yaml.safe_load` succeeds);
- every `pdb:` path referenced in any fixture's `inpainting:` block points
  to a file that actually exists, resolved from the repo root (cwd
  convention documented in the fixture README).

Run from repo root: `pytest tests/inpainting/test_fixtures.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "examples" / "inpainting"

SUBDIRS = ("lp_inositol", "lp_other", "fully_matched", "no_template")


def _all_fixtures() -> list[Path]:
    out: list[Path] = []
    for sub in SUBDIRS:
        out.extend(sorted((FIXTURES_DIR / sub).glob("*.yaml")))
    return out


FIXTURES = _all_fixtures()


def test_fixture_inventory_count():
    # 6 (lp_inositol: 5 + SMILES variant) + 1 (lp_other) + 9 (fully_matched)
    # + 2 (no_template) = 18.
    assert len(FIXTURES) == 18, [f.relative_to(REPO_ROOT) for f in FIXTURES]


@pytest.mark.parametrize("yaml_path", FIXTURES, ids=lambda p: p.name)
def test_fixture_yaml_loads(yaml_path: Path):
    data = yaml.safe_load(yaml_path.read_text())
    assert isinstance(data, dict), f"{yaml_path}: top-level is not a mapping"
    assert "sequences" in data, f"{yaml_path}: missing 'sequences' key"


@pytest.mark.parametrize("yaml_path", FIXTURES, ids=lambda p: p.name)
def test_fixture_pdb_paths_resolve(yaml_path: Path):
    data = yaml.safe_load(yaml_path.read_text())
    inp = data.get("inpainting") or []
    # Baselines / SMILES-only YAMLs legitimately have no inpainting block.
    for entry in inp:
        pdb_rel = entry.get("pdb")
        if pdb_rel is None:
            continue
        # All paths are written repo-root-relative (see README).
        resolved = (REPO_ROOT / pdb_rel).resolve()
        assert resolved.is_file(), (
            f"{yaml_path}: pdb '{pdb_rel}' does not exist "
            f"(resolved to {resolved})"
        )
