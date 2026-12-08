"""
Shared fixtures for the Slice 10.5 W4 hypothesis integration test suite.

Each test loads TWO ground-truth datasets:
  1. The committed reference snapshot at tests/integration/fixtures/
     (always present; CI uses this).
  2. The locally-generated artefact at artifacts/slice10_results_*.json
     (gitignored, present only when the operator has run
     scripts/run_slice10_empirical.py — tests use it as an additional
     cross-check when it exists).

The reference snapshots were frozen at run_digest 31a04334... (BUSN9860)
and a39d60f5... (Polish), both seeded at 42 with 1000 bootstrap
replicates on 8 December 2026. They are the SAME artefacts cited in
the published paper's §Reproducibility paragraph.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------- #
# Reference snapshot fixtures (always committed; always loaded)     #
# ----------------------------------------------------------------- #


@pytest.fixture(scope="session")
def reference_busn9860() -> dict[str, Any]:
    return _load_json(_FIXTURES_DIR / "reference_busn9860.json")


@pytest.fixture(scope="session")
def reference_polish() -> dict[str, Any]:
    return _load_json(_FIXTURES_DIR / "reference_polish.json")


# ----------------------------------------------------------------- #
# Local artefact fixtures (present only when operator has run the   #
# empirical runner; gitignored so CI does not have them)            #
# ----------------------------------------------------------------- #


@pytest.fixture(scope="session")
def local_busn9860() -> dict[str, Any] | None:
    path = _LOCAL_ARTIFACTS_DIR / "slice10_results_busn9860.json"
    if not path.exists():
        return None
    return _load_json(path)


@pytest.fixture(scope="session")
def local_polish() -> dict[str, Any] | None:
    path = _LOCAL_ARTIFACTS_DIR / "slice10_results_polish.json"
    if not path.exists():
        return None
    return _load_json(path)
