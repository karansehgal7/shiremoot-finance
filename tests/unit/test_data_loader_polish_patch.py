"""
Unit tests for `shiremoot_finance.data_loader_polish_patch` — Slice 10 Commit 8.

Coverage: 4 tests on the Polish dataset dispatcher additions.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from shiremoot_finance.data_loader import DataSource
from shiremoot_finance.data_loader_polish_patch import (
    load_dataset_by_name,
    load_polish,
)


class TestPolishLoader:
    def test_load_polish_reads_well_formed_csv(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "polish.csv"
        csv_path.write_text(
            "f1,f2,y\n0.1,0.2,0\n0.3,0.4,1\n0.5,0.6,0\n"
        )
        X, y, meta = load_polish(csv_path)
        assert X.shape == (3, 2)
        assert meta.is_real is True
        assert meta.source is DataSource.REAL
        assert "Polish" in meta.provenance
        assert "UCI" in meta.provenance

    def test_load_polish_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_polish(tmp_path / "nope.csv")


class TestDispatcher:
    def test_dispatcher_handles_synthetic(self) -> None:
        X, y, meta = load_dataset_by_name("synthetic")
        assert meta.is_synthetic is True

    def test_dispatcher_rejects_unknown_name(self) -> None:
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset_by_name("nosuchdataset")
