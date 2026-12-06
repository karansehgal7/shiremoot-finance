"""
Unit tests for `shiremoot_finance.data_loader` — Slice 9 Commit 6.

Coverage targets (per roadmap v2.2 §6 Slice 9 Commit 6, ≥90% statement coverage):
  - load_synthetic end-to-end                      (5 tests)
  - load_busn9860 CSV parsing                      (5 tests)
  - load_dataset dispatcher logic                  (4 tests)
  - DatasetMeta dataclass                          (4 tests)
Total: 18 tests.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from shiremoot_finance.data_loader import (
    DEFAULT_SYNTHETIC_POSITIVE_FRACTION,
    DatasetMeta,
    DataSource,
    load_busn9860,
    load_dataset,
    load_synthetic,
)

# ================================================================= #
# Group 1 — load_synthetic (5 tests)                                #
# ================================================================= #


class TestLoadSynthetic:
    def test_default_shapes(self) -> None:
        X, y, meta = load_synthetic()
        assert X.shape == (2000, 20)
        assert y.shape == (2000,)

    def test_default_imbalance_near_10pct(self) -> None:
        X, y, meta = load_synthetic()
        assert 0.07 <= float(y.mean()) <= 0.13

    def test_meta_marked_synthetic(self) -> None:
        X, y, meta = load_synthetic()
        assert meta.source is DataSource.SYNTHETIC
        assert meta.is_synthetic is True
        assert meta.is_real is False
        assert meta.synthetic_seed == 42
        assert meta.local_path is None
        assert "make_classification" in meta.provenance

    def test_seed_determinism(self) -> None:
        X1, y1, _ = load_synthetic(seed=7)
        X2, y2, _ = load_synthetic(seed=7)
        np.testing.assert_allclose(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_custom_dimensions(self) -> None:
        X, y, meta = load_synthetic(n_samples=500, n_features=10, seed=1)
        assert X.shape == (500, 10)
        assert y.shape == (500,)
        assert meta.n_samples == 500
        assert meta.n_features == 10


# ================================================================= #
# Group 2 — load_busn9860 CSV parsing (5 tests)                     #
# ================================================================= #


class TestLoadBusn9860:
    def test_loads_well_formed_csv(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "busn9860.csv"
        csv_path.write_text(
            "f1,f2,f3,y\n"
            "0.1,0.2,0.3,0\n"
            "0.4,0.5,0.6,1\n"
            "0.7,0.8,0.9,0\n"
        )
        X, y, meta = load_busn9860(csv_path)
        assert X.shape == (3, 3)
        assert list(y) == [0, 1, 0]
        assert meta.is_real is True
        assert meta.local_path == csv_path
        assert "BUSN9860" in meta.provenance

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="BUSN9860"):
            load_busn9860(tmp_path / "does_not_exist.csv")

    def test_raises_on_empty_csv(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text("")
        with pytest.raises(ValueError, match="fewer than 2 rows"):
            load_busn9860(csv_path)

    def test_raises_on_non_numeric_cell(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("f1,f2,y\n0.1,hello,0\n")
        with pytest.raises(ValueError, match="non-numeric"):
            load_busn9860(csv_path)

    def test_raises_on_non_binary_label(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "ternary.csv"
        csv_path.write_text("f1,f2,y\n0.1,0.2,2\n")
        with pytest.raises(ValueError, match="label must be 0 or 1"):
            load_busn9860(csv_path)


# ================================================================= #
# Group 3 — load_dataset dispatcher (4 tests)                       #
# ================================================================= #


class TestLoadDataset:
    def test_uses_real_when_csv_exists(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "busn9860.csv"
        csv_path.write_text(
            "f1,f2,y\n0.1,0.2,0\n0.3,0.4,1\n"
        )
        X, y, meta = load_dataset(data_path=csv_path)
        assert meta.is_real is True
        assert X.shape == (2, 2)

    def test_falls_back_to_synthetic_when_csv_missing(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nope.csv"
        X, y, meta = load_dataset(data_path=missing)
        assert meta.is_synthetic is True
        assert X.shape[0] > 0

    def test_disabled_fallback_raises_when_missing(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nope.csv"
        with pytest.raises(FileNotFoundError, match="synthetic fallback"):
            load_dataset(
                data_path=missing, allow_synthetic_fallback=False
            )

    def test_synthetic_seed_passed_through(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.csv"
        _, _, meta = load_dataset(data_path=missing, synthetic_seed=99)
        assert meta.synthetic_seed == 99


# ================================================================= #
# Group 4 — DatasetMeta dataclass (4 tests)                         #
# ================================================================= #


class TestDatasetMeta:
    def test_meta_is_frozen(self) -> None:
        meta = DatasetMeta(
            source=DataSource.SYNTHETIC,
            provenance="x",
            n_samples=10,
            n_features=3,
            positive_fraction=0.1,
        )
        with pytest.raises(FrozenInstanceError):
            meta.n_samples = 20  # type: ignore[misc]

    def test_is_real_and_is_synthetic_mutex(self) -> None:
        real = DatasetMeta(
            source=DataSource.REAL,
            provenance="x",
            n_samples=1,
            n_features=1,
            positive_fraction=0.5,
        )
        syn = DatasetMeta(
            source=DataSource.SYNTHETIC,
            provenance="y",
            n_samples=1,
            n_features=1,
            positive_fraction=0.5,
        )
        assert real.is_real is True and real.is_synthetic is False
        assert syn.is_real is False and syn.is_synthetic is True

    def test_default_positive_fraction_constant_matches_docstring(
        self,
    ) -> None:
        assert DEFAULT_SYNTHETIC_POSITIVE_FRACTION == 0.10

    def test_rejects_zero_samples(self) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            load_synthetic(n_samples=0)
