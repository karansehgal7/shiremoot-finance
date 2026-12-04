"""
Unit tests for `CalibratedBeliefEstimator._split()` (Commit 3).

Stratified 3-way split on binary outcome y. Deterministic under seed=42.
Returns three INDEX arrays (not DataFrames) saving memory and keeping
alignment with X.

Target coverage: ratio invariants + stratification + reproducibility.
"""
from __future__ import annotations

import numpy as np
import pytest

from shiremoot_finance.belief_estimator import CalibratedBeliefEstimator


def _make_imbalanced_binary(n: int = 1000, minority_rate: float = 0.03, seed: int = 0):
    """Build a synthetic imbalanced binary dataset matching Kaggle ~3.2% rate."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < minority_rate).astype(np.int64)
    X = rng.standard_normal((n, 10))
    return X, y


class TestSplit:
    """Stratified 3-way split (train / calib / holdout)."""

    def test_default_split_ratios_sum_to_one(self) -> None:
        est = CalibratedBeliefEstimator(smote=False)
        assert sum(est._split_ratios) == pytest.approx(1.0)
        assert est._split_ratios == (0.6, 0.2, 0.2)

    def test_split_returns_three_disjoint_index_arrays(self) -> None:
        est = CalibratedBeliefEstimator(smote=False)
        X, y = _make_imbalanced_binary(n=1000, minority_rate=0.1)
        idx_train, idx_calib, idx_holdout = est._split(X, y)

        # No overlap
        assert len(set(idx_train) & set(idx_calib)) == 0
        assert len(set(idx_train) & set(idx_holdout)) == 0
        assert len(set(idx_calib) & set(idx_holdout)) == 0

        # Union covers everything
        total = len(idx_train) + len(idx_calib) + len(idx_holdout)
        assert total == len(y)

    def test_split_ratios_honoured_approximately(self) -> None:
        est = CalibratedBeliefEstimator(smote=False)
        X, y = _make_imbalanced_binary(n=1000, minority_rate=0.1)
        idx_train, idx_calib, idx_holdout = est._split(X, y)

        # Expected: 600 / 200 / 200 (±5% tolerance)
        assert 570 <= len(idx_train) <= 630
        assert 180 <= len(idx_calib) <= 220
        assert 180 <= len(idx_holdout) <= 220

    def test_stratification_preserves_class_ratio(self) -> None:
        """Each split's positive-class rate should match overall rate (within 2%)."""
        est = CalibratedBeliefEstimator(smote=False)
        X, y = _make_imbalanced_binary(n=2000, minority_rate=0.1)
        idx_train, idx_calib, idx_holdout = est._split(X, y)

        overall_rate = float(y.mean())
        train_rate = float(y[idx_train].mean())
        calib_rate = float(y[idx_calib].mean())
        holdout_rate = float(y[idx_holdout].mean())

        for rate in (train_rate, calib_rate, holdout_rate):
            assert abs(rate - overall_rate) < 0.02

    def test_split_deterministic_across_two_calls(self) -> None:
        """seed=42 reproducibility: two splits of the same data return identical indices."""
        est1 = CalibratedBeliefEstimator(smote=False, seed=42)
        est2 = CalibratedBeliefEstimator(smote=False, seed=42)
        X, y = _make_imbalanced_binary(n=1000, minority_rate=0.1)

        a_train, a_calib, a_holdout = est1._split(X, y)
        b_train, b_calib, b_holdout = est2._split(X, y)

        np.testing.assert_array_equal(a_train, b_train)
        np.testing.assert_array_equal(a_calib, b_calib)
        np.testing.assert_array_equal(a_holdout, b_holdout)

    def test_different_seeds_produce_different_splits(self) -> None:
        est1 = CalibratedBeliefEstimator(smote=False, seed=42)
        est2 = CalibratedBeliefEstimator(smote=False, seed=1337)
        X, y = _make_imbalanced_binary(n=1000, minority_rate=0.1)

        a_train, _, _ = est1._split(X, y)
        b_train, _, _ = est2._split(X, y)

        assert not np.array_equal(a_train, b_train)

    def test_custom_split_ratios(self) -> None:
        est = CalibratedBeliefEstimator(
            smote=False, split_ratios=(0.8, 0.1, 0.1)
        )
        X, y = _make_imbalanced_binary(n=1000, minority_rate=0.1)
        idx_train, idx_calib, idx_holdout = est._split(X, y)

        # Expected: 800 / 100 / 100
        assert 760 <= len(idx_train) <= 840
        assert 80 <= len(idx_calib) <= 120
        assert 80 <= len(idx_holdout) <= 120

    def test_split_ratios_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="split_ratios must sum to 1"):
            CalibratedBeliefEstimator(smote=False, split_ratios=(0.5, 0.2, 0.2))

    def test_split_ratios_cannot_be_zero(self) -> None:
        with pytest.raises(ValueError, match="every split ratio must be > 0"):
            CalibratedBeliefEstimator(smote=False, split_ratios=(0.8, 0.2, 0.0))

    def test_split_ratios_must_have_three_entries(self) -> None:
        with pytest.raises(ValueError, match="exactly 3 entries"):
            CalibratedBeliefEstimator(smote=False, split_ratios=(0.5, 0.5))
